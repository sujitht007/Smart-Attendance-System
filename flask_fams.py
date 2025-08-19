from flask import Flask, render_template, request, redirect, url_for, flash
import os, time, datetime, re, threading, uuid
import cv2
import numpy as np
from PIL import Image
import pandas as pd
import mysql.connector

# --- Config ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINING_IMAGE_DIR = os.path.join(BASE_DIR, "TrainingImage")
TRAINING_LABEL_DIR = os.path.join(BASE_DIR, "TrainingImageLabel")

for d in [TRAINING_IMAGE_DIR, TRAINING_LABEL_DIR]:
    os.makedirs(d, exist_ok=True)

app = Flask(__name__)
app.secret_key = "replace-with-a-secret-key"

_manual_memory = []   # for manual attendance
tasks = {}            # task_id -> status

# --- DB Connection ---
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",         # your MySQL host
        user="root",              # your MySQL user
        password="9345793342s",   # your MySQL password
        database="fams"           # your MySQL database
    )

# --- Helpers ---
def safe_name(s: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_\- ]", "", s)
    return "_".join(s.strip().split())

def getImagesAndLabels(path, detector):
    imagePaths = [os.path.join(path, f) for f in os.listdir(path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    faceSamples, Ids = [], []
    for imagePath in imagePaths:
        try:
            pilImage = Image.open(imagePath).convert('L')
            imageNp = np.array(pilImage, 'uint8')
            filename = os.path.split(imagePath)[-1]
            parts = filename.split('.')
            if len(parts) < 3:
                continue
            Id = int(parts[1])
            faces = detector.detectMultiScale(imageNp)
            for (x, y, w, h) in faces:
                faceSamples.append(imageNp[y:y+h, x:x+w])
                Ids.append(Id)
        except Exception as e:
            print(f"Error processing {imagePath}: {e}")
    return faceSamples, Ids

def run_in_background(task_id, target, *args, **kwargs):
    def wrapper():
        try:
            tasks[task_id] = "Running"
            target(*args, **kwargs)
            tasks[task_id] = "Completed"
        except Exception as e:
            tasks[task_id] = f"Error: {e}"
    threading.Thread(target=wrapper, daemon=True).start()

# --- Camera functions ---
def capture_images(enrollment, name, samples):
    safe_n = safe_name(name)
    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise Exception("Cannot open camera.")

    detector = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    sampleNum = 0
    start = time.time()
    timeout = max(10, samples // 2) + 10

    while sampleNum < samples and (time.time() - start) < timeout:
        ret, img = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)
        for (x, y, w, h) in faces:
            sampleNum += 1
            img_path = os.path.join(TRAINING_IMAGE_DIR, f"{safe_n}.{enrollment}.{sampleNum}.jpg")
            cv2.imwrite(img_path, gray[y:y+h, x:x+w])

    cam.release()
    ts = time.time()
    Date = datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d')
    Time = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')

    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "INSERT IGNORE INTO students (enrollment, name, date, time) VALUES (%s, %s, %s, %s)",
        (enrollment, name, Date, Time)
    )
    conn.commit()
    cursor.close()
    conn.close()

def run_attendance(subject, duration):
    trainer_path = os.path.join(TRAINING_LABEL_DIR, "Trainner.yml")
    if not os.path.exists(trainer_path):
        raise Exception("Model not found.")

    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("SELECT enrollment, name FROM students")
    students = cursor.fetchall()
    cursor.close()
    conn.close()

    df = pd.DataFrame(students)

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(trainer_path)
    faceCascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        raise Exception("Cannot open camera.")

    attendance = pd.DataFrame(columns=['Enrollment', 'Name', 'Date', 'Time'])
    start = time.time()
    while time.time() - start < duration:
        ret, im = cam.read()
        if not ret:
            break
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(gray, 1.2, 5)
        for (x, y, w, h) in faces:
            Id, conf = recognizer.predict(gray[y:y+h, x:x+w])
            if conf < 70:
                try:
                    aa = df.loc[df['enrollment'] == str(Id)]['name'].values[0]
                    ts = time.time()
                    date = datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d')
                    timeStamp = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')
                    attendance.loc[len(attendance)] = [Id, aa, date, timeStamp]
                except Exception:
                    continue
    attendance = attendance.drop_duplicates(['Enrollment'], keep='first')

    conn = get_db_connection()
    cursor = conn.cursor()
    for _, row in attendance.iterrows():
        cursor.execute(
            "INSERT IGNORE INTO attendance (enrollment, name, subject, date, time) VALUES (%s, %s, %s, %s, %s)",
            (row['Enrollment'], row['Name'], subject, row['Date'], row['Time'])
        )
    conn.commit()
    cursor.close()
    conn.close()
    cam.release()

# --- Routes ---
@app.route("/")
def index():
    return render_template("index.html", page_class="index-page")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        enrollment = request.form.get("enrollment", "").strip()
        name = request.form.get("name", "").strip()
        samples = int(request.form.get("samples") or 70)
        if not enrollment.isdigit() or not name:
            flash("Enrollment must be numeric and name required.")
            return redirect(url_for("register"))
        task_id = str(uuid.uuid4())
        run_in_background(task_id, capture_images, enrollment, name, samples)
        flash(f"Registration started. Check status at /status/{task_id}")
        return redirect(url_for("index"))
    return render_template("register.html", page_class="register-page")

@app.route("/train", methods=["GET", "POST"])
def train():
    if request.method == "POST":
        recognizer = cv2.face.LBPHFaceRecognizer_create()
        detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        try:
            faces, Id = getImagesAndLabels(TRAINING_IMAGE_DIR, detector)
            if len(faces) == 0:
                flash('No training images found.')
                return redirect(url_for("train"))
            recognizer.train(faces, np.array(Id))
            trainer_path = os.path.join(TRAINING_LABEL_DIR, "Trainner.yml")
            recognizer.save(trainer_path)
            flash("Model trained successfully.")
        except Exception as e:
            flash(f"Training error: {e}")
        return redirect(url_for("index"))
    return render_template("train.html", page_class="train-page")

@app.route("/auto_attendance", methods=["GET", "POST"])
def auto_attendance():
    if request.method == "POST":
        subject = request.form.get("subject", "").strip()
        duration = int(request.form.get("duration") or 20)
        if not subject:
            flash("Subject required.")
            return redirect(url_for("auto_attendance"))
        task_id = str(uuid.uuid4())
        run_in_background(task_id, run_attendance, subject, duration)
        flash(f"Attendance started. Check status at /status/{task_id}")
        return redirect(url_for("index"))
    return render_template("auto_attendance.html", page_class="auto-attendance-page")

@app.route("/manual_attendance", methods=["GET", "POST"])
def manual_attendance():
    global _manual_memory
    if request.method == "POST":
        subject = request.form.get("subject", "").strip()
        enrollment = request.form.get("enrollment", "").strip()
        student = request.form.get("student", "").strip()
        action = request.form.get("action")
        ts = time.time()
        Date = datetime.datetime.fromtimestamp(ts).strftime('%Y-%m-%d')
        Time = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')
        if not subject:
            flash("Subject required.")
            return redirect(url_for("manual_attendance"))
        if action == "add":
            if not enrollment or not student:
                flash("Enrollment and student name required.")
            else:
                _manual_memory.append([enrollment, student, Date, Time, subject])
                flash("Row added.")
        elif action == "save":
            if not _manual_memory:
                flash("No rows to save.")
            else:
                conn = get_db_connection()
                cursor = conn.cursor()
                for r in _manual_memory:
                    cursor.execute(
                        "INSERT INTO manual_attendance (enrollment, name, date, time, subject) VALUES (%s, %s, %s, %s, %s)",
                        (r[0], r[1], r[2], r[3], r[4])
                    )
                conn.commit()
                cursor.close()
                conn.close()
                _manual_memory = []
                flash("Manual attendance saved to database.")
        return redirect(url_for("manual_attendance"))
    memory_display = [[r[0], r[1], r[2], r[3]] for r in _manual_memory]
    return render_template("manual_attendance.html", memory=memory_display, page_class="manual-page")

@app.route("/admin", methods=["GET", "POST"])
def admin():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        if username == "admin" and password == "9345793342s":
            conn = get_db_connection()
            cursor = conn.cursor()

            # Students
            cursor.execute("SELECT enrollment, name, date, time FROM students")
            students = cursor.fetchall()

            # Auto Attendance
            cursor.execute("SELECT enrollment, name, subject, date, time FROM attendance ORDER BY date DESC, time DESC")
            auto_attendance = cursor.fetchall()

            # Manual Attendance
            cursor.execute("SELECT enrollment, name, subject, date, time FROM manual_attendance ORDER BY date DESC, time DESC")
            manual_attendance = cursor.fetchall()

            cursor.close()
            conn.close()

            return render_template(
                "admin_dashboard.html",
                students=students,
                auto_attendance=auto_attendance,
                manual_attendance=manual_attendance,
                page_class="admin-page"
            )
        else:
            flash("Incorrect credentials.")
            return redirect(url_for("admin"))
    return render_template("admin.html", page_class="admin-page")

@app.route("/status/<task_id>")
def status(task_id):
    return tasks.get(task_id, "Unknown task")

if __name__ == "__main__":
    app.run(debug=True)
