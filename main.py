import cv2
import os
import face_recognition
import numpy as np
from datetime import datetime
import pandas as pd
import gspread
from oauth2client.service_account import ServiceAccountCredentials

# === Google Sheets Setup ===
scope = ["https://spreadsheets.google.com/feeds", "https://www.googleapis.com/auth/drive"]
creds = ServiceAccountCredentials.from_json_keyfile_name("credentials.json", scope)
client = gspread.authorize(creds)
sheet = client.open("attendance").sheet1   # first worksheet

# === File Paths ===
STUDENTS_DIR = "Students"
ATTENDANCE_FILE = "Attendance.csv"

# === Subjects ===
SUBJECTS = ["E&ERP", "PP", "NS", "CG", "Adh & NS","AT & CD"]

def choose_subject():
    print("\nChoose Subject for Attendance:")
    for i, sub in enumerate(SUBJECTS, start=1):
        print(f"{i}. {sub}")
    choice = int(input("Enter choice: ").strip())
    if 1 <= choice <= len(SUBJECTS):
        subject = SUBJECTS[choice - 1]
        print(f"[INFO] Attendance will be marked for subject: {subject}")
        return subject
    else:
        print("[ERROR] Invalid choice. Defaulting to General")
        return "General"

# === Load Students ===
def load_known_faces():
    known_encodings = []
    known_names = []
    if not os.path.exists(STUDENTS_DIR):
        os.makedirs(STUDENTS_DIR)

    for filename in os.listdir(STUDENTS_DIR):
        if filename.endswith(('.jpg', '.jpeg', '.png')):
            img = face_recognition.load_image_file(os.path.join(STUDENTS_DIR, filename))
            encodings = face_recognition.face_encodings(img)
            if encodings:
                known_encodings.append(encodings[0])
                known_names.append(os.path.splitext(filename)[0].capitalize())
    return known_encodings, known_names

known_encodings, known_names = load_known_faces()

# === Save attendance ===
def mark_attendance(name, subject):
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    # --- Local CSV ---
    if not os.path.isfile(ATTENDANCE_FILE):
        df = pd.DataFrame(columns=["Name", "Subject", "Date", "Time"])
        df.to_csv(ATTENDANCE_FILE, index=False)
    else:
        df = pd.read_csv(ATTENDANCE_FILE)
        # Fix if old file without Subject column
        if "Subject" not in df.columns:
            df["Subject"] = ""

    df = pd.read_csv(ATTENDANCE_FILE)

    if not ((df["Name"] == name) & (df["Subject"] == subject) & (df["Date"] == date_str)).any():
        new_row = {"Name": name, "Subject": subject, "Date": date_str, "Time": time_str}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(ATTENDANCE_FILE, index=False)

        print(f"[INFO] attendance marked for {name} ({subject}) at {date_str} {time_str}")

        # --- Google Sheets ---
        try:
            sheet.append_row([name, subject, date_str, time_str])
            print(f"[INFO] Google Sheet updated for {name} ({subject})")
        except Exception as e:
            print(f"[ERROR] Google Sheets update failed: {e}")

# === Add New Student ===
def add_new_student():
    student_name = input("Enter new student name: ").strip()
    if not student_name:
        print("[ERROR] Name cannot be empty.")
        return

    cap = cv2.VideoCapture(0)
    print("[INFO] Capturing photo. Press SPACE to take picture, ESC to cancel.")

    while True:
        ret, frame = cap.read()
        cv2.imshow("Add New Student", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            print("[INFO] Cancelled.")
            break
        elif key == 32:  # SPACE
            filename = os.path.join(STUDENTS_DIR, f"{student_name.lower()}.jpg")
            cv2.imwrite(filename, frame)
            print(f"[INFO] Saved new student: {filename}")
            break

    cap.release()
    cv2.destroyAllWindows()

    # Reload
    global known_encodings, known_names
    known_encodings, known_names = load_known_faces()
    print(f"[INFO] Reloaded {len(known_names)} students.")

# === Main Loop ===
import threading
import queue
import time

# Google Sheets queue worker (from previous optimized code)
gs_queue = queue.Queue()

def gs_worker():
    while True:
        try:
            item = gs_queue.get()
            if item is None:  # Stop signal
                break
            name, subject, date_str, time_str = item
            try:
                sheet.append_row([name, subject, date_str, time_str])
                print(f"[INFO] Google Sheet updated for {name} ({subject})")
            except Exception as e:
                print(f"[ERROR] Google Sheets update failed: {e}")
            gs_queue.task_done()
        except Exception as e:
            print(f"[ERROR] GS worker: {e}")

threading.Thread(target=gs_worker, daemon=True).start()

def mark_attendance_threaded(name, subject):
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    if not os.path.isfile(ATTENDANCE_FILE):
        df = pd.DataFrame(columns=["Name", "Subject", "Date", "Time"])
        df.to_csv(ATTENDANCE_FILE, index=False)

    df = pd.read_csv(ATTENDANCE_FILE)
    if "Subject" not in df.columns:
        df["Subject"] = ""

    if not ((df["Name"] == name) & (df["Subject"] == subject) & (df["Date"] == date_str)).any():
        new_row = {"Name": name, "Subject": subject, "Date": date_str, "Time": time_str}
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
        df.to_csv(ATTENDANCE_FILE, index=False)
        print(f"[INFO] attendance marked for {name} ({subject}) at {date_str} {time_str}")

        gs_queue.put((name, subject, date_str, time_str))

# ---------------- Main Function ----------------
def main():
    subject = choose_subject()
    cap = cv2.VideoCapture(0)
    marked_students = set()
    last_capture_time = 0

    print("[INFO] Automatic attendance for large classrooms (every 1 second). Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame from camera.")
            break

        detected_names = []  # Names detected in the current frame
        current_time = time.time()

        # Automatic snapshot every 1 second
        if current_time - last_capture_time >= 1:
            last_capture_time = current_time

            small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
            rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

            face_locations = face_recognition.face_locations(rgb_small_frame)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            for face_encoding, face_location in zip(face_encodings, face_locations):
                matches = face_recognition.compare_faces(known_encodings, face_encoding)
                face_distances = face_recognition.face_distance(known_encodings, face_encoding)

                if len(face_distances) == 0:
                    continue

                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_names[best_match_index]
                    detected_names.append(name)

                    # Mark attendance if not already done
                    if name not in marked_students:
                        mark_attendance_threaded(name, subject)
                        marked_students.add(name)

                    # Draw rectangle around face
                    top, right, bottom, left = [v * 4 for v in face_location]
                    cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        # Prepare sorted unique names
        detected_names = sorted(set(detected_names))

        if detected_names:
            # Box dimensions
            box_x, box_y = 10, 10
            box_width = 350
            box_height = 30 + 30 * len(detected_names)
            cv2.rectangle(frame, (box_x, box_y), (box_x + box_width, box_y + box_height),
                          (0, 0, 0), cv2.FILLED)
            cv2.rectangle(frame, (box_x, box_y), (box_x + box_width, box_y + box_height),
                          (0, 255, 255), 2)  # border

            for i, name in enumerate(detected_names):
                color = (0, 255, 0) if name in marked_students else (0, 0, 255)  # green if marked, red if not
                cv2.putText(frame, name, (box_x + 10, box_y + 30 + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

        cv2.imshow("Attendance System", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("[INFO] Exiting.")
            break

    cap.release()
    cv2.destroyAllWindows()
    gs_queue.put(None)

if __name__ == "__main__":
    main()
