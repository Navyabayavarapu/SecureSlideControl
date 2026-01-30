import cv2
import pyautogui
import numpy as np
import time

# ------------------- CAMERA -------------------
cap = cv2.VideoCapture(0)

# ------------------- FACE CASCADE -------------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ------------------- FACULTY REGISTRATION -------------------
print("📸 Faculty Registration: Look at the camera")

registered_faces = []
capture_time = 5  # seconds
start_time = time.time()

while time.time() - start_time < capture_time:
    ret, frame = cap.read()
    if not ret:
        continue

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = gray[y:y+h, x:x+w]
        face = cv2.resize(face, (100, 100))
        registered_faces.append(face)
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)

    cv2.putText(frame, "Registering Faculty...",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                (0, 255, 0), 2)

    cv2.imshow("Faculty Registration", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyWindow("Faculty Registration")

if len(registered_faces) < 10:
    print("❌ Face registration failed. Try again.")
    cap.release()
    exit()

faculty_face = np.mean(registered_faces, axis=0)
print("✅ Faculty Registered Successfully")

# ------------------- GESTURE CONFIG -------------------
lower_skin = np.array([0, 20, 70], dtype=np.uint8)
upper_skin = np.array([20, 255, 255], dtype=np.uint8)

AUTHORIZED = False
last_action_time = 0
ACTION_DELAY = 1.5
STATE = "CENTER"

# ------------------- MAIN LOOP -------------------
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w, _ = frame.shape

    # ---------- FACE AUTHORIZATION ----------
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
    AUTHORIZED = False

    for (x, y, fw, fh) in faces:
        face = gray[y:y+fh, x:x+fw]
        face = cv2.resize(face, (100, 100))
        diff = np.mean(np.abs(face - faculty_face))

        if diff < 40:  # threshold
            AUTHORIZED = True
            cv2.rectangle(frame, (x, y), (x+fw, y+fh), (0, 255, 0), 2)
        else:
            cv2.rectangle(frame, (x, y), (x+fw, y+fh), (0, 0, 255), 2)

    status = "AUTHORIZED 🔐" if AUTHORIZED else "UNAUTHORIZED ❌"
    color = (0, 255, 0) if AUTHORIZED else (0, 0, 255)
    cv2.putText(frame, status, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    # ---------- HAND GESTURE ----------
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    mask = cv2.GaussianBlur(mask, (5, 5), 0)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if AUTHORIZED and contours:
        hand = max(contours, key=cv2.contourArea)

        if cv2.contourArea(hand) > 6000:
            x, y, cw, ch = cv2.boundingRect(hand)
            cx = x + cw // 2
            cv2.rectangle(frame, (x, y), (x+cw, y+ch), (255, 0, 0), 2)

            left = w * 0.4
            right = w * 0.6
            now = time.time()

            if now - last_action_time > ACTION_DELAY:
                if cx < left and STATE == "CENTER":
                    pyautogui.press("left")
                    print("👈 PREVIOUS SLIDE")
                    STATE = "LEFT"
                    last_action_time = now

                elif cx > right and STATE == "CENTER":
                    pyautogui.press("right")
                    print("👉 NEXT SLIDE")
                    STATE = "RIGHT"
                    last_action_time = now

                elif left <= cx <= right:
                    STATE = "CENTER"

    # ---------- KEYBOARD FALLBACK (VOICE DEMO) ----------
    key = cv2.waitKey(1) & 0xFF
    if AUTHORIZED:
        if key == ord('n'):
            pyautogui.press("right")
            print("⌨️ NEXT SLIDE (keyboard)")
        elif key == ord('p'):
            pyautogui.press("left")
            print("⌨️ PREVIOUS SLIDE (keyboard)")

    # ---------- GUIDES ----------
    cv2.line(frame, (int(w*0.4), 0), (int(w*0.4), h), (255, 255, 255), 1)
    cv2.line(frame, (int(w*0.6), 0), (int(w*0.6), h), (255, 255, 255), 1)

    cv2.imshow("Secure Slide Control 🔐", frame)

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()