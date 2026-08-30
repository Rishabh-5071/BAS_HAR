import cv2
import numpy as np
import time
import json
import threading
import pyttsx3

PINK_LOWER = np.array([155, 90, 130])
PINK_UPPER = np.array([179, 255, 255])
YELLOW_LOWER = np.array([15, 90, 140])
YELLOW_UPPER = np.array([45, 255, 255])
MIN_AREA = 800
CONFIRM_FRAMES = 8  # how many consecutive frames a signal must hold before we trust it

LOG_FILE = "experiment_log.txt"

# States
IDLE = "IDLE (outer box closed)"
OPENED = "OPENED (both boxes visible)"
PINK_REMOVED = "PINK REMOVED"
COMPLETE = "COMPLETE"
ERROR = "ERROR"

def find_box(hsv, lower, upper, min_area=MIN_AREA):
    mask = cv2.inRange(hsv, lower, upper)
    mask = cv2.erode(mask, None, iterations=2)
    mask = cv2.dilate(mask, None, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < min_area:
        return None
    return cv2.boundingRect(largest)

def speak(text):
    def _run():
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    threading.Thread(target=_run, daemon=True).start()

def log_event(message):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    entry = {"timestamp": timestamp, "event": message}
    with open(LOG_FILE, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"[LOG] {timestamp} - {message}")

# FSM tracking variables
current_state = IDLE
last_raw_signal = None
stable_count = 0
alert_fired = False

cap = cv2.VideoCapture(0)
log_event("Session started. Waiting for outer box to open.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    pink_box = find_box(hsv, PINK_LOWER, PINK_UPPER)
    yellow_box = find_box(hsv, YELLOW_LOWER, YELLOW_UPPER)
    pink_visible = pink_box is not None
    yellow_visible = yellow_box is not None
    raw_signal = (pink_visible, yellow_visible)

    # Debounce: only trust a signal once it's held steady for CONFIRM_FRAMES
    if raw_signal == last_raw_signal:
        stable_count += 1
    else:
        stable_count = 0
    last_raw_signal = raw_signal
    confirmed = stable_count == CONFIRM_FRAMES  # fires exactly once per stable change

    if confirmed and current_state != ERROR and current_state != COMPLETE:
        if current_state == IDLE:
            if raw_signal == (True, True):
                current_state = OPENED
                log_event("Step 2 confirmed: outer box opened, both boxes visible.")

        elif current_state == OPENED:
            if raw_signal == (False, True):
                current_state = PINK_REMOVED
                log_event("Step 3 confirmed: pink box removed (correct order).")
            elif raw_signal == (True, False):
                current_state = ERROR
                log_event("ALERT: out-of-order step - yellow box removed before pink box.")
                speak("Alert. Out of order step detected. Yellow box was removed before pink box.")
                alert_fired = True
            elif raw_signal == (False, False):
                current_state = ERROR
                log_event("ALERT: skipped step - both boxes removed without confirming pink box first.")
                speak("Alert. Skipped step detected. Please remove the pink box before the yellow box.")
                alert_fired = True

        elif current_state == PINK_REMOVED:
            if raw_signal == (False, False):
                current_state = COMPLETE
                log_event("Step 4 confirmed: yellow box removed. Experiment sequence complete.")
                speak("Experiment sequence complete.")

    # Draw boxes
    if pink_box:
        x, y, w, h = pink_box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (147, 20, 255), 2)
    if yellow_box:
        x, y, w, h = yellow_box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)

    color = (0, 0, 255) if current_state == ERROR else (0, 255, 0) if current_state == COMPLETE else (255, 255, 255)
    cv2.putText(frame, f"State: {current_state}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.putText(frame, "Press 'r' to reset, 'q' to quit", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("Experiment Sequence Tracker", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('r'):
        current_state = IDLE
        last_raw_signal = None
        stable_count = 0
        alert_fired = False
        log_event("Session reset by user.")

cap.release()
cv2.destroyAllWindows()