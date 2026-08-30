import cv2
import numpy as np

PINK_LOWER = np.array([155, 90, 130])
PINK_UPPER = np.array([179, 255, 255])

YELLOW_LOWER = np.array([15, 90, 140])
YELLOW_UPPER = np.array([45, 255, 255])

MIN_AREA = 800  # ignore tiny noise blobs; raise/lower if boxes are small/large in frame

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
    return cv2.boundingRect(largest)  # x, y, w, h

cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    pink_box = find_box(hsv, PINK_LOWER, PINK_UPPER)
    yellow_box = find_box(hsv, YELLOW_LOWER, YELLOW_UPPER)

    if pink_box:
        x, y, w, h = pink_box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (147, 20, 255), 2)
        cv2.putText(frame, "PINK BOX", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (147, 20, 255), 2)

    if yellow_box:
        x, y, w, h = yellow_box
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
        cv2.putText(frame, "YELLOW BOX", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    status = f"Pink: {'YES' if pink_box else 'no'}   Yellow: {'YES' if yellow_box else 'no'}"
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    cv2.imshow("Box Detection - press q to quit", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()