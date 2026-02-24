import cv2
import numpy as np
from djitellopy import tello
import time
import threading

# ---------------- Tello Setup ----------------
me = tello.Tello()
me.connect()
print("Battery:", me.get_battery())

me.send_command_without_return("command")
time.sleep(0.5)
me.send_command_without_return("streamoff")
time.sleep(0.5)
me.send_command_without_return("streamon")
time.sleep(1.2)

# ---------------- Video Stream (UDP) ----------------
VIDEO_STREAM_URL = "udp://@0.0.0.0:11111"
cap = cv2.VideoCapture(VIDEO_STREAM_URL, cv2.CAP_FFMPEG)
cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)

if not cap.isOpened():
    print("❌ Failed to open video stream")
    exit()
else:
    print("✅ Video stream active")

# ---------------- Takeoff ----------------
me.takeoff()
me.send_rc_control(0, 0, 25, 0)
time.sleep(2)

# ---------------- Face Tracking Params ----------------
w, h = 360, 240
fbRange = [6200, 6800]
pid = [0.4, 0.4, 0]
pError = 0

# ---------------- Face Detection ----------------
def findFace(img):
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    imgGray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(imgGray, 1.1, 5)

    myFaceListC = []
    myFaceListArea = []

    for (x, y, w, h) in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cx = x + w // 2
        cy = y + h // 2
        area = w * h
        cv2.circle(img, (cx, cy), 5, (0, 255, 0), cv2.FILLED)
        myFaceListC.append((cx, cy))
        myFaceListArea.append(area)

    if myFaceListArea:
        i = myFaceListArea.index(max(myFaceListArea))
        return img, [myFaceListC[i], myFaceListArea[i]]
    else:
        return img, [[0, 0], 0]

# ---------------- PID Control ----------------
def trackFace(info, w, pid, pError):
    area = info[1]
    x, y = info[0]
    fb = 0

    error = x - w // 2
    speed = pid[0] * error + pid[1] * (error - pError)
    speed = int(np.clip(speed, -100, 100))

    if fbRange[0] < area < fbRange[1]:
        fb = 0
    elif area > fbRange[1]:
        fb = -20
    elif area < fbRange[0] and area != 0:
        fb = 20

    if x == 0:
        speed = 0
        error = 0

    me.send_rc_control(0, fb, 0, speed)
    return error

# ---------------- Video Thread ----------------
latest_frame = None
stop_video = False

def video_loop():
    global latest_frame
    while not stop_video:
        ret, frame = cap.read()
        if ret and frame is not None:
            latest_frame = cv2.resize(frame, (w, h))

video_thread = threading.Thread(target=video_loop, daemon=True)
video_thread.start()

# ---------------- Main Loop ----------------
try:
    while True:
        if latest_frame is None:
            continue

        img = latest_frame.copy()
        img, info = findFace(img)
        pError = trackFace(info, w, pid, pError)

        cv2.imshow("Face Tracking", img)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    pass

# ---------------- Cleanup ----------------
stop_video = True
video_thread.join()

cap.release()
cv2.destroyAllWindows()
me.land()
me.end()
