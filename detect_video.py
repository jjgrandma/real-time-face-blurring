from imutils.video import VideoStream
import numpy as np
import cv2
import imutils
import time


prototxt_path = r"C:\Users\HP\Downloads\Telegram Desktop\deploy.prototxt"
model_path = r"C:\Users\HP\Downloads\Telegram Desktop\res10_300x300_ssd_iter_140000.caffemodel"
confidence_threshold = 0.5


net = cv2.dnn.readNetFromCaffe(prototxt_path, model_path)


print("[INFO] Starting video stream from USB DroidCam...")
vs = VideoStream(src=0).start()
time.sleep(2.0)

while True:
    frame = vs.read()
    if frame is None:
        continue
    frame = imutils.resize(frame, width=800)
    (h, w) = frame.shape[:2]

   
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                 (300, 300), (104.0, 177.0, 123.0))
    net.setInput(blob)
    detections = net.forward()


    for i in range(detections.shape[2]):
        conf = detections[0, 0, i, 2]

        
        if conf < confidence_threshold:
            continue

       
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        (startX, startY, endX, endY) = box.astype("int")

       
        startX = max(0, startX)
        startY = max(0, startY)
        endX = min(w, endX)
        endY = min(h, endY)

       
        face = frame[startY:endY, startX:endX]
        face_blur = cv2.GaussianBlur(face, (51, 51), 30)
        frame[startY:endY, startX:endX] = face_blur

   
    cv2.imshow("DroidCam USB Multi-Face Blur", frame)

    # Press 'q' to exit
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break

# Cleanup
cv2.destroyAllWindows()
vs.stop()
