# 🎀 Advanced Aesthetic Face Mood Detector 🎀
# pip install deepface opencv-python tf-keras tensorflow

import cv2
import time
from deepface import DeepFace

cap = cv2.VideoCapture(0)
last_capture = 0
pulse = 0

COLOR_MAP = {
    "happy": (0, 255, 0),   # neon green 💚
    "angry": (0, 0, 255),   # red ❤️
    "sad": (255, 120, 120), # soft blue 💙
}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    try:
        results = DeepFace.analyze(
            frame,
            actions=['emotion'],
            detector_backend='opencv',
            enforce_detection=False
        )

        face = results[0].get('region', {})
        emotion = results[0]['dominant_emotion']

        x = face.get('x', 80)
        y = face.get('y', 80)
        w = face.get('w', 220)
        h = face.get('h', 220)

        # 🎀 make box follow face but with comfy padding
        pad = 30
        x1 = max(x - pad, 0)
        y1 = max(y - pad, 0)
        x2 = min(x + w + pad, frame.shape[1])
        y2 = min(y + h + pad, frame.shape[0])

        color = COLOR_MAP.get(emotion, (255, 255, 255))

        # ❤️ angry pulse border
        thickness = 3
        if emotion == 'angry':
            pulse = (pulse + 1) % 6
            thickness = 3 + pulse

        # 💚 rounded-ish roomy rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        # ✨ sparkle filter when happy
        if emotion == 'happy':
            for sx, sy in [(x1 - 10, y1 - 10), (x2 + 5, y1), (x1, y2 + 5)]:
                if 0 <= sx < frame.shape[1] and 0 <= sy < frame.shape[0]:
                    cv2.putText(frame, '✨', (sx, sy), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # 📸 auto save happy screenshot every 3 sec
            now = time.time()
            if now - last_capture > 3:
                filename = f"happy_{int(now)}.jpg"
                cv2.imwrite(filename, frame)
                last_capture = now

        # 🎀 aesthetic story overlay text
        cv2.putText(
            frame,
            f"Mood: {emotion}",
            (x1, max(y1 - 15, 30)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            color,
            2,
        )

    except Exception as e:
        cv2.putText(frame, "detecting... ✨", (30, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

    cv2.imshow("Mood Detector", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
