"""Real-time Face Emotion Detector.

Detects faces with OpenCV Haar cascades and classifies emotions
(happy, sad, angry, surprise, fear, disgust, neutral) using a
pre-trained FER model (via the `fer` package, TensorFlow backend).

Usage:
    python emotion_detector.py            # webcam
    python emotion_detector.py photo.jpg  # single image
"""
import sys
import cv2

EMOJI = {
    "happy": "😊", "sad": "😢", "angry": "😠", "surprise": "😲",
    "fear": "😨", "disgust": "🤢", "neutral": "😐",
}

def load_detector():
    from fer import FER
    return FER(mtcnn=True)

def annotate(frame, results):
    for face in results:
        x, y, w, h = face["box"]
        emotion, score = max(face["emotions"].items(), key=lambda kv: kv[1])
        label = f"{EMOJI.get(emotion, '')} {emotion} {score:.0%}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame

def run_webcam(detector):
    cap = cv2.VideoCapture(0)
    print("Press Q to quit")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        results = detector.detect_emotions(frame)
        cv2.imshow("Face Emotion Detector", annotate(frame, results))
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()

def run_image(detector, path):
    img = cv2.imread(path)
    if img is None:
        raise SystemExit(f"Could not read {path}")
    results = detector.detect_emotions(img)
    for face in results:
        emotion, score = max(face["emotions"].items(), key=lambda kv: kv[1])
        print(f"{EMOJI.get(emotion, '')} {emotion}: {score:.1%}")
    cv2.imwrite("output.jpg", annotate(img, results))
    print("Saved annotated image to output.jpg")

if __name__ == "__main__":
    detector = load_detector()
    if len(sys.argv) > 1:
        run_image(detector, sys.argv[1])
    else:
        run_webcam(detector)
