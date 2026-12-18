# Face Emotion Detector 😊😠😲

Real-time face emotion detection from your **webcam** or a photo — happy, sad, angry, surprise, fear, disgust, neutral — with confidence scores and emoji labels.

Built with **OpenCV** + a pre-trained **FER deep learning model** (MTCNN face detection).

## Demo
```
$ python emotion_detector.py photo.jpg
😊 happy: 94.2%
Saved annotated image to output.jpg
```

## Quick start
```bash
pip install -r requirements.txt
python emotion_detector.py            # live webcam (press Q to quit)
python emotion_detector.py photo.jpg  # single image
```

## How it works
1. **MTCNN** detects faces in each frame
2. A CNN trained on the FER-2013 dataset classifies 7 emotions
3. The top emotion + confidence is drawn on the frame in real time

## Roadmap
- [ ] Emotion timeline graph for videos
- [ ] Multi-face tracking with IDs
- [ ] Streamlit web demo
- [ ] Hindi/Hinglish labels

## License
MIT
