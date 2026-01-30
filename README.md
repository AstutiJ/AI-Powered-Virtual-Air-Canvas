# AI-Powered Virtual Air Canvas

A Python project using MediaPipe and OpenCV to draw in the air with hand gestures.

## Features
- Draw with index finger
- Erase with open palm (wide area)
- Select colors or clear with gestures
- Press 'c' to clear

## Setup
1. Install dependencies: `pip install opencv-python mediapipe numpy`
2. Download hand_landmarker.task from [Google's link](https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task)
3. Run: `python air_canva.py`

## Gestures
- Index only: Draw
- Index + Middle: Select color/clear
- Open palm: Erase (after selecting eraser)

Built while learning Python, OpenCV, and MediaPipe. Feedback welcome!
