# CCTV Intrusion Detection and Person Tracking

## Overview

This project implements a CCTV-based intrusion detection system that detects people in a video, tracks them across frames, and raises an alert whenever someone enters a predefined restricted area. The system combines YOLOv8 for person detection, DeepSORT for multi-object tracking, and OpenCV for video processing and visualization.

The detected intrusion events are logged with timestamps and Track IDs, and an annotated output video is generated for review.

---

## Features

- Person detection using YOLOv8
- Multi-object tracking with DeepSORT
- Polygon-based restricted zone
- ENTER/EXIT event detection using state transitions
- Timestamped CSV intrusion logs
- Annotated output video with bounding boxes and Track IDs

---

## Project Structure

```
cctv-intrusion-detection/
│
├── config.py
├── detector.py
├── intrusion.py
├── tracker.py
├── main.py
├── requirements.txt
└── README.md
```

---

## Installation

Install the required dependencies:

```bash
pip install -r requirements.txt
```

The project uses the pretrained **YOLOv8n** model from Ultralytics. If the model weights are not available locally, they will be downloaded automatically during the first run.

---

## Running the Project

Place the input CCTV video inside the `input` folder and run:

```bash
python main.py
```

The processed video and intrusion log will be saved inside the `output` folder.

---

## Detection Pipeline

```
Input Video
      │
      ▼
YOLOv8 Person Detection
      │
      ▼
DeepSORT Tracking
      │
      ▼
Restricted Zone Check
      │
      ▼
ENTER / EXIT Detection
      │
      ▼
CSV Log + Annotated Video
```

---

## Technologies Used

- Python
- OpenCV
- YOLOv8
- DeepSORT
- NumPy
- Pandas

---

## Future Improvements

- Support multiple restricted zones
- Improve real-time performance using GPU inference
- Support live CCTV streams
- Add a dashboard for reviewing intrusion logs

---

## Author

Developed as a self-project to explore computer vision techniques for real-time surveillance and intrusion detection.
