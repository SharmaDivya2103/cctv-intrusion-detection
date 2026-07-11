# CCTV Intrusion Detection and Person Tracking System

## 1. Project Overview

A local, CPU-runnable computer vision pipeline that watches a video (simulating
a CCTV feed), detects people using YOLOv8, tracks each person across frames
using DeepSORT so they keep a stable identity, and raises an alert the moment
a tracked person crosses into a restricted zone. Every intrusion event is
logged to a CSV file with a timestamp and Track ID, and the fully annotated
video is saved to disk.

This project intentionally has NO backend framework, database, authentication,
or deployment infrastructure -- it is a single, readable pipeline meant to be
fully understood and confidently explained, not a production system.

## 2. Problem Statement

Manually watching CCTV footage for unauthorized entry into a restricted area
does not scale and is prone to human error/fatigue. This project automates
that specific task: given a fixed camera feed and a defined restricted area,
automatically detect when a person enters it, and record the event.

## 3. System Architecture

```
Input CCTV Video
        ↓
OpenCV Frame Extraction
        ↓
YOLOv8 Person Detection
        ↓
Person Detection Filtering
        ↓
DeepSORT Tracking
        ↓
Persistent Track IDs
        ↓
Restricted-Zone Check
        ↓
State Transition Detection
        ↓
Intrusion Alert + CSV Event Log
        ↓
Annotated Output Video
```

## 4. Pipeline Explanation

1. **Frame extraction** -- `cv2.VideoCapture` reads the input video one frame
   at a time (a video is just a sequence of images).
2. **YOLOv8 detection** -- every frame is passed through a pretrained YOLOv8
   model, which returns bounding boxes, confidence scores, and class IDs for
   everything it recognizes.
3. **Person filtering** -- we discard every detection that isn't class ID 0
   ("person" in COCO), so downstream code only ever deals with people.
4. **DeepSORT tracking** -- person detections are handed to DeepSORT, which
   matches them against existing tracked people (using motion prediction +
   appearance) and assigns/maintains a persistent Track ID per person.
5. **Restricted-zone check** -- for each tracked person, we take their
   bottom-center point and test whether it falls inside the configured
   polygon using `cv2.pointPolygonTest`.
6. **State transition detection** -- we compare this frame's inside/outside
   status to the previous frame's status per Track ID, to detect the exact
   moment of ENTER or EXIT (not every frame of continued presence).
7. **Alert + logging** -- on ENTER, we print a console alert, draw a red box
   and "INTRUSION ALERT" text, and append a row to the CSV log.
8. **Annotated output** -- every frame (with boxes, IDs, zone outline, HUD
   text) is written to the output video file.

## 5. Folder Structure

```
cctv_intrusion_detection/
│
├── main.py            # orchestrates the full pipeline (entry point)
├── detector.py         # YOLOv8 wrapper -> person detections only
├── tracker.py          # DeepSORT wrapper -> persistent Track IDs
├── intrusion.py        # ROI polygon check + ENTER/EXIT state machine + CSV logging
├── config.py           # all paths, thresholds, and the zone polygon
├── requirements.txt
├── README.md
│
├── input/
│   └── input_video.mp4   <- put your test video here
│
└── output/
    ├── annotated_output.mp4  (generated when you run main.py)
    └── intrusion_log.csv     (generated when you run main.py)
```

## 6. Installation Instructions

Requires Python 3.9-3.11.

```bash
# 1. Create and activate a virtual environment (recommended)
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS/Linux

# 2. Install dependencies
pip install -r requirements.txt
```

The first time you run the project, Ultralytics will automatically download
the `yolov8n.pt` pretrained weight file (a few MB) -- this requires an
internet connection once, after which it's cached locally.

## 7. How to Run

1. Place your test video at `input/input_video.mp4`.
2. Run:
   ```bash
   python main.py
   ```
3. A window will open showing the live annotated feed. Press **Q** to stop
   early at any time.
4. When the video ends (or you press Q), check:
   - `output/annotated_output.mp4` -- the saved annotated video
   - `output/intrusion_log.csv` -- the logged ENTER/EXIT events

## 8. How to Configure the Restricted Zone

The zone is a polygon defined in `config.py` as a list of `(x, y)` pixel
coordinates:

```python
RESTRICTED_ZONE = [
    (300, 200),
    (800, 200),
    (900, 600),
    (250, 600),
]
```

**Important: these default coordinates are just an example and will NOT be
correctly positioned for every video.** Coordinates are in raw pixels, in the
same resolution as your input video, so they must be adjusted per video.

**To find your video's resolution:**
```python
import cv2
cap = cv2.VideoCapture("input/input_video.mp4")
print(cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
```

**To pick good polygon points:**
- Pause on a frame (e.g. open the video in any player, or save one frame with
  `cv2.imwrite`) and note the pixel coordinates of the area you want to mark
  as restricted, using an image viewer that shows cursor position, or by
  overlaying a grid.
- Coordinates go in order around the shape (clockwise or counter-clockwise) --
  `main.py` automatically connects the last point back to the first to close
  the polygon.

**To verify the zone looks right:** just run `main.py` -- the cyan polygon
outline is drawn on every frame, so you can visually confirm it lines up with
the area you intend to monitor, then tweak coordinates and re-run.

## 9. YOLO Explanation

YOLO ("You Only Look Once") is a **one-stage** object detector: it predicts
bounding boxes and class probabilities in a single neural network pass over
the whole image, rather than first proposing regions and then classifying
them separately (as two-stage detectors like Faster R-CNN do). This makes it
fast enough for real-time video.

For every object it finds, YOLO outputs:
- a **bounding box**: `(x1, y1, x2, y2)` pixel coordinates of the box corners
- a **confidence score**: how certain the model is an object is really there
- a **class ID**: which of the 80 COCO categories it believes this object is

Two extra concepts YOLO applies internally:
- **Confidence thresholding**: detections below a minimum confidence are
  discarded as likely noise (`CONFIDENCE_THRESHOLD` in `config.py`).
- **NMS (Non-Max Suppression)**: when the model produces multiple overlapping
  boxes for the same real object, NMS keeps only the best one and removes the
  rest. **IoU (Intersection over Union)** -- overlap area divided by union
  area of two boxes -- is the metric NMS uses to decide "how much overlap
  counts as a duplicate" (`IOU_THRESHOLD` in `config.py`).

## 10. DeepSORT Explanation

YOLO re-detects people fresh in every frame with no memory of who was who.
DeepSORT solves the separate problem of **identity persistence** across
frames:

- **Track ID**: a stable integer assigned to one physical person, kept as
  long as DeepSORT keeps successfully re-associating new detections to them.
- **Detection-to-track association**: each frame, DeepSORT decides which new
  detections correspond to which existing tracks, using motion prediction
  and visual appearance together.
- **Kalman filter (intuitive)**: for each track, DeepSORT keeps a simple
  motion model ("where is this object and how fast/what direction is it
  moving") and predicts where it should appear next frame, before even
  seeing new detections.
- **Hungarian algorithm (intuitive)**: given similarity scores between all
  tracks and all new detections, this algorithm finds the single best overall
  one-to-one pairing, efficiently.
- **Appearance embeddings**: a small neural network produces a numeric
  "visual fingerprint" for each detected person crop. Similar fingerprints
  across frames strongly suggest the same person, even if their position
  changed a lot -- this is what allows re-identification through brief
  occlusion, where position alone would be ambiguous.
- **Track creation / confirmation**: a new detection that matches no existing
  track starts a tentative track; only after `N_INIT` consecutive successful
  matches does it become "confirmed" and eligible for display/alerts. This
  filters out one-off false detections.
- **Track deletion**: a track unmatched for `MAX_AGE` consecutive frames is
  deleted, preventing stale IDs from persisting forever.
- **Occlusion handling**: during a brief occlusion, DeepSORT keeps predicting
  the track's position via the Kalman filter instead of deleting it
  immediately, and re-associates the person to the same ID once they
  reappear, using both position and appearance similarity.
- **ID switch**: a failure mode where two people's identities get swapped,
  most likely when both their motion and appearance are ambiguous (e.g. two
  similarly-dressed people crossing paths closely). This is a genuine
  limitation of appearance+motion-based tracking, not something this project
  fully solves.

## 11. Intrusion Detection Logic

For each tracked person, we compute a single reference point representing
"where they are": the **bottom-center of their bounding box**. We use
bottom-center rather than the box center because a restricted zone represents
a real, physical, ground-level area, and the bottom-center of a standing
person's box approximates where their feet touch the ground far better than
the geometric center of the box (which sits around chest height).

We then test that point against the configured polygon using
`cv2.pointPolygonTest(polygon, point, measureDist=False)`, which returns:
- `> 0` if the point is inside the polygon
- `= 0` if the point is exactly on the polygon boundary
- `< 0` if the point is outside the polygon

We treat `>= 0` as "inside" for this project.

## 12. Event-State Logic

We keep a dictionary `track_state[track_id] -> True (inside) / False (outside)`.
On every frame, for every tracked person, we compare their current
inside/outside status to their previous stored status:

- `previous == False` and `current == True` → **ENTER** event (log it)
- `previous == True` and `current == False` → **EXIT** event (log it)
- no change → do nothing

This ensures we log the *moment of transition* only, not every frame a
person happens to remain inside the zone -- which is what prevents duplicate
"new intrusion" alerts every single frame.

When a Track ID disappears (DeepSORT deletes it), its stored state is removed
so it doesn't accumulate indefinitely in memory.

**Limitation:** this logic is entirely keyed on Track ID. If DeepSORT suffers
an ID switch, this state machine has no way to detect that the identity
underlying a given Track ID has actually changed -- it will keep treating it
as continuous.

## 13. Output Files

- `output/annotated_output.mp4` -- input video re-encoded with bounding
  boxes, Track IDs, zone polygon, and HUD text drawn on every frame.
- `output/intrusion_log.csv` -- columns: `timestamp, track_id, event_type`
  (`event_type` is `ENTER` or `EXIT`).

## 14. Common Errors and Troubleshooting

| Problem | Likely cause / fix |
|---|---|
| `ERROR: Input video not found` | Make sure your file is at `input/input_video.mp4` exactly (name and extension matter). |
| `ERROR: Could not open video file` | Codec issue -- try re-exporting the video as standard H.264 MP4. |
| Window opens but freezes/is slow | Expected on CPU with larger videos; try a smaller `yolov8n.pt` resolution video, or a shorter clip, for faster iteration while studying the code. |
| Zone polygon looks wrong on video | Your `RESTRICTED_ZONE` coordinates don't match this video's resolution -- see Section 8. |
| No people detected at all | Check `CONFIDENCE_THRESHOLD` isn't too high, and confirm people are actually visible/large enough in the frame. |
| Everyone gets a new Track ID every frame | `N_INIT`/`MAX_AGE` too strict for very fast motion or low frame rate; also confirm `frame` is being passed into `tracker.update_tracks`. |
| First run is slow / seems stuck | Ultralytics is downloading `yolov8n.pt` the first time -- needs internet, only happens once. |

## 15. Limitations

- Single fixed camera only; no multi-camera handoff.
- CPU inference is fine for a demo/interview but not real-time at high
  resolution/frame rate at scale.
- No re-identification across camera restarts (Track IDs reset each run).
- Restricted zone is a single static polygon; does not adapt to camera
  movement.
- Susceptible to DeepSORT ID switches in dense-crowd or crossing-path
  scenarios, which can affect ENTER/EXIT accuracy for those individuals.
- No persistence of intrusion history beyond a single run's CSV file.

## 16. Future Improvements

- Support multiple restricted zones with independent labels/logs.
- GPU inference for real-time performance at higher resolution.
- Multi-camera support with per-camera zone configuration.
- A lightweight local dashboard to review historical CSV logs (still without
  adding a database/web framework to the core pipeline).
- Re-identification models to recover from ID switches more gracefully.

## 17. Interview Questions and Answers

1. **What is the difference between object detection and object tracking?**
   Detection finds objects and their location/class in a single frame, with
   no memory between frames. Tracking maintains a persistent identity for
   the same object across a sequence of frames over time.

2. **Why is OpenCV used?**
   For reading/writing video frame-by-frame, drawing annotations (boxes,
   text, polygons), and geometry utilities like `pointPolygonTest` -- it's
   the standard, well-supported tool for these classic CV I/O operations.

3. **Why is YOLO suitable for real-time applications?**
   It's a one-stage detector -- one forward pass produces all boxes and
   classes at once, which is much faster than two-stage approaches that
   first propose then classify regions separately.

4. **What is a bounding box?**
   A rectangle, typically defined by its corner coordinates `(x1, y1, x2, y2)`,
   marking where an object is located in an image.

5. **What is confidence thresholding?**
   Discarding detections whose confidence score falls below a chosen minimum,
   to filter out likely-noise predictions.

6. **What is IoU?**
   Intersection over Union: overlap area between two boxes divided by their
   combined (union) area -- a measure of how much two boxes overlap, from 0
   (no overlap) to 1 (identical).

7. **What is NMS?**
   Non-Max Suppression: a post-processing step that removes duplicate
   overlapping boxes for the same object, keeping only the highest-confidence
   one, using IoU as the overlap measure.

8. **Why do we need DeepSORT if YOLO already detects people?**
   YOLO has no memory across frames -- each detection is independent. DeepSORT
   adds persistent identity so we know "this is the same person as last
   frame," which intrusion logic and event counting fundamentally depend on.

9. **What is a Track ID?**
   A stable integer identifier assigned by the tracker to one physical
   person, maintained as long as the tracker keeps re-associating new
   detections to that same identity.

10. **How does DeepSORT associate detections between frames?**
    By combining motion similarity (predicted position from a Kalman filter)
    and appearance similarity (embedding vectors from a small neural net),
    then solving the resulting best-match assignment with the Hungarian
    algorithm.

11. **What is the role of the Kalman filter?**
    It predicts each track's next position based on its previous motion,
    giving the tracker an expected location to match new detections against
    even before comparing appearance.

12. **What is the Hungarian algorithm used for?**
    Solving the optimal one-to-one assignment problem: given similarity
    scores between all tracks and all new detections, it finds the overall
    best pairing efficiently.

13. **What are appearance embeddings?**
    Numeric "visual fingerprint" vectors produced by a small neural network
    from each detected person's image crop, used to tell people apart (or
    re-identify the same person) based on how they look, not just where they
    are.

14. **What happens during occlusion?**
    The tracker keeps predicting the occluded track's position via the
    Kalman filter instead of immediately deleting it, and re-associates it
    to the same ID once the person reappears, using position and appearance.

15. **What is an ID switch?**
    A tracking failure where two different people's Track IDs get swapped or
    confused, typically when their motion and/or appearance are too similar
    to reliably distinguish -- e.g. crossing paths closely.

16. **How is the restricted zone represented?**
    As a polygon: an ordered list of `(x, y)` pixel coordinate points,
    defined in `config.py`, connected in sequence and closed back to the
    first point.

17. **Why use the bottom-center point of the bounding box?**
    It approximates a standing person's actual ground/foot position far
    better than the box's geometric center, which sits around chest height.

18. **How does pointPolygonTest work conceptually?**
    It checks whether a given point lies inside, on the edge of, or outside
    a closed polygon, returning a positive, zero, or negative result
    respectively.

19. **How do you prevent duplicate intrusion alerts?**
    By storing each track's previous inside/outside state and only logging
    an event on a state *transition* (outside→inside or inside→outside), not
    on every frame the person happens to remain inside.

20. **What happens if a person leaves and re-enters?**
    Their state goes True→False (EXIT logged) then False→True again (a new
    ENTER logged) -- as long as the same Track ID persists, this is handled
    correctly by the transition logic.

21. **What happens if tracking loses a person?**
    After `MAX_AGE` frames unmatched, DeepSORT deletes the track; if they
    reappear later, they typically get treated as a brand-new Track ID
    (unless re-identification recovers the old one), and their old state
    entry is cleaned up.

22. **What are the main limitations of the project?**
    CPU-only real-time performance limits, single static zone/camera, no
    persistent re-identification across runs, and vulnerability to DeepSORT
    ID switches in crowded/crossing scenarios.

23. **How would you improve accuracy?**
    Use a larger YOLOv8 variant, run on GPU, tune confidence/IoU thresholds
    for the specific camera, and/or use a stronger re-identification
    embedding model for DeepSORT.

24. **How would you process multiple CCTV cameras?**
    Run one independent pipeline instance per camera stream (each with its
    own detector/tracker/zone config), since each is an independent video
    source with independent tracked identities.

25. **How would you deploy this system in a real environment?**
    Package the pipeline as a service reading from a live RTSP/camera stream
    instead of a file, run inference on GPU hardware for real-time throughput,
    and route alerts/logs to whatever monitoring system the deployment
    requires -- while keeping the detection/tracking/intrusion-logic core
    exactly as modular as it is here.
