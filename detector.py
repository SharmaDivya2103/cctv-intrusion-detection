"""
detector.py
-----------
Responsibility: run YOLOv8 on a single frame and return ONLY person detections,
in a clean, simple format that tracker.py can consume directly.

--------------------------------------------------------------------------
WHAT YOLO DOES (for interview explanation)
--------------------------------------------------------------------------
YOLO ("You Only Look Once") is a ONE-STAGE object detector. That means it
predicts bounding boxes AND class probabilities in a single forward pass of
a neural network over the whole image -- unlike two-stage detectors (e.g.
Faster R-CNN) which first propose candidate regions and then classify each
region separately. One-stage detection is faster and better suited to
real-time video, at a small accuracy trade-off versus two-stage detectors.

For every detected object, YOLO gives us:
  - a bounding box:      (x1, y1, x2, y2) -- top-left and bottom-right corners
  - a confidence score:  how sure the model is that an object exists there
  - a class ID:          which category the object belongs to (e.g. person, car)

Two extra concepts YOLO applies internally before giving us final boxes:
  - CONFIDENCE THRESHOLDING: discard boxes below a minimum confidence score,
    since very low-confidence boxes are usually noise.
  - NMS (Non-Max Suppression): when the model produces several overlapping
    boxes for the same real object, NMS keeps only the highest-confidence box
    and removes the others. "How much overlap counts as duplicate?" is
    controlled by the IoU threshold.
  - IoU (Intersection over Union): a measure of how much two boxes overlap,
    computed as (overlap area) / (union area). IoU = 1.0 means identical
    boxes, IoU = 0.0 means no overlap at all.

--------------------------------------------------------------------------
WHY WE FILTER TO "PERSON" ONLY
--------------------------------------------------------------------------
YOLOv8's pretrained weights are trained on COCO, which has 80 classes
(person, car, dog, chair, ...). Since this project only cares about people,
we explicitly discard every detection whose class ID is not PERSON_CLASS_ID.
This keeps tracker.py and intrusion.py free of any "what object type is this"
logic -- by the time they see data, it is guaranteed to be a person.
"""

from ultralytics import YOLO
import config


class PersonDetector:
    """Thin wrapper around a YOLOv8 model, specialized to return only people."""

    def __init__(self):
        # Loading the model once in __init__ (not per-frame) is important:
        # reloading a neural network from disk every frame would be extremely slow.
        self.model = YOLO(config.YOLO_MODEL_PATH)

    def detect_people(self, frame):
        """
        Run YOLOv8 on a single BGR frame (as read by OpenCV).

        Returns a list of detections, where each detection is:
            [x1, y1, x2, y2, confidence]
        (all four box coordinates are plain pixel ints, confidence is a float)

        We deliberately return a plain Python list of lists here -- not a
        YOLO-specific object -- so that tracker.py does not need to know
        anything about Ultralytics' internal result format.
        """

        # verbose=False just stops YOLO from printing per-frame logs to console.
        results = self.model(
            frame,
            conf=config.CONFIDENCE_THRESHOLD,
            iou=config.IOU_THRESHOLD,
            verbose=False,
        )

        person_detections = []

        # results is a list (one entry per image passed in -- here, just one frame)
        for result in results:
            boxes = result.boxes  # all detected boxes for this frame

            for box in boxes:
                class_id = int(box.cls[0])

                # Keep this detection ONLY if it is a person.
                if class_id != config.PERSON_CLASS_ID:
                    continue

                # box.xyxy gives [x1, y1, x2, y2] in pixel coordinates directly
                # (as opposed to box.xywh or normalized coordinates), which is
                # the most convenient format for drawing and for the ROI check.
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])

                person_detections.append([
                    int(x1), int(y1), int(x2), int(y2), confidence
                ])

        return person_detections
