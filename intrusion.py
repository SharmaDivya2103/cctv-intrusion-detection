"""
intrusion.py
------------
Responsibility: everything about the restricted zone -- geometry (is a point
inside the polygon?) and event-state logic (did someone just ENTER or EXIT?)
and CSV logging.

This file deliberately knows NOTHING about YOLO or DeepSORT. It only deals
with plain track IDs and (x, y) points. That separation is intentional: you
could swap YOLO+DeepSORT for a completely different detector/tracker and
this file would not need to change at all.
"""

import csv
import os
from datetime import datetime

import cv2
import numpy as np

import config


def get_reference_point(bbox):
    """
    Given a bounding box (x1, y1, x2, y2), return the single (x, y) point
    used to represent "where this person is" for the zone check.

    WHY BOTTOM-CENTER, NOT THE BOX CENTER:
    A restricted zone drawn on the ground/floor represents a real physical
    area. A standing person's bounding box extends from their feet up to
    their head, so the CENTER of the box is roughly at chest/torso height in
    the image -- which does not correspond to where their feet are actually
    standing. The BOTTOM-CENTER of the box is a much closer approximation of
    the person's actual ground contact point, so it gives a far more
    accurate answer to "is this person physically standing inside the zone".
    """
    x1, y1, x2, y2 = bbox
    center_x = int((x1 + x2) / 2)
    bottom_y = int(y2)
    return (center_x, bottom_y)


def is_person_inside_restricted_zone(point, zone_polygon):
    """
    point: (x, y) reference point for a person
    zone_polygon: list of (x, y) tuples defining the restricted zone

    Uses OpenCV's pointPolygonTest, which (conceptually) casts the polygon
    as a closed shape and determines whether a given point lies inside it,
    outside it, or exactly on its edge.

    pointPolygonTest returns:
        > 0  -> point is INSIDE the polygon
        = 0  -> point is exactly ON the polygon edge
        < 0  -> point is OUTSIDE the polygon

    We pass measureDist=False because we only care about inside/outside,
    not the exact distance to the nearest edge -- that keeps this fast.
    """
    polygon_array = np.array(zone_polygon, dtype="int32")

    result = cv2.pointPolygonTest(polygon_array, point, False)
    return result >= 0


class IntrusionManager:
    """
    Owns:
      - the previous inside/outside state of every currently-tracked person
      - writing new ENTER/EXIT events to the CSV log
      - cleaning up state for tracks that no longer exist

    EVENT-STATE LOGIC (explained plainly):
    We keep a dictionary: track_state[track_id] = True (inside) / False (outside).
    Every frame, for every currently tracked person, we compute their CURRENT
    inside/outside status and compare it to their PREVIOUS status:

        previous == False and current == True   -> just ENTERED  (log ENTER)
        previous == True  and current == False   -> just EXITED   (log EXIT)
        previous == current                      -> no change, do nothing

    This is what stops us from logging a new "intrusion" on every single
    frame that a person happens to stand inside the zone -- we only log the
    MOMENT of transition, not every frame of continued presence.

    LIMITATION: this logic is keyed entirely on track_id. If DeepSORT
    suffers an ID SWITCH (see tracker.py), this state machine has no way to
    know that "track 7" is now actually a different physical person than
    before -- it will simply continue treating them as the same entity.
    This is a known, explainable limitation of ID-based event systems.
    """

    def __init__(self):
        self.track_state = {}  # track_id -> True (inside) / False (outside)
        self._init_csv()

    def _init_csv(self):
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        # Create the CSV fresh each run, with a header row.
        with open(config.OUTPUT_CSV_PATH, mode="w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "track_id", "event_type"])

    def _log_event(self, track_id, event_type):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(config.OUTPUT_CSV_PATH, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([timestamp, track_id, event_type])

        print(f"[ALERT] {timestamp} | Track ID {track_id} | {event_type}")

    def update(self, tracks):
        """
        tracks: list of {"track_id": int, "bbox": (x1,y1,x2,y2)} for THIS frame.

        Returns a list of dicts, one per track, with intrusion info added:
            {"track_id", "bbox", "is_inside", "just_entered"}
        so main.py can decide how to draw/alert without repeating this logic.
        """
        results = []
        current_frame_ids = set()

        for track in tracks:
            track_id = track["track_id"]
            bbox = track["bbox"]
            current_frame_ids.add(track_id)

            point = get_reference_point(bbox)
            is_inside = is_person_inside_restricted_zone(point, config.RESTRICTED_ZONE)

            previous_inside = self.track_state.get(track_id, False)

            just_entered = False
            if is_inside and not previous_inside:
                just_entered = True
                self._log_event(track_id, "ENTER")
            elif (not is_inside) and previous_inside:
                self._log_event(track_id, "EXIT")

            # Update stored state for next frame's comparison.
            self.track_state[track_id] = is_inside

            results.append({
                "track_id": track_id,
                "bbox": bbox,
                "is_inside": is_inside,
                "just_entered": just_entered,
            })

        # Clean up state for tracks that have disappeared (DeepSORT deleted
        # them), so stale track IDs don't accumulate in memory forever.
        stale_ids = [tid for tid in self.track_state if tid not in current_frame_ids]
        for tid in stale_ids:
            del self.track_state[tid]

        return results
