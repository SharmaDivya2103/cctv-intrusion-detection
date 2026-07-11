"""
tracker.py
----------
Responsibility: take per-frame person detections from detector.py and turn
them into PERSISTENT tracked people with stable IDs across frames, using
DeepSORT.

--------------------------------------------------------------------------
WHY YOLO ALONE IS NOT ENOUGH (for interview explanation)
--------------------------------------------------------------------------
YOLO detects people independently in every single frame. It has NO concept
of "this is the same person I saw in the last frame." If you ran only YOLO,
frame 1's detection and frame 2's detection of the same walking person are
two completely unrelated boxes with no shared identity.

For intrusion detection we specifically need to answer: "has THIS SPECIFIC
person crossed into the zone", and to avoid re-alerting on the same person
every frame. That requires an identity that persists across frames -- which
is exactly what a multi-object tracker like DeepSORT provides.

--------------------------------------------------------------------------
WHAT DEEPSORT DOES, CONCEPTUALLY (no math, interview-level)
--------------------------------------------------------------------------
- TRACK ID: a stable integer identifier for one physical person, assigned
  once and kept as long as DeepSORT keeps re-associating detections to them.

- DETECTION-TO-TRACK ASSOCIATION: on every new frame, DeepSORT must decide
  which of THIS frame's new boxes corresponds to which of the EXISTING
  tracks from previous frames. It does this using two signals combined:
    1. Motion / position similarity (via a Kalman filter, see below)
    2. Visual appearance similarity (via appearance embeddings, see below)

- KALMAN FILTER (intuitive level): for each existing track, DeepSORT keeps a
  simple physics-like model of "where is this object, and how fast/direction
  is it moving" and uses that to PREDICT where the box should appear in the
  next frame, even before seeing the new detections. New detections that land
  close to a track's prediction are strong candidates for a match.

- HUNGARIAN ALGORITHM (intuitive level): once we have a bunch of
  "track vs. new-detection" similarity scores, we need to decide the single
  best overall pairing (each track gets at most one detection, each
  detection goes to at most one track). The Hungarian algorithm solves
  exactly this "optimal one-to-one assignment" problem efficiently.

- APPEARANCE EMBEDDINGS: alongside motion, DeepSORT runs a small neural
  network over each cropped person image to produce a numeric "visual
  fingerprint" (embedding). Two crops of the same person produce similar
  embeddings even if their positions moved a lot -- this is what lets
  DeepSORT re-identify someone correctly even through a brief occlusion,
  where position alone would be ambiguous or wrong.

- TRACK CREATION / CONFIRMATION: a brand-new detection that doesn't match
  any existing track starts a "tentative" track. Only after it is
  successfully matched for N_INIT consecutive frames does it become
  "confirmed" -- this filters out one-off false detections from ever
  becoming a real, alertable Track ID.

- TRACK DELETION: if a track goes unmatched for MAX_AGE consecutive frames
  (person left the frame, or tracking lost them), DeepSORT deletes the
  track. This prevents stale IDs from lingering forever.

- OCCLUSION HANDLING: when a person briefly walks behind another object,
  DeepSORT does NOT delete their track immediately -- it keeps predicting
  their position via the Kalman filter for a while (up to MAX_AGE frames),
  and if a new detection reappears nearby with a matching appearance
  embedding, it is re-associated to the SAME track ID rather than treated
  as a new person.

- ID SWITCH: a failure case where DeepSORT incorrectly assigns two
  different people's identities -- e.g. two people cross paths and their
  Track IDs get swapped. This mainly happens when both motion prediction
  AND appearance embeddings are ambiguous (e.g. similarly dressed people
  crossing paths). This is a real limitation, discussed further in the
  README.
"""

from deep_sort_realtime.deepsort_tracker import DeepSort
import config


class PersonTracker:
    """Thin wrapper around DeepSORT, specialized for our detection format."""

    def __init__(self):
        self.tracker = DeepSort(
            max_age=config.MAX_AGE,
            n_init=config.N_INIT,
        )

    def update(self, detections, frame):
        """
        detections: list of [x1, y1, x2, y2, confidence]  (from detector.py)
        frame: the current BGR frame (DeepSORT needs this to compute the
               appearance embedding crop for each detection)

        Returns a list of confirmed tracks, each as a dict:
            {"track_id": int, "bbox": (x1, y1, x2, y2)}
        """

        # deep-sort-realtime expects detections in the format:
        #   ([left, top, width, height], confidence, class_name)
        # This is DIFFERENT from YOLO's (x1, y1, x2, y2) corner format, so we
        # explicitly convert here. This conversion step is exactly the kind
        # of "glue code" an interviewer may ask you to walk through.
        formatted_detections = []
        for x1, y1, x2, y2, confidence in detections:
            width = x2 - x1
            height = y2 - y1
            formatted_detections.append(([x1, y1, width, height], confidence, "person"))

        # update_tracks() internally does: predict (Kalman) -> compute
        # appearance embeddings -> associate (Hungarian matching) -> update.
        tracks = self.tracker.update_tracks(formatted_detections, frame=frame)

        confirmed_tracks = []
        for track in tracks:
            # Skip tracks that are not confirmed yet (see N_INIT explanation
            # above) or that were not updated this frame (recently lost).
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            # to_ltrb() returns (left, top, right, bottom) = (x1, y1, x2, y2),
            # matching the same corner format we used for YOLO boxes.
            x1, y1, x2, y2 = track.to_ltrb()

            confirmed_tracks.append({
                "track_id": int(track_id),
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
            })

        return confirmed_tracks
