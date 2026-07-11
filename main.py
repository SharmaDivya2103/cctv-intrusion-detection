"""
main.py
-------
The entry point. This is the ONLY file that knows the ORDER of operations:

    read frame -> detect people -> track people -> check intrusion
    -> draw annotations -> write to output video -> show on screen -> repeat

Every other file (detector.py, tracker.py, intrusion.py) is a self-contained
building block that main.py calls in sequence. If asked to "explain the
whole pipeline" in an interview, this file is the one to walk through.
"""

import os

import cv2

import config
from detector import PersonDetector
from tracker import PersonTracker
from intrusion import IntrusionManager


def draw_zone(frame):
    """Draw the restricted-zone polygon outline on the frame."""
    points = config.RESTRICTED_ZONE
    for i in range(len(points)):
        start_point = points[i]
        end_point = points[(i + 1) % len(points)]  # wrap around to close the polygon
        cv2.line(frame, start_point, end_point, config.COLOR_ZONE, 2)


def draw_track(frame, track_result):
    """Draw one person's bounding box, ID, and intrusion status."""
    x1, y1, x2, y2 = track_result["bbox"]
    track_id = track_result["track_id"]
    is_inside = track_result["is_inside"]

    color = config.COLOR_INTRUSION_BOX if is_inside else config.COLOR_NORMAL_BOX

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    label = f"ID {track_id}"
    if is_inside:
        label += " - INTRUSION ALERT"

    cv2.putText(
        frame, label, (x1, max(0, y1 - 10)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2
    )


def draw_hud(frame, total_tracked, total_inside):
    """Draw the small heads-up-display text in the corner of the frame."""
    cv2.putText(
        frame, f"People tracked: {total_tracked}", (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, config.COLOR_TEXT, 2
    )
    cv2.putText(
        frame, f"People in restricted zone: {total_inside}", (20, 60),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, config.COLOR_TEXT, 2
    )
    if total_inside > 0:
        cv2.putText(
            frame, "INTRUSION ALERT", (20, 95),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, config.COLOR_INTRUSION_BOX, 2
        )


def main():
    # ---- Setup: open input video, prepare output directory/writer ----
    if not os.path.exists(config.INPUT_VIDEO_PATH):
        print(f"ERROR: Input video not found at {config.INPUT_VIDEO_PATH}")
        print("Place your video at input/input_video.mp4 and try again.")
        return

    cap = cv2.VideoCapture(config.INPUT_VIDEO_PATH)
    if not cap.isOpened():
        print(f"ERROR: Could not open video file {config.INPUT_VIDEO_PATH}")
        print("The file may be corrupted or in an unsupported format.")
        return

    # Use the INPUT video's actual width, height, and FPS for the writer,
    # so the output video plays back correctly at the right speed/size.
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0  # sensible fallback if the video metadata doesn't report FPS

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        config.OUTPUT_VIDEO_PATH, fourcc, fps, (frame_width, frame_height)
    )

    # ---- Initialize the three pipeline stages ----
    detector = PersonDetector()
    tracker = PersonTracker()
    intrusion_manager = IntrusionManager()

    print("Starting CCTV Intrusion Detection. Press 'Q' in the video window to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                # End of video, or a read failure -- either way, stop cleanly.
                break

            # 1. DETECTION: get all person boxes in this frame.
            detections = detector.detect_people(frame)

            # 2. TRACKING: assign/maintain persistent IDs across frames.
            tracks = tracker.update(detections, frame)

            # 3. INTRUSION CHECK: for each tracked person, is/was/just-became
            #    inside the restricted zone, with ENTER/EXIT events logged
            #    internally by IntrusionManager.
            track_results = intrusion_manager.update(tracks)

            # 4. DRAW annotations for this frame.
            draw_zone(frame)
            total_inside = 0
            for track_result in track_results:
                draw_track(frame, track_result)
                if track_result["is_inside"]:
                    total_inside += 1

            draw_hud(frame, total_tracked=len(track_results), total_inside=total_inside)

            # 5. OUTPUT: write annotated frame to video file, show on screen.
            writer.write(frame)
            cv2.imshow(config.WINDOW_NAME, frame)

            if cv2.waitKey(1) & 0xFF == ord(config.QUIT_KEY):
                print("Quit key pressed. Stopping...")
                break

    finally:
        # This block runs whether we exit normally, via 'q', or via an
        # exception -- guaranteeing resources are always released properly.
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
        print(f"Annotated video saved to: {config.OUTPUT_VIDEO_PATH}")
        print(f"Intrusion log saved to: {config.OUTPUT_CSV_PATH}")


if __name__ == "__main__":
    main()
