"""
motion_tracker.py

Detects a moving ping-pong ball from the computer's webcam, draws a coloured
bounding box around it, and renders fading trajectory lines that persist for
approximately 3 seconds.

The detector applies three filters to reduce false positives:
  • Size  – contour area must fall within the range expected for a ping-pong
             ball at typical playing distances (MIN_CONTOUR_AREA..MAX_CONTOUR_AREA).
  • Shape – bounding-box aspect ratio must be roughly square (0.5 – 2.0).
  • Color – at least WHITE_PIXEL_RATIO of the bounding-box pixels must be
             near-white (low HSV saturation, high HSV brightness).

Requirements:
    pip install opencv-python

Usage:
    python motion_tracker.py

Controls:
    q  – quit
    r  – reset background model and clear all trajectories
"""

import collections
import time

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
TRAJECTORY_DURATION = 3.0          # seconds a trail point stays visible

# ---- Size filter (ping-pong ball occupies roughly 150–2500 px² on screen) ----
MIN_CONTOUR_AREA = 150             # px² – ignore specks smaller than the ball
MAX_CONTOUR_AREA = 2500            # px² – ignore objects much larger than the ball

BOX_COLOR = (0, 255, 0)            # BGR green for bounding boxes
BOX_THICKNESS = 2
TRAIL_MAX_WIDTH = 4                # maximum line width for the freshest trail
CAMERA_INDEX = 0                   # change to 1, 2 … for other cameras
BLUR_KERNEL = (11, 11)             # Gaussian blur kernel for background sub
MATCH_DISTANCE = 80                # px – max centroid shift to consider same object

# ---- White-color filter (ping-pong balls are white) --------------------------
# HSV thresholds: low saturation + high brightness = white / near-white
WHITE_MIN_VALUE = 180              # HSV V channel minimum (0–255)
WHITE_MAX_SATURATION = 60          # HSV S channel maximum (0–255)
WHITE_PIXEL_RATIO = 0.35           # fraction of bounding-box pixels that must be white


# ---------------------------------------------------------------------------
# Trajectory store
# ---------------------------------------------------------------------------
# Each entry: (timestamp, cx, cy)
TrailPoint = collections.namedtuple("TrailPoint", ["t", "cx", "cy"])


def draw_fading_trails(frame: np.ndarray,
                       trail: list[TrailPoint],
                       now: float) -> None:
    """Draw the trajectory stored in *trail* onto *frame*.

    Points older than TRAJECTORY_DURATION seconds are automatically pruned.
    Newer segments are drawn brighter / thicker to create a fading effect.
    """
    # Prune expired points in-place
    cutoff = now - TRAJECTORY_DURATION
    while trail and trail[0].t < cutoff:
        trail.pop(0)

    if len(trail) < 2:
        return

    for i in range(1, len(trail)):
        p0, p1 = trail[i - 1], trail[i]
        # age of the *newer* end of the segment (0 = just created, 1 = about
        # to expire)
        age_ratio = (now - p1.t) / TRAJECTORY_DURATION
        # alpha goes from 255 (new) → 0 (old)
        alpha = max(0, int(255 * (1.0 - age_ratio)))
        thickness = max(1, int(TRAIL_MAX_WIDTH * (1.0 - age_ratio)))

        # Draw onto an overlay and blend so we get transparency
        overlay = frame.copy()
        cv2.line(overlay,
                 (p0.cx, p0.cy),
                 (p1.cx, p1.cy),
                 (0, 165, 255),   # BGR orange trail
                 thickness)
        cv2.addWeighted(overlay, alpha / 255.0,
                        frame, 1.0 - alpha / 255.0,
                        0, frame)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"Error: cannot open camera {CAMERA_INDEX}")
        return

    # Background subtractor (MOG2 is robust to gradual illumination changes)
    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=500,
        varThreshold=50,
        detectShadows=False,
    )

    # One trail list per detected object (keyed by a simple integer ID that
    # persists as long as there is a near-by detection in consecutive frames).
    # Using a list of (trail_list, last_seen_time, last_centroid).
    tracked_objects: list[dict] = []
    next_id = 0

    print("Motion Tracker started. Press 'q' to quit, 'r' to reset.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Warning: empty frame received – retrying…")
            time.sleep(0.05)
            continue

        now = time.monotonic()

        # ---- Motion detection ------------------------------------------------
        blurred = cv2.GaussianBlur(frame, BLUR_KERNEL, 0)
        fg_mask = bg_subtractor.apply(blurred)

        # Morphological clean-up to reduce noise
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel, iterations=2)
        fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

        contours, _ = cv2.findContours(fg_mask,
                                       cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        # Collect centroids from significant contours
        detections: list[tuple[int, int, int, int, int, int]] = []  # x,y,w,h,cx,cy
        for cnt in contours:
            area = cv2.contourArea(cnt)
            # Size filter: must be within the expected area range for a ping-pong ball
            if not (MIN_CONTOUR_AREA <= area <= MAX_CONTOUR_AREA):
                continue

            x, y, w, h = cv2.boundingRect(cnt)

            # Shape filter: bounding box should be roughly square (ball is circular)
            aspect = w / h
            if not (0.5 <= aspect <= 2.0):
                continue

            # Color filter: most pixels in the region must be near-white
            roi = frame[y:y + h, x:x + w]
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            white_mask = cv2.inRange(
                hsv_roi,
                (0, 0, WHITE_MIN_VALUE),
                (180, WHITE_MAX_SATURATION, 255),
            )
            white_ratio = np.count_nonzero(white_mask) / (w * h)
            if white_ratio < WHITE_PIXEL_RATIO:
                continue

            cx, cy = x + w // 2, y + h // 2
            detections.append((x, y, w, h, cx, cy))

        # ---- Simple nearest-neighbour tracking -------------------------------
        matched_ids: set[int] = set()

        for x, y, w, h, cx, cy in detections:
            best_obj = None
            best_dist = MATCH_DISTANCE

            for obj in tracked_objects:
                if obj["id"] in matched_ids:
                    continue
                lx, ly = obj["last_centroid"]
                dist = ((cx - lx) ** 2 + (cy - ly) ** 2) ** 0.5
                if dist < best_dist:
                    best_dist = dist
                    best_obj = obj

            if best_obj is None:
                # New object
                new_id = next_id
                next_id += 1
                obj = {
                    "id": new_id,
                    "trail": [],
                    "last_centroid": (cx, cy),
                    "last_seen": now,
                }
                tracked_objects.append(obj)
                best_obj = obj

            best_obj["trail"].append(TrailPoint(now, cx, cy))
            best_obj["last_centroid"] = (cx, cy)
            best_obj["last_seen"] = now
            matched_ids.add(best_obj["id"])

            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h),
                          BOX_COLOR, BOX_THICKNESS)
            # Label
            cv2.putText(frame, f"ID {best_obj['id']}",
                        (x, y - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        BOX_COLOR, 1, cv2.LINE_AA)

        # Remove stale tracks (not seen for > TRAJECTORY_DURATION seconds)
        tracked_objects = [
            o for o in tracked_objects
            if now - o["last_seen"] < TRAJECTORY_DURATION
        ]

        # ---- Draw fading trails ----------------------------------------------
        for obj in tracked_objects:
            draw_fading_trails(frame, obj["trail"], now)

        # ---- HUD -------------------------------------------------------------
        cv2.putText(frame, "Motion Tracker  |  q=quit  r=reset",
                    (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("Motion Tracker", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            bg_subtractor = cv2.createBackgroundSubtractorMOG2(
                history=500,
                varThreshold=50,
                detectShadows=False,
            )
            tracked_objects.clear()
            print("Reset: background model and trajectories cleared.")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
