# CameraRecognition

A Python program that uses your computer's webcam to detect a moving
**ping-pong ball** in real time, draw a coloured bounding box around it, and
render a fading motion trail that persists for approximately 3 seconds.

## Features

- **Ping-pong ball detection** via OpenCV's MOG2 background subtractor,
  filtered by object size, shape (aspect ratio), and near-white colour
- **Bounding boxes** – the detected ball is highlighted with a green rectangle
  and a short numeric ID
- **Fading trajectory lines** – the ball's centroid leaves an orange trail that
  fades over ~3 seconds so the display always shows the most recent flight path

## Requirements

- Python 3.10+
- [OpenCV](https://pypi.org/project/opencv-python/)

```bash
pip install opencv-python
```

## Usage

```bash
python motion_tracker.py
```

| Key | Action |
|-----|--------|
| `q` | Quit the program |
| `r` | Reset the background model and clear all trajectory trails |

## Configuration

The following constants at the top of `motion_tracker.py` can be tuned:

| Constant | Default | Description |
|----------|---------|-------------|
| `TRAJECTORY_DURATION` | `3.0` | Seconds a trail point stays visible |
| `MIN_CONTOUR_AREA` | `150` | Minimum blob area in px² – smallest expected ball size |
| `MAX_CONTOUR_AREA` | `2500` | Maximum blob area in px² – largest expected ball size |
| `BOX_COLOR` | `(0, 255, 0)` | BGR colour of the bounding boxes |
| `CAMERA_INDEX` | `0` | Camera device index (change for non-default cameras) |
| `MATCH_DISTANCE` | `80` | Max centroid shift in px to treat as the same object |
| `WHITE_MIN_VALUE` | `180` | HSV brightness minimum for the white-colour filter (0–255) |
| `WHITE_MAX_SATURATION` | `60` | HSV saturation maximum for the white-colour filter (0–255) |
| `WHITE_PIXEL_RATIO` | `0.35` | Fraction of bounding-box pixels that must pass the white filter |
