# CameraRecognition

A Python program that uses your computer's webcam to detect moving objects in
real time, draw coloured bounding boxes around them, and render fading motion
trails that persist for approximately 3 seconds.

## Features

- **Motion detection** via OpenCV's MOG2 background subtractor
- **Bounding boxes** – each detected moving object is highlighted with a green
  rectangle and a short numeric ID
- **Fading trajectory lines** – the centroid of every tracked object leaves an
  orange trail that fades over ~3 seconds so the display always shows the most
  recent movement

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
| `MIN_CONTOUR_AREA` | `500` | Minimum blob area in px² (filters noise) |
| `BOX_COLOR` | `(0, 255, 0)` | BGR colour of the bounding boxes |
| `CAMERA_INDEX` | `0` | Camera device index (change for non-default cameras) |
| `MATCH_DISTANCE` | `80` | Max centroid shift in px to treat as the same object |
