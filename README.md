# Computer Vision Detection

Learning computer vision with OpenCV and MediaPipe, from classic
rule-based detection to deep-learning-based landmark tracking.
Part of my path toward robotics and embodied AI.

## What's inside

### Classic detection (OpenCV)
- **Contour detection** — `findContours`, area filtering. Detection
  is only as good as the binary input ("garbage in, garbage out").
- **Bounding boxes** — `boundingRect`, the universal `(x, y, w, h)`
  format shared across face, contour, and person detection.
- **Threshold & blur** — Gaussian blur, Otsu thresholding, and why
  background-dependent rules break down in the real world.
- **Person detection (HOG)** — `HOGDescriptor`, and its failure modes
  (false positives and false negatives).

### Deep learning (MediaPipe)
- **Hand tracking** — 21 landmarks, robust to rotation and occlusion.
- **Pose estimation** — 33 body landmarks, a foundation for
  imitation learning in robotics.
- **HOG vs MediaPipe** — a head-to-head showing why learned models
  beat hand-tuned rules on hard inputs (odd poses, low contrast).

### Reusable detector classes
Refactored detection scripts into `HandDetector` / `PoseDetector`
with a shared interface (`detect`, `draw`, `bounding_box`), so the
main loop stays the same when swapping detectors.

### Gesture-controlled filters (experiment)
A small interactive project: hands define a region, raised fingers
select real-time filters (pixelate, thermal, edge, cartoon),
composited with alpha blending. Explores the sense → decide → act loop.

## Setup

```bash
py -3.12 -m venv env
.\env\Scripts\Activate.ps1
pip install mediapipe==0.10.21 opencv-python numpy
```

Run any detector through the virtual environment:

```bash
python main.py
```

## Tech
Python 3.12 · OpenCV · MediaPipe · NumPy
