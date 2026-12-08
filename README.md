# OCR_VIZAG_SP

## Hand gesture recognition

`hand_gesture.py` reads a webcam feed, tracks up to two hands with
[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker),
and labels each hand with the gesture it is making.

### Requirements

- Python 3.10+
- A webcam

```
pip install mediapipe opencv-python
```

The hand landmark model (`hand_landmarker.task`, about 7 MB) downloads next to
the script on the first run.

### Usage

```
python hand_gesture.py                     # default webcam, up to 2 hands
python hand_gesture.py --camera 1 --hands 1
```

| Option     | Default | Description              |
|------------|---------|--------------------------|
| `--camera` | `0`     | Camera index to open     |
| `--hands`  | `2`     | Maximum hands to track   |

Press `q` or `Esc` in the video window to quit.

### Recognized gestures

| Gesture      | Fingers raised                         |
|--------------|----------------------------------------|
| Fist         | none                                   |
| Open Palm    | all five                               |
| Pointing     | index                                  |
| Peace        | index, middle                          |
| Three        | index, middle, ring                    |
| Four         | all except thumb                       |
| Thumbs Up    | thumb, pointing up                     |
| Thumbs Down  | thumb, pointing down                   |
| OK           | thumb and index tips touching, others up |
| L            | thumb, index                           |
| Rock         | index, pinky                           |
| Call Me      | thumb, pinky                           |
| I Love You   | thumb, index, pinky                    |

Any other combination is shown as a count, such as `2 finger(s)`.

### How it works

1. Each frame is mirrored and passed to MediaPipe's HandLandmarker, which
   returns 21 landmarks per hand.
2. `fingers_up()` decides which fingers are extended. A finger counts as
   extended when its tip is farther from the wrist than its middle joint, so
   this works at any hand angle.
3. `classify()` maps that pattern of raised fingers to a gesture name.

### Tuning

If gestures are misread, adjust the `1.1` extension threshold in
`fingers_up()` or the `0.35` touch distance for OK in `classify()`. To add a
gesture, add its finger pattern to the `gestures` dictionary in `classify()`.

## Chalk marking reader

`chalk_ocr.py` reads numbers handwritten in chalk (for example heat numbers on
steel billets) from camera frames or photos and prints them as text. It also
shows the photo next to a list of what it read. Recognition is done by Claude's
vision model (`claude-opus-5-5`).

### Setup

```
pip install -r requirements.txt
set ANTHROPIC_API_KEY=sk-ant-...        # PowerShell: $env:ANTHROPIC_API_KEY="sk-ant-..."
```

### App window

```
python chalk_app.py              # or: python chalk_ocr.py
```

Click **Upload Image** and choose a photo; it is read as soon as it loads and
the result appears next to it. **Camera** shows the live camera; press
**Capture** to read the current picture. If no API key is set, the window asks
for one at startup (or later via **API Key**) and saves it in
`~/.chalk_ocr_key`; cancel to use the offline reader (shown at the top right).

Results are listed row by row (number, tally marks such as `I`/`II`/`III`, and
notes such as "slanted, faded" or "cut off"), followed by a summary of how many
pieces carry each number. Numbers that are not fully clear are listed under
"Not sure" rather than counted.

### Command line

```
python chalk_ocr.py photo.jpg [more.jpg ...]   # read image files
python chalk_ocr.py --camera                   # live camera: SPACE reads, q quits
python chalk_ocr.py --camera 1                 # use a different camera
python chalk_ocr.py --no-window photo.jpg      # text output only
```

### Offline mode

`--offline` uses [EasyOCR](https://github.com/JaidedAI/EasyOCR) on this
machine instead of Claude: no API key or network needed (the model downloads
once on first use). Each photo is read in six image variants and the results
are voted digit by digit, which takes 1-2 minutes per photo on a CPU. Digits
the variants disagree on show as `?`, and a number one digit away from another
clearly read number is noted as "may be ...". Accuracy on chalk is still much
lower than the Claude reader, so expect misread and missed numbers.

```
pip install easyocr
pip uninstall -y opencv-python-headless   # EasyOCR pulls this in; it breaks the image windows
pip install --force-reinstall --no-deps opencv-python
python chalk_ocr.py --offline photo.jpg
```

Each marking is listed with its row (counted from the top of the stack) and
column (counted from the left). Unreadable characters show as `?`, and any
marking that is not fully clear is flagged `medium` or `low` confidence.
