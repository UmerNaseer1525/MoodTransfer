# Spatially Varying Mood Transfer

Course project for *Digital Image Processing*. A content photograph keeps its edges and objects, and takes on the color and lighting of a reference photograph. A strength slider controls how far the mood is applied.

The transfer matches shadow colors and highlight colors separately in CIE Lab, using the content photo's own lightness to blend them. That is the spatial version of a single global Reinhard match. A small residual network can sit on top of that match. It starts at zero. On the 28 training photos it did not learn a correction that beat the match, so the submitted weights leave it at zero and the match does the transfer. A two-band split copies the content photo's fine lightness back onto the result, so the output stays a photograph. Reinhard color transfer and a short Gatys style optimization are the baselines.

VGG-19 and the global Lab statistic match are reused and cited. The shadow/highlight split, the residual head, the lightness detail lock, the strength control, and the synthetic-mood training are the project.

## Storage

Python packages, temporary pip files, and the VGG-19 file stay inside this folder on D:, not in the system Python on C:.

| What | Where |
|---|---|
| Virtual environment | `MoodTransfer\.venv` |
| VGG-19 weights (downloaded on first train or demo) | `MoodTransfer\.torch` |
| Trained mood head | `MoodTransfer\weights\svm_t.pt` |
| Training photos | `MoodTransfer\data\images` |

## Run the demo

Double-click `run_demo.bat`, or from this folder:

```bat
.venv\Scripts\python.exe demo.py
```

The demo is its own window: a content photo, a reference, a strength slider, and the result. Example pairs are Sunset, Shade, Vivid, Fog, and Same photo. Move the slider to change the strength. **Save image** writes the result.

The Reinhard comparison is a separate window, `run_compare.bat`. It is not inside the demo.

The first launch reads VGG-19 from `.torch`. If that folder is empty, the weights download into it (about 550 MB).

## Retrain

```bat
.venv\Scripts\python.exe train.py --steps 250
.venv\Scripts\python.exe evaluate.py
.venv\Scripts\python.exe make_report.py
```

`setup_d_drive.bat` recreates the virtual environment on D: if it is missing.

## Layout

| File | Role |
|---|---|
| `frontend/index.html` | Semantic application layout |
| `frontend/styles.css` | Shared responsive visual design system |
| `frontend/app.js` | Browser interactions and backend communication |
| `web_app.py` | Dependency-free local HTTP bridge to the Python model |
| `moodtransfer/model.py` | Mood head, strength, detail lock |
| `moodtransfer/encoder.py` | Frozen VGG-19, stopped at relu4_1 |
| `moodtransfer/lab.py` | sRGB to CIE Lab |
| `moodtransfer/ops.py` | Synthetic mood operators and the four presets |
| `moodtransfer/reinhard.py` | Global color baseline |
| `moodtransfer/gatys.py` | Short neural-style baseline for the report |
| `demo.py` | Demo window: content, reference, strength, result |
| `compare.py` | Separate comparison with Reinhard |
| `train.py` | Trains only the mood head |
| `evaluate.py` | Held-out scores and contact sheets |
| `make_report.py` | PDF report from those scores |

## Interface

The application uses an HTML/CSS/JavaScript frontend served locally by Python. Python
owns model loading and image processing; the frontend owns all presentation and
interaction. The existing `run_demo.bat` and `run_compare.bat` launch workflows are
unchanged and open the appropriate browser view.

The interface uses a warm Claude-inspired palette and a JetBrains UI text stack
(`JetBrains Sans`, `JetBrains Mono`, then system fallbacks).

## What the training uses

The training photographs are the OpenCV sample set shipped in `data/images` (28 photos). A public random-photo host timed out on this machine, so that set is what training and the held-out split use. Each photo is recolored with a random mood: white balance, contrast, saturation, a shadow/highlight split, and a vignette. The same operator is applied to a second photograph, which becomes the reference. The network never sees the operator, only the two images. The demo presets are not the training targets of those content photos.

Do not put `.venv`, `.torch`, `.tmp`, or `.pip-cache` in a submission archive. The trained weights are `weights/svm_t.pt`.
