# SmartGuard AI 2.0

Fire and smoke detection and monitoring from video files, CCTV streams and webcams.

> Experimental supplementary warning system. It does not replace certified fire
> alarms, smoke detectors or established safety procedures.

The trained YOLOv8s fire and smoke model is included at `models/best.pt`. Follow
[the trained-model setup](#5-run-with-your-trained-model) to use it. When no
weights are configured, the app starts in demo mode with a colour and motion
heuristic.

## Contents

1. Run the app (demo mode)
2. Get the data (automatic, indoor)
3. Train
4. Evaluate
5. Run with your trained model
6. Common problems
7. Project structure, settings and limitations

## 1. Run the app (demo mode)

Install Python 3.10 or newer (on Windows, tick **Add Python to PATH**). Unzip
`SmartGuard-AI-2.0.zip` and open a terminal in the folder that contains `requirements.txt`.

Windows (Command Prompt):

```bat
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
python research\make_demo_video.py demo_fire.mp4
python -m smartguard
```

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python research/make_demo_video.py demo_fire.mp4
python -m smartguard
```

1. Copy the `admin` password printed on the first run.
2. Open http://127.0.0.1:8000 and sign in.
3. Add a camera, choose **Video file**, select `demo_fire.mp4`, click **Add and start**.
4. An alert appears shortly after the cartoon flame does.

Forgot the password: `python -m smartguard passwd admin`

Stop the app with `Ctrl+C`. Demo mode is not a real fire detector.


## 2. Get the data (automatic, indoor)

This repository also includes the original Home-fire archives and the prepared
splits used for the bundled model. To restore these files after cloning, run
`git lfs pull`, then extract `datasets/homefire-prepared.zip` into `datasets/`.
This creates `datasets/prepared/data.yaml` for training and
`datasets/prepared/data_homefire_test.yaml` for held-out evaluation. The original
archives are under `datasets/_downloads/`. See
[dataset attribution](datasets/ATTRIBUTION.md) and the
[original Home-fire repository](https://github.com/PengBo0/Home-fire-dataset).

You do not download anything by hand. One command downloads indoor fire and smoke
images, checks their labels, removes near-duplicate images and splits them for
training:

```bash
pip install -r requirements-ml.txt
python research/get_data.py
```

It needs an internet connection and about 2 GB of disk space. Downloads are cached
in `datasets/_downloads`, so a second run does not download again.

| Source | Content | Licence | Status |
|---|---|---|---|
| [Home-fire dataset](https://github.com/PengBo0/Home-fire-dataset) (train + val) | 5,200 indoor home-fire images from surveillance-style video, YOLO labels; about 2,400 remain after duplicate removal | CC BY-NC 4.0, non-commercial | Tested: downloaded and prepared correctly. Class 0 = fire, 1 = smoke (checked on box crops) |
| Home-fire test split | 1,300 images, about 760 after duplicate removal; **held out** from training, use it for your headline results | CC BY-NC 4.0, non-commercial | Same as above |
| [Indoor Fire Smoke (Zenodo)](https://zenodo.org/records/15826133) | 5,000 images from homes, offices and buildings | CC BY 4.0 | Optional and **not tested**: see below |

What the command does: downloads, checks file integrity where a checksum is known,
unpacks only images and labels, converts the labels, maps them to fire = 0 and
smoke = 1, removes near-duplicates (frames from the same video are very similar),
and writes `datasets/prepared`. It also writes `datasets/ATTRIBUTION.md` with the
licences and citations you must keep with any model trained on this data.

### The Zenodo source

Its page does not say which class number means fire or smoke, and I could not
download it to check. If its archive contains a class-name file, it is mapped
automatically. Otherwise the command skips it and prints what to do:

```bash
python research/get_data.py --preview indoor_zenodo
```

This writes crop sheets such as `datasets/_preview/indoor_zenodo_class_0.jpg`. Open
them, see whether each class shows fire or smoke, then add a line such as
`map: {0: fire, 1: smoke}` to that source in `research/datasets.yaml` and run
`python research/get_data.py --force`.

### Options

| Command | Effect |
|---|---|
| `python research/get_data.py --force` | Delete and rebuild `datasets/prepared` |
| `python research/get_data.py --commercial-only` | Leave out non-commercial sources (then only Zenodo remains, once its map is set) |
| `python research/get_data.py --only homefire homefire_test` | Use only the named sources |

### What this data is, and is not

- **Indoor, mostly.** Home-fire is home fire footage, but some of its smoke
  images show outdoor scenes. It is not strictly indoor.
- **Not Pakistani, and no steam or dust.** It supports "trained on indoor fire
  data", not "tested in Pakistani environments", and it gives no honest measure of
  steam or dust false alarms. For that you need a few permitted videos from a real
  site: record normal scenes and run `research/evaluate_video.py` with each video
  labelled `safe` (see `research/videos.example.csv`). **Never light a fire to
  collect data.**
- **Fewer images than the download size.** More than half of the Home-fire images are near-copies (frames from the same video), so about 2,400 training and 760 test images remain. That is a small training set: expect modest accuracy, and use a pretrained model such as `yolov8s.pt` rather than training from scratch.
- **Frames from the same videos.** The test images come from the same pool of
  roughly 400 videos as the training images. Near-duplicates are removed, but the
  test score may still be higher than on a camera the model has never seen.
  Report it that way.
- **Non-commercial.** Models trained on Home-fire must not be sold. Check each
  licence before any commercial use, and note that Ultralytics YOLO is AGPL-3.0.

To use your own labelled data as well, copy `research/sources.example.yaml` to
`research/sources.yaml`, edit it and run `python research/prepare_dataset.py
research/sources.yaml` (class ids in YOLO format, `0 = fire`, `1 = smoke`).

## 3. Train (needs a GPU)

One command downloads, prepares and trains:

```bash
python research/run_all.py --name indoor
```

Or in two steps: `python research/get_data.py`, then

```bash
python research/train.py --data datasets/prepared/data.yaml --model yolov8s.pt --name indoor
```

On Google Colab: choose **Runtime > Change runtime type > GPU**, upload the project
zip to Google Drive, then run in a notebook:

```python
from google.colab import drive
drive.mount('/content/drive')
!unzip -q /content/drive/MyDrive/SmartGuard-AI-2.0.zip -d /content/SmartGuard
%cd /content/SmartGuard
!pip install -q -r requirements-ml.txt
!python research/run_all.py --name indoor
```

Colab deletes its files when the session ends. Copy
`runs/smartguard/indoor/weights/best.pt` to Drive as soon as training finishes.

For the model comparison, repeat with `--model yolov8n.pt --name light` and
`--model research/yolov8-mobilenetv3.yaml --name mobilenet` (with `train.py`, or
with `run_all.py --force`).

## 4. Evaluate

Test on the held-out Home-fire test split:

```bash
python research/evaluate.py --weights runs/smartguard/indoor/weights/best.pt --data datasets/prepared/data_homefire_test.yaml --dataset homefire-test --negatives datasets/prepared/negatives/holdout_homefire_test
```

(The `negatives` folder holds the few test images with no fire or smoke.) Results
appear on the System page of the dashboard.

To compare per-frame alerts with temporal verification and calibration on
labelled videos:

```bash
python research/evaluate_video.py research/videos.csv --weights runs/smartguard/indoor/weights/best.pt
```

Choose thresholds on validation data before testing, report detection delay and
missed fires alongside false alarms, and never report demo-mode numbers.

## 5. Run with your trained model

Install `requirements-ml.txt` in your virtual environment and use the included
`models/best.pt`. To use your own trained weights, set `SMARTGUARD_WEIGHTS` to
their path. Keep [dataset attribution](models/ATTRIBUTION.md) with the supplied
checkpoint. The [held-out evaluation](research/results/indoor__homefire-test.json)
is also available on the System page.

```bash
python -m pip install -r requirements-ml.txt
```

| Terminal | Commands |
|---|---|
| Windows Command Prompt | `set SMARTGUARD_WEIGHTS=models\best.pt` then `python -m smartguard` |
| Windows PowerShell | `$env:SMARTGUARD_WEIGHTS="models\best.pt"` then `python -m smartguard` |
| Linux or macOS | `SMARTGUARD_WEIGHTS=models/best.pt python -m smartguard` |

The yellow demo-mode banner disappears when the real model is loaded.

## 6. Common problems

| Problem | Fix |
|---|---|
| `No module named smartguard` | Run commands from the folder containing `requirements.txt` |
| `No module named cv2` or `fastapi` | Activate `.venv`, then reinstall requirements |
| Forgot password | `python -m smartguard passwd admin` |
| Port already in use | `python -m smartguard --port 8001` |
| `class id ... is not in the map` | Fix `map:` in `sources.yaml` |
| `image folder not found` | Paths are relative to the `research` folder |
| Out of GPU memory | Add `--batch 8` to the training command |
| `could not download ...` | Check your internet connection and run the command again; finished downloads are kept. If the host is blocked on your network, download the file in a browser and put it in `datasets/_downloads/<source>/` named `0_` plus its file name (for example `0_train.zip`; the second archive of a source uses `1_`) |
| `does not match its expected checksum` | The file on the host may have changed. Open the link in a browser and check it |
| `... has no known meaning` or a source is skipped | Run `python research/get_data.py --preview <source>`, then set `map:` in `research/datasets.yaml` |
| `already exists. Add --force` | Run `python research/get_data.py --force` to rebuild |

## 7. Project structure, settings and limitations

### Four modules

| Module | Folder | What it does | Suggested owner |
|---|---|---|---|
| 1. AI detection engine | `smartguard/detection` | YOLO and demo detectors, K-of-M temporal verification, per-camera adaptation | Member 2 |
| 2. Video and camera integration | `smartguard/video` | File, RTSP/HTTP and webcam input, frame sampling, reconnect, annotated frames | Member 3 |
| 3. Backend, alerts, database | `smartguard/backend` | FastAPI, sign-in, SQLite events, snapshots, review, CSV report, status | Member 3 |
| 4. Dashboard | `frontend` | React: monitor, alerts, image analysis, history, system | Member 4 |
| Research | `research` | Dataset preparation, training, evaluation | Members 1 and 2 |

Data flow:

```
camera -> sampler -> detector -> adaptive filter -> temporal verifier -> alert + snapshot -> database -> dashboard
```

Interfaces between modules (agree on these before changing them):

- Detector: `new_session().detect(frame, conf) -> list[Detection]`, boxes normalised to 0..1.
- Video to backend: callbacks `on_event(camera, event, snapshot, video_time)` and `on_calibrated(camera_id, regions)`.
- Backend to dashboard: JSON under `/api` (interactive list at `/docs`).

### Settings (environment variables, prefix `SMARTGUARD_`)

| Name | Default | Meaning |
|---|---|---|
| `WEIGHTS` | empty (demo) | Model file |
| `DEVICE` | auto | `cpu`, `0`, ... |
| `PROCESS_FPS` | 5 | Frames analysed per second per camera |
| `WINDOW`, `MIN_HITS` | 10, 6 | Alert when seen in 6 of the last 10 analysed frames |
| `COOLDOWN_S` | 30 | Minimum gap between alerts of one category per camera |
| `DATA_DIR` | `./data` | Database, uploads, snapshots |
| `ADMIN_PASSWORD` | random | First-run password |
| `MAX_UPLOAD_MB` | 300 | Upload limit |
| `SECURE_COOKIE` | 0 | Set 1 when served over HTTPS |

### Development

```bash
pip install -r requirements-dev.txt && python -m pytest
cd frontend && npm ci && npm run dev      # proxies /api to port 8000
npm run build                             # rebuild what the server serves
```

### Known limitations

- Alerts appear on the dashboard only (optional browser sound). SMS, e-mail or siren
  output can be added through `AlertService.listeners`.
- The dashboard shows refreshed frames (about 2.5 per second), not smooth video.
- Every user has full access; there are no roles.
- Up to 8 cameras run at once, sharing one model. Real capacity depends on hardware.
- A new alert is not raised for a hazard that stays continuously visible after its
  first alert, so alerts must be reviewed.
- Restarting a video file camera replays it and records its events again.
- Live RTSP cameras and webcams have not been tested against real hardware.
- Credentials in stream URLs are hidden in the dashboard but stored unencrypted in the database.
- The server listens on this computer only. Before using `--host 0.0.0.0`, put it
  behind HTTPS.
- Only load model files you trust: `.pt` files can execute code.

### Data and licences

- `datasets/ATTRIBUTION.md` lists the licence and citation of every dataset used.
  Keep it with your trained model and cite the papers.
- Get written permission for any local footage, and blur or restrict footage
  showing identifiable people.
- Ultralytics YOLO is AGPL-3.0 (commercial licences are sold separately).
