# MIT Facial Emotion Detection

This repository is an MIT capstone that looks at a small grayscale photo of a face and names the expression as **happy**, **sad**, **neutral**, or **surprise**. The photos are 48×48 pixels. A Jupyter notebook trains and compares seven networks, records the scores, and writes the graded report. A local web studio called **Aperture** then loads those saved networks and scores a camera frame, an uploaded picture, or a test crop.

The recorded run picked **Complex CNN**. On the numbers already stored in [`models/report.json`](models/report.json) and the executed notebook, that network reached **77.5%** validation accuracy on 4,977 images, **80.5%** test accuracy on 128 images, and **80.6%** macro F1. A close score is handed back to a person. The model is an expression estimate for a cropped face.

![Aperture Detect view](docs/screenshots/studio-detect.png)

The Detect screenshot was taken from this checkout. The committed report is present. The dataset and `.keras` weights are gitignored and absent, so the model menu and test thumbnails are empty until those files are restored. See [What this checkout is missing](#what-this-checkout-is-missing).

## Architecture

Two paths share one contract. Every saved network accepts raw pixels in the 0–255 range. The preprocessing that differs by architecture lives **inside** the saved Keras graph, in the `InputPrep` layer from [`fer_layers.py`](fer_layers.py). Training and Aperture therefore run the same step.

```
Facial_emotion_images.zip
        │  unpack
        ▼
data/Facial_emotion_images/{train,validation,test}/{happy,sad,neutral,surprise}
        │
        ▼
notebooks/Facial_Emotion_Detection_Solution.ipynb
  load 48×48 faces → train seven networks → evaluate on validation and test
        │
        ├── models/checkpoints/{key}.keras     saved graphs, InputPrep included
        ├── models/final_model.keras           copy of the selected network
        ├── models/report.json                 metrics, matrices, layers, narrative
        ├── models/class_names.json
        └── models/training_log.txt
                │
                ▼
notebooks/apply_insights.py  (uses notebooks/narrative.py)
  fills the insight cells and report["narrative"]
                │
                ▼
Facial_Emotion_Detection_Solution.html

app/  Aperture studio
  reads models/report.json
  imports fer_layers, then loads models/checkpoints/{key}.keras
  Haar face crop → 48×48 → network(training=False)
  static UI in app/static/
```

### Training path

The notebook unpacks the course zip when `data/Facial_emotion_images` is missing, explores the four classes, and trains seven networks under one protocol: Adam at 0.001, sparse categorical cross-entropy, balanced class weights, in-model augmentation, early stopping on validation accuracy, and a learning rate that drops when validation loss stalls.

| Key | Network | Input |
| --- | --- | --- |
| `base_cnn_gray` | Base CNN | 48×48×1 |
| `base_cnn_rgb` | Base CNN (RGB) | 48×48×3, gray channel repeated |
| `second_cnn` | Second CNN | 48×48×1 |
| `vgg16` | Frozen VGG16 plus a new head | 48×48×3 |
| `resnet50v2` | Frozen ResNet50 v2 plus a new head | 48×48×3 |
| `efficientnet_b0` | Frozen EfficientNetB0 plus a new head | 48×48×3 |
| `complex_cnn` | Complex CNN, five convolutional blocks | 48×48×1 |

Selection uses the highest validation accuracy. Networks within 1 percentage point are tied; a tie prefers a grayscale network trained on these faces, then fewer parameters. Test accuracy is reported and is not used to pick the winner.

`FER_SMOKE=1` shortens the run to one epoch. The committed report is a full run (`"smoke": false`).

### `InputPrep` in `fer_layers.py`

`InputPrep` is registered as `affect.InputPrep` so a saved `.keras` file can be loaded later. The `kind` chooses the transform:

- `rescale`: divide by 255, used by the networks trained from scratch
- `vgg`: convert RGB to BGR and subtract ImageNet channel means
- `torch`: scale to [-1, 1] for ResNet50 v2
- `efficientnet`: cast to float only, because EfficientNet already rescales internally

Augmentation layers sit in front of `InputPrep` and switch off at inference (`training=False`). Aperture imports [`fer_layers.py`](fer_layers.py) before `keras.models.load_model` so the custom layer deserializes.

### Saved checkpoints

A graded notebook run writes one checkpoint per network under `models/checkpoints/`, plus `models/final_model.keras` for the selected file. Aperture scores with `models/checkpoints/{key}.keras`. It reads class names and metrics from `models/report.json`. Those weight files are gitignored.

### Aperture studio

[`app/main.py`](app/main.py) is a FastAPI server. The UI in [`app/static/`](app/static/) has eight views: Detect, Dataset, Models, Architecture, Definitions, Configuration, Resources, and Brief. The studio uses CYBERSPHERE v4 tokens, Dark and Light themes, and a remembered theme toggle.

On Detect, the studio finds a frontal face with OpenCV’s Haar cascade, expands the box, resizes the crop to 48×48 in the model’s channel count, and returns happy / sad / neutral / surprise scores. An image whose longest side is at most 96 pixels is treated as an already-cropped face. If no face is found, the full frame is scored and marked unreliable.

A score is deferred when confidence is below **0.45** or the margin to the runner-up is below **0.12**. Models, Architecture, Configuration, and Brief read the committed `report.json`. Dataset counts, sample thumbnails, and `/media/...` read the unpacked `data/` tree. Aperture does not read `samples/`.

![Aperture Architecture view](docs/screenshots/studio-architecture.png)

![Aperture Models view](docs/screenshots/studio-models.png)

The HTML write-up is the same notebook, exported for reading without Jupyter:

![Notebook HTML export, opening sections](docs/screenshots/notebook-html-top.png)

## What this repository contains

| Path | Role |
| --- | --- |
| [`notebooks/Facial_Emotion_Detection_Solution.ipynb`](notebooks/Facial_Emotion_Detection_Solution.ipynb) | Executed solution notebook |
| [`Facial_Emotion_Detection_Solution.html`](Facial_Emotion_Detection_Solution.html) | HTML export of that notebook |
| [`notebooks/build_notebook.py`](notebooks/build_notebook.py) | Regenerates the notebook skeleton (overwrites the `.ipynb`) |
| [`notebooks/narrative.py`](notebooks/narrative.py) | Builds observation and recommendation prose from `models/report.json` |
| [`notebooks/apply_insights.py`](notebooks/apply_insights.py) | Writes that prose into the notebook and into `report.json` |
| [`fer_layers.py`](fer_layers.py) | Serializable `InputPrep` layer used by every saved model |
| [`models/report.json`](models/report.json) | Training report, metrics, confusion matrices, layers, and narrative |
| [`models/class_names.json`](models/class_names.json) | Class order: `happy`, `neutral`, `sad`, `surprise` |
| [`models/training_log.txt`](models/training_log.txt) | Per-epoch log from the 2026-11-22 CPU run |
| [`models/figures/mean_faces.png`](models/figures/mean_faces.png) | Mean training face for each class |
| [`app/`](app/) | Aperture FastAPI server and static studio |
| [`run.sh`](run.sh) | Starts uvicorn on `127.0.0.1:8000` |
| [`requirements.txt`](requirements.txt) | Pinned Python dependencies |
| [`docs/screenshots/`](docs/screenshots/) | Studio and write-up figures used in this README |

`.gitignore` excludes `.venv/`, caches, `*.keras`, and `data/`.

`samples/` may still appear in some checkouts as preview crops from the write-up. Those identifiable face images are being removed for privacy. Aperture does not need them: it reads dataset images from `data/Facial_emotion_images` when that folder is unpacked.

## What this checkout is missing

A clone includes the executed notebook, the HTML export, and `models/report.json`. It does **not** include:

- `data/Facial_emotion_images/{train,validation,test}/{happy,sad,neutral,surprise}`
- `Facial_emotion_images.zip`
- `models/checkpoints/*.keras`
- `models/final_model.keras`

Until the course zip is unpacked and training writes the `.keras` files:

- Models, Architecture, Configuration, and Brief can still render from `report.json`
- Dataset counts, sample thumbnails, `/media/...`, and `/api/mean-faces.png` need the unpacked dataset
- `/api/predict` returns 404 because inference loads `models/checkpoints/{key}.keras`

## Setup

Create a virtual environment and install the pinned packages:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`run.sh` is a zsh script and expects `.venv/bin/python`. If zsh is unavailable:

```bash
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Train

1. Place `Facial_emotion_images.zip` in the project root or in `~/Downloads`, or unpack it to `data/Facial_emotion_images`.
2. Open [`notebooks/Facial_Emotion_Detection_Solution.ipynb`](notebooks/Facial_Emotion_Detection_Solution.ipynb) and run it from top to bottom.
3. Optional smoke run: `FER_SMOKE=1`. `apply_insights.py` refuses a smoke report.
4. After a graded run:

```bash
.venv/bin/python notebooks/apply_insights.py
```

5. HTML export is not scripted. The committed export is [`Facial_Emotion_Detection_Solution.html`](Facial_Emotion_Detection_Solution.html):

```bash
.venv/bin/jupyter nbconvert --to html notebooks/Facial_Emotion_Detection_Solution.ipynb --output-dir .
```

The recorded full run is `"smoke": false` in `report.json`, generated `2026-11-22T19:03:32.989982+00:00`. The training log runs from `2026-11-22T13:56:59` through `2026-11-22T16:03:13`.

## Run Aperture

```bash
./run.sh
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000).

![Aperture Brief view](docs/screenshots/studio-brief.png)

## Recorded results

Dataset counts in `models/report.json`:

| Split | happy | sad | neutral | surprise | total |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 3,976 | 3,982 | 3,978 | 3,173 | 15,109 |
| validation | 1,825 | 1,139 | 1,216 | 797 | 4,977 |
| test | 32 | 32 | 32 | 32 | 128 |

Seven networks, same protocol. Percentages are the values already rounded in the notebook narrative:

| Model | Trainable params | Epochs (best) | Val acc | Test acc | Macro F1 |
| --- | ---: | --- | ---: | ---: | ---: |
| Base CNN | 1,199,108 | 23 (17) | 62.8% | 63.3% | 61.7% |
| Base CNN (RGB) | 1,199,684 | 30 (29) | 66.9% | 71.1% | 71.1% |
| Second CNN | 1,273,828 | 35 (33) | 59.9% | 57.8% | 56.2% |
| VGG16 | 132,356 | 15 (15) | 52.2% | 54.7% | 54.8% |
| ResNet50 v2 | 525,572 | 15 (14) | 54.4% | 52.3% | 51.2% |
| EfficientNetB0 | 328,964 | 15 (12) | 57.6% | 61.7% | 61.2% |
| **Complex CNN** | **9,539,140** | **33 (27)** | **77.5%** | **80.5%** | **80.6%** |

Complex CNN led Base CNN (RGB) by 10.5 validation points, so the tie rule was not needed. `final_summary` lists total params 9,545,028, trainable 9,539,140, and non-trainable 5,888. Validation loss 0.594, test loss 0.534.

Complex CNN test per-class F1: happy 87.1%, neutral 71.6%, sad 69.8%, surprise 93.8%. Weakest test class: sad.

Validation confusion (rows true, columns predicted; order happy, neutral, sad, surprise):

```
happy     1509  142   99   75
neutral     78  902  201   35
sad         29  324  756   30
surprise    38   45   26  688
```

Largest validation confusion: sad predicted as neutral, 324 of 1,139 (28.4%).

Test confusion:

```
happy     27  3  1  1
neutral    1 24  7  0
sad        1  8 22  1
surprise   1  0  1 30
```

![Notebook comparison table](docs/screenshots/notebook-comparison.png)

## Privacy and use limits

The write-up and Aperture treat a score as an expression estimate for a cropped face. Act on happy or surprise only when the top score is at least 0.45 and leads the runner-up by at least 0.12. Otherwise show the scores and leave the response to a person.

This model is not a screening instrument and is not for mental-health, workplace, or classroom decisions. The conclusion states that no workflow treats the score as a diagnosis, a performance review, or a classroom signal. A low-margin `sad` must not open a clinical script, a refund policy, or a disciplinary note. The write-up cites Article 5 of the EU AI Act on inferring emotions in the workplace and in education, with narrow medical and safety exceptions.

Aperture binds to `127.0.0.1`. Camera frames and uploads are scored in memory. The studio rail note is: expressions, not diagnoses. A resting face is not a verdict.

README screenshots use studio UI and the HTML write-up. They do not include individual face crops, `samples/` portraits, or notebook class strips.
