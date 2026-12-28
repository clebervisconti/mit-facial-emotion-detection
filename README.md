# MIT Facial Emotion Detection

Capstone project that classifies a 48×48 grayscale face as **happy**, **sad**, **neutral**, or **surprise**. Training, evaluation, and the graded write-up live in a Jupyter notebook. A companion FastAPI studio called **Aperture** loads the saved Keras models and scores a camera frame, an upload, or a test crop.

The recorded run selected **Complex CNN** with **77.5%** validation accuracy on 4,977 images, **80.5%** test accuracy on 128 images, and **80.6%** macro F1. Those figures come from [`models/report.json`](models/report.json) and the executed notebook. Softmax scores are treated as uncalibrated. A thin margin is handed back to a person.

![Aperture Detect view](docs/screenshots/studio-detect.png)

The Detect screenshot above was captured from this checkout with the committed `models/report.json` and without the gitignored dataset or `.keras` weights. The model menu is empty, the test-folder thumbnails are empty, and scoring a face needs the files listed under [What this checkout is missing](#what-this-checkout-is-missing).

## What this repository contains

| Path | Role |
| --- | --- |
| [`notebooks/Facial_Emotion_Detection_Solution.ipynb`](notebooks/Facial_Emotion_Detection_Solution.ipynb) | Executed solution notebook |
| [`Facial_Emotion_Detection_Solution.html`](Facial_Emotion_Detection_Solution.html) | nbconvert HTML export of that notebook |
| [`notebooks/build_notebook.py`](notebooks/build_notebook.py) | Regenerates the notebook skeleton (overwrites the `.ipynb`) |
| [`notebooks/narrative.py`](notebooks/narrative.py) | Builds observation and recommendation prose from `models/report.json` |
| [`notebooks/apply_insights.py`](notebooks/apply_insights.py) | Writes that prose into the notebook and into `report.json` |
| [`fer_layers.py`](fer_layers.py) | Serializable Keras `InputPrep` layer used by every saved model |
| [`models/report.json`](models/report.json) | Training report, metrics, confusion matrices, layers, and narrative |
| [`models/class_names.json`](models/class_names.json) | Class order: `happy`, `neutral`, `sad`, `surprise` |
| [`models/training_log.txt`](models/training_log.txt) | Per-epoch loss and accuracy from the 2026-11-22 CPU run |
| [`models/figures/mean_faces.png`](models/figures/mean_faces.png) | Mean training face for each class |
| [`app/`](app/) | Aperture FastAPI server and static studio |
| [`samples/`](samples/) | Committed preview crops used by the write-up; Aperture does not read this folder |
| [`run.sh`](run.sh) | Starts uvicorn on `127.0.0.1:8000` |
| [`requirements.txt`](requirements.txt) | Pinned Python dependencies |
| [`docs/screenshots/`](docs/screenshots/) | Studio and write-up figures used in this README |

`.gitignore` excludes `.venv/`, caches, `*.keras`, and `data/`. Dataset images and trained weights stay out of git.

## What this checkout is missing

A clone of this repository includes the executed notebook, the HTML export, and `models/report.json`. It does **not** include:

- `data/Facial_emotion_images/{train,validation,test}/{happy,sad,neutral,surprise}`
- `Facial_emotion_images.zip`
- `models/checkpoints/*.keras`
- `models/final_model.keras`

Until the course zip is unpacked and the notebook (or an equivalent training run) writes the `.keras` files:

- Aperture Models, Architecture, Configuration, and Brief can still render from `report.json`
- Dataset counts, sample thumbnails, `/media/...`, and `/api/mean-faces.png` need the unpacked dataset
- `/api/predict` returns 404 because inference loads `models/checkpoints/{key}.keras`

The screenshots in this README were taken in that incomplete state. Dataset counts show as zero, the mean-face image on the Dataset view fails to load, and Detect has no test faces and no loadable checkpoints.

## Setup

Python 3.12 was used for the screenshots in this README. Create a virtual environment and install the pinned packages:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`run.sh` is a zsh script and expects `.venv/bin/python`. If zsh is unavailable, start the same server with:

```bash
.venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

## Train

1. Place `Facial_emotion_images.zip` in the project root or in `~/Downloads`, or unpack it to `data/Facial_emotion_images`.
2. Open [`notebooks/Facial_Emotion_Detection_Solution.ipynb`](notebooks/Facial_Emotion_Detection_Solution.ipynb) and run it from top to bottom. The notebook unpacks the zip when the data folder is missing.
3. Optional smoke run: `FER_SMOKE=1` shortens every epoch budget to 1 and patience to 1. `apply_insights.py` refuses a smoke report.
4. After a graded run:

```bash
.venv/bin/python notebooks/apply_insights.py
```

That script fills the ten insight cells and writes `narrative` back into `models/report.json`.

5. HTML export is not scripted. The committed export is [`Facial_Emotion_Detection_Solution.html`](Facial_Emotion_Detection_Solution.html). With the virtual environment active:

```bash
.venv/bin/jupyter nbconvert --to html notebooks/Facial_Emotion_Detection_Solution.ipynb --output-dir .
```

Training writes:

- `models/checkpoints/{base_cnn_gray,base_cnn_rgb,second_cnn,vgg16,resnet50v2,efficientnet_b0,complex_cnn}.keras`
- `models/final_model.keras`
- `models/report.json`, `models/class_names.json`, `models/training_log.txt`

Shared protocol in the recorded run: Adam at 0.001, sparse categorical cross-entropy, balanced class weights, in-model augmentation, early stopping on validation accuracy (patience 6, restore best), and ReduceLROnPlateau on validation loss. Selection uses the highest validation accuracy. Models within 1 percentage point are tied; ties prefer a grayscale custom net, then fewer parameters. Test accuracy is reported and is not used to pick the winner.

The recorded full run is `"smoke": false` in `report.json`, generated `2026-11-22T19:03:32.989982+00:00`. The training log runs from `2026-11-22T13:56:59` through `2026-11-22T16:03:13`.

![Notebook HTML export, opening sections](docs/screenshots/notebook-html-top.png)

## Run Aperture

```bash
./run.sh
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The studio has eight views: Detect, Dataset, Models, Architecture, Definitions, Configuration, Resources, and Brief.

Detect finds a frontal face with OpenCV’s Haar cascade, expands the box, resizes the crop to 48×48, and scores it with the chosen checkpoint. Images whose longest side is at most 96 pixels are treated as already-cropped faces. Preprocessing stays inside the saved Keras graph through `InputPrep` in [`fer_layers.py`](fer_layers.py). Aperture imports that module before `keras.models.load_model`. Inference loads `models/checkpoints/{key}.keras`. It does not load `models/final_model.keras`.

A score is deferred when confidence is below **0.45** or the margin to the runner-up is below **0.12**. Sad/neutral close calls get a specific review reason.

![Aperture Models view with recorded validation metrics](docs/screenshots/studio-models.png)

![Aperture Architecture view](docs/screenshots/studio-architecture.png)

![Aperture Configuration view](docs/screenshots/studio-configuration.png)

![Aperture Brief view](docs/screenshots/studio-brief.png)

The Dataset view in this checkout cannot list folder counts or mean faces, because `data/` is absent:

![Aperture Dataset view without the unpacked dataset](docs/screenshots/studio-dataset.png)

## Recorded results

Dataset counts in `models/report.json`:

| Split | happy | sad | neutral | surprise | total |
| --- | ---: | ---: | ---: | ---: | ---: |
| train | 3,976 | 3,982 | 3,978 | 3,173 | 15,109 |
| validation | 1,825 | 1,139 | 1,216 | 797 | 4,977 |
| test | 32 | 32 | 32 | 32 | 128 |

![Class distribution chart from the executed notebook](docs/screenshots/class-distribution-chart.png)

Mean training faces and the sad-minus-neutral difference are class averages from the same run:

![Mean training face per class](docs/screenshots/mean-training-faces.png)

![Sad minus neutral average](docs/screenshots/sad-minus-neutral.png)

Seven networks, same protocol. Percentages below are the values already rounded in the notebook narrative and in `report.json`:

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

![Complex CNN training curves](docs/screenshots/complex-cnn-curves.png)

Validation confusion (rows true, columns predicted; order happy, neutral, sad, surprise):

```
happy     1509  142   99   75
neutral     78  902  201   35
sad         29  324  756   30
surprise    38   45   26  688
```

Largest validation confusion: sad predicted as neutral, 324 of 1,139 (28.4%).

![Validation confusion matrix](docs/screenshots/validation-confusion.png)

Test confusion:

```
happy     27  3  1  1
neutral    1 24  7  0
sad        1  8 22  1
surprise   1  0  1 30
```

![Test confusion matrix](docs/screenshots/test-confusion.png)

The HTML write-up records the same comparison table and conclusion:

![Notebook comparison table](docs/screenshots/notebook-comparison.png)

![Notebook conclusion](docs/screenshots/notebook-conclusion.png)

## Privacy and use limits

The write-up and Aperture treat a score as an expression estimate for a cropped face. The product rule is deferral: act on happy or surprise only when the top score is at least 0.45 and leads the runner-up by at least 0.12. Otherwise show the scores and leave the response to a person.

The same model is **not** a screening instrument and is **not** for mental-health, workplace, or classroom decisions. The conclusion states that no workflow treats the score as a diagnosis, a performance review, or a classroom signal. A low-margin `sad` must not open a clinical script, a refund policy, or a disciplinary note. Emotion recognition is restricted; the write-up cites Article 5 of the EU AI Act on inferring emotions in the workplace and in education, with narrow medical and safety exceptions.

Aperture binds to `127.0.0.1`. Camera frames and uploads are scored in memory. The studio rail note is: expressions, not diagnoses. A resting face is not a verdict.

README screenshots use studio UI, metric charts, and mean-face averages.

## Screenshots

| File | What it shows |
| --- | --- |
| [`docs/screenshots/studio-detect.png`](docs/screenshots/studio-detect.png) | Detect view with no checkpoints and no test thumbs |
| [`docs/screenshots/studio-dataset.png`](docs/screenshots/studio-dataset.png) | Dataset view with zero counts because `data/` is missing |
| [`docs/screenshots/studio-models.png`](docs/screenshots/studio-models.png) | Recorded metrics, Complex CNN curve, validation confusion |
| [`docs/screenshots/studio-architecture.png`](docs/screenshots/studio-architecture.png) | Crop, classify, defer path and selected layers |
| [`docs/screenshots/studio-configuration.png`](docs/screenshots/studio-configuration.png) | Shared training configuration from `report.json` |
| [`docs/screenshots/studio-definitions.png`](docs/screenshots/studio-definitions.png) | Glossary, including the 0.45 / 0.12 deferral rule |
| [`docs/screenshots/studio-brief.png`](docs/screenshots/studio-brief.png) | Narrative brief rendered from `report.json` |
| [`docs/screenshots/notebook-html-top.png`](docs/screenshots/notebook-html-top.png) | HTML export opening sections |
| [`docs/screenshots/notebook-mean-faces.png`](docs/screenshots/notebook-mean-faces.png) | HTML export class-mean faces |
| [`docs/screenshots/notebook-class-distribution.png`](docs/screenshots/notebook-class-distribution.png) | HTML export class-count chart |
| [`docs/screenshots/notebook-comparison.png`](docs/screenshots/notebook-comparison.png) | HTML export comparison table |
| [`docs/screenshots/notebook-conclusion.png`](docs/screenshots/notebook-conclusion.png) | HTML export conclusion and use limits |
