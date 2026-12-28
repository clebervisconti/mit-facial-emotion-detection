#!/usr/bin/env python3
"""Build the capstone notebook that follows the learner outline."""

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

OUT = Path(__file__).resolve().parent / "Facial_Emotion_Detection_Solution.ipynb"


def md(nb, text, insight=None):
    cell = new_markdown_cell(text.strip() + "\n")
    if insight:
        cell.metadata["insight_id"] = insight
    nb.cells.append(cell)


def code(nb, text):
    nb.cells.append(new_code_cell(text.strip() + "\n"))


def build():
    nb = new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "FER Capstone",
        "language": "python",
        "name": "fer-mit",
    }
    nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}

    md(
        nb,
        """
# Facial Emotion Detection

Capstone solution for multi-class facial emotion recognition.

The notebook follows the assignment from the problem statement through exploratory analysis, custom convolutional networks, three transfer-learning backbones, a five-block grayscale network, and a confusion matrix for the model that is actually proposed. Run the cells from top to bottom. Commentary that depends on measured accuracy is written back into the observation cells from the saved metrics, so the prose matches this run.

A companion web app, Aperture, loads the same saved models and documents the architecture, the configuration, and the business recommendation.
""",
    )

    md(
        nb,
        """
## Problem Definition

**The context.** People read a large share of sentiment from the face. The brief cites the finding that about 55% of sentiment is carried by facial expression and other visual cues, and frames the work as affective computing: systems that notice emotion and respond in kind. The settings named in the brief are not equal. Understanding behavior, screening for mental-health signals, and making a customer-facing virtual assistant more natural do not carry the same risk, and one model should not be treated as fit for all three.

**The objectives.** Build a vision model that classifies a face as happy, sad, surprise, or neutral. Compare networks trained on these faces with ImageNet backbones. Recommend one model, say where it fails, and say what a business should refuse to do with it.

**The key questions.**

- Which visible cues separate the four classes, and which classes share a cue?
- Is the folder balance a problem, or is the harder issue that two emotions look alike?
- Are convolutional networks the right tool, and does color help when the files are grayscale?
- Do VGG16, ResNet v2, and EfficientNet beat a network trained from scratch on this set?
- Which model should be adopted, and what has to be true before anyone acts on a score?

**The problem formulation.** Supervised multi-class classification. Each image \\(x\\) has one label \\(y\\) in {happy, sad, surprise, neutral}. We learn \\(f(x)\\) and select it on validation accuracy. The test folder has only 32 images per class, so a test percentage is a final check, not a reason to pick a winner.
""",
    )

    md(
        nb,
        """
## About the dataset

The files are already split into `train`, `validation`, and `test`. Each split has four folders:

- **happy** — a pleased or laughing expression
- **sad** — a sad or upset expression
- **surprise** — a shocked or startled expression
- **neutral** — no prominent emotion

The images are 48×48 pixels and single-channel. They are tightly cropped faces, not full scenes. That fact decides the product shape later: the classifier should see a face crop, because that is the only thing it was trained on.
""",
    )

    md(
        nb,
        """
## Project setup

The assignment template mounts Google Drive because it was written for Colab. Colab is not required to train this notebook, and this run is local so it can be executed from start to finish in one environment. When the notebook does happen to be opened in Colab, the Drive mount still runs. Otherwise the dataset is read from `data/Facial_emotion_images`, and it is unpacked from the course zip if that folder is missing.
""",
    )

    code(
        nb,
        r'''
import os
from pathlib import Path

cwd = Path.cwd().resolve()
if (cwd / "data" / "Facial_emotion_images").exists():
    ROOT = cwd
elif (cwd.parent / "data" / "Facial_emotion_images").exists():
    ROOT = cwd.parent
else:
    ROOT = cwd.parent if (cwd.parent / "notebooks").exists() else cwd

cache = ROOT / ".cache"
(cache / "matplotlib").mkdir(parents=True, exist_ok=True)
(cache / "fontconfig").mkdir(parents=True, exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(cache / "matplotlib")
os.environ["XDG_CACHE_HOME"] = str(cache)
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

try:
    import google.colab  # type: ignore
    from google.colab import drive
    drive.mount("/content/drive")
    print("Running in Colab. Google Drive is mounted.")
except ImportError:
    print("Running outside Colab. Using the local project folder.")
    print("Project root:", ROOT)
''',
    )

    md(nb, "## Importing the Libraries")

    code(
        nb,
        r'''
%matplotlib inline

import gc
import json
import random
import shutil
import sys
import warnings
import zipfile
from datetime import datetime, timezone

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from IPython.display import display
from PIL import Image
from keras import layers
from sklearn.metrics import classification_report, confusion_matrix, f1_score

warnings.filterwarnings(
    "ignore",
    message="This model usually expects inputs",
)
tf.get_logger().setLevel("ERROR")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from fer_layers import InputPrep

keras.utils.set_random_seed(42)
random.seed(42)
np.random.seed(42)

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e0d6",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "font.size": 11,
    "figure.dpi": 120,
})

print("TensorFlow", tf.__version__)
print("Keras", keras.__version__)
print("Devices", tf.config.list_physical_devices())
print("InputPrep kinds: rescale, vgg, torch, efficientnet.")
''',
    )

    md(
        nb,
        """
## Let us load the data

The course zip is `Facial_emotion_images.zip`. If `data/Facial_emotion_images` is already unpacked, this cell only checks it. A missing folder is unpacked from the project directory or from `~/Downloads`.
""",
    )

    code(
        nb,
        r'''
DATA = ROOT / "data" / "Facial_emotion_images"
MODELS = ROOT / "models"
CHECKPOINT_DIR = MODELS / "checkpoints"
FIGURES = MODELS / "figures"
for folder in (MODELS, CHECKPOINT_DIR, FIGURES):
    folder.mkdir(parents=True, exist_ok=True)
(MODELS / "training_log.txt").write_text("epoch log\n")

if not (DATA / "train").exists():
    candidates = [
        ROOT / "Facial_emotion_images.zip",
        Path.home() / "Downloads" / "Facial_emotion_images.zip",
    ]
    found = next((path for path in candidates if path.exists()), None)
    if found is None:
        raise FileNotFoundError(
            "Dataset not found. Place Facial_emotion_images.zip in the project folder or Downloads."
        )
    print("Unpacking", found)
    with zipfile.ZipFile(found) as archive:
        archive.extractall(ROOT / "data")

SPLITS = ("train", "validation", "test")
if not (DATA / "train" / "happy").exists():
    raise FileNotFoundError(f"Expected class folders under {DATA}")

def list_images(folder):
    return sorted(
        path for path in Path(folder).iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )

sample = Image.open(next((DATA / "train" / "happy").glob("*.jpg")))
print("Sample image:", sample.size, sample.mode)
print("Dataset:", DATA)
''',
    )

    md(
        nb,
        """
## Visualizing our Classes

Each class is a folder of 48×48 faces. The question to answer while looking is which cue a person could use to separate that class from the other three, and which images would fool that rule.

Individual training faces are not published with this notebook. Preview crops used to live in `samples/`, and the executed notebook used to show the first eight training images of each class. Those portraits were removed. The pixel-average face is still shown: if two class averages look the same, the model will have to live on small differences and will confuse those two labels.
""",
    )

    md(nb, "### Happy")

    code(
        nb,
        r'''
def show(fig):
    """Render a figure into the notebook, then release it."""
    fig.tight_layout()
    display(fig)
    plt.close(fig)

def show_examples(label, n=8):
    """Describe one emotion class without publishing individual faces."""
    print(f"{label}: individual training faces are not shown in this published notebook.")
    print("The course images stay in data/Facial_emotion_images when unpacked locally.")
    print("Class-mean faces are shown later; those figures are pixel averages.")

show_examples("happy")
''',
    )

    md(
        nb,
        """
**Observations and insights.** Happiness is carried by an upward mouth and a lifted cheek. Teeth are often visible, and the skin at the outer corner of the eye creases. A few frames are three-quarter views or an open, tongue-out laugh, but the cue that separates this class is that lift. When a hand or a turned face hides the mouth, the eye crease is the remaining evidence. A product that only checks "is the mouth open?" will call some of these surprise.
""",
    )

    md(nb, "### Sad")

    code(nb, 'show_examples("sad")')

    md(
        nb,
        """
**Observations and insights.** Sadness shows up as a mouth that pulls down or presses shut, a heavier brow, and a gaze that is often lowered. Several faces are almost in profile, so only one corner of the mouth is in the frame. The separating cue is that downward tension. When the tension is slight, the picture is a resting face with a mood added, which is exactly the neutral class. This pair, not the folder counts, is the business risk: a support tool that treats "sad" as a fact will misfire on quiet faces.
""",
    )

    md(nb, "### Neutral")

    code(nb, 'show_examples("neutral")')

    md(
        nb,
        """
**Observations and insights.** Neutral is defined by an absence: no prominent emotion. The mouth is closed and relaxed, the brow is quiet, and the eyes are open. Sunglasses, a blank stare, and a weakly posed face all land here because the label is the residual category. There is no positive pattern for a filter to lock onto, only the lack of the other three. That is why this class will trade errors with sad, and sometimes with a small smile that did not lift the cheek enough to count as happy.
""",
    )

    md(nb, "### Surprised")

    code(nb, 'show_examples("surprise")')

    md(
        nb,
        """
**Observations and insights.** Surprise is the most separable class. The eyes open wide enough to show more of the white, the brows rise, and the mouth rounds into an open shape. Hands often cover the mouth. The hand is something people do when they are startled, but it removes the mouth cue, so the eyes have to carry the decision. A detector that was trained only on an open mouth will miss the covered-mouth cases. For an assistant, a clear surprise is a reasonable moment to pause and acknowledge; it is still not a reason to infer why the person is surprised.
""",
    )

    md(
        nb,
        """
### Class-mean faces

Averaging every training image in a class shows whether the typical face of that class is actually different. Brightness and pose wash out. What remains is the expression the model can hope to learn from a single frame.
""",
    )

    code(
        nb,
        r'''
def mean_face(split, label):
    """Pixel average of every image in a split/class. Same shape as the network input."""
    paths = list_images(DATA / split / label)
    total = np.zeros((48, 48), dtype=np.float64)
    for path in paths:
        total += np.asarray(Image.open(path).convert("L"), dtype=np.float64)
    return total / len(paths)

mean_labels = ["happy", "sad", "neutral", "surprise"]
means = {label: mean_face("train", label) for label in mean_labels}
fig, axes = plt.subplots(1, 4, figsize=(9.2, 2.8))
for ax, label in zip(axes, mean_labels):
    ax.imshow(means[label], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_title(label)
    ax.set_xticks([])
    ax.set_yticks([])
fig.suptitle("Mean training face", fontsize=13)
show(fig)

# The sad-minus-neutral average is the picture of the hard problem.
diff = means["sad"] - means["neutral"]
fig, ax = plt.subplots(figsize=(2.6, 2.6))
limit = np.percentile(np.abs(diff), 99)
im = ax.imshow(diff, cmap="coolwarm", vmin=-limit, vmax=limit, interpolation="nearest")
ax.set_title("Sad minus neutral")
ax.set_xticks([])
ax.set_yticks([])
fig.colorbar(im, ax=ax, fraction=0.046)
show(fig)
print("Mean absolute pixel difference, sad vs neutral:", round(float(np.mean(np.abs(diff))), 2))
print("Mean absolute pixel difference, surprise vs neutral:", round(float(np.mean(np.abs(means["surprise"] - means["neutral"]))), 2))
''',
    )

    md(
        nb,
        """
**Observations and insights.** The happy average keeps a lighter, wider mouth. The surprise average keeps a dark open mouth and a brighter eye band. The sad and neutral averages are close: both are a frontal resting face. Their difference image is faint, which is the visual reason those two labels will dominate the off-diagonal of the confusion matrix. Surprise stands far enough away from neutral that it should be the easy class. Further pixel histograms would mostly rediscover that some photos are brighter than others. Batch normalization and the contrast augmentation absorb that. The mean face is the exploratory step that changes the model we build.
""",
    )

    md(nb, "## Checking Distribution of Classes")

    code(
        nb,
        r'''
counts = {}
for split in SPLITS:
    counts[split] = {}
    for label in mean_labels:
        counts[split][label] = len(list_images(DATA / split / label))

fig, ax = plt.subplots(figsize=(8.2, 3.8))
x = np.arange(len(mean_labels))
width = 0.25
palette = {"train": "#1f4d3a", "validation": "#9d3b28", "test": "#c4a574"}
for offset, split in enumerate(SPLITS):
    values = [counts[split][label] for label in mean_labels]
    bars = ax.bar(x + (offset - 1) * width, values, width, label=split, color=palette[split])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), str(value), ha="center", va="bottom", fontsize=8)
ax.set_xticks(x, mean_labels)
ax.set_ylabel("Images")
ax.set_title("Images per class and split")
ax.legend(frameon=False)
show(fig)

for split in SPLITS:
    total = sum(counts[split].values())
    shares = ", ".join(
        f"{label} {counts[split][label]} ({counts[split][label] / total:.1%})"
        for label in mean_labels
    )
    print(f"{split:12} n={total:5}  {shares}")
''',
    )

    md(
        nb,
        """
**Observations and insights.** The classes are not equal, and the inequality is not the same in every split.

Training has 15,109 faces: happy 3,976, neutral 3,978, sad 3,982, and surprise 3,173. Surprise is about 21% of training and each of the other classes is about 26%. That is a mild imbalance. It is corrected with balanced class weights, and it is not large enough to be the main failure mode.

Validation has 4,977 faces and is more skewed: happy is 1,825 (36.7%) and surprise is 797 (16.0%). Neutral is 1,216 and sad is 1,139. A model can look healthier than it is by preferring happy. Macro F1 is reported beside accuracy so a happy-heavy validation set cannot hide a weak class.

Test has 128 faces, 32 per class. It is balanced, and it is too small to rank models. One image moves test accuracy by 1/128, about 0.8 points. Model choice uses validation accuracy. Test accuracy is reported because the assignment asks for it, and it is read with that noise in mind.

**Are the classes equally distributed? Will the imbalance be a problem?** Training is close enough that class weights are a correction, not a rescue. The problem that will remain is sad versus neutral, which the mean faces already showed.

**Is there more exploratory work that would help?** The class means are the plot that changes a decision. A landmark model would also help, and it is a different project: this network has to discover the mouth and the eyes as filters.
""",
    )

    md(
        nb,
        """
## Creating our Data Loaders

Loaders are built for both `grayscale` and `rgb`. The files have one channel. The RGB loader repeats that channel three times, because that is what the ImageNet backbones require. It does not add color.

Pixels stay in the 0–255 range here. Each model rescales or recenters inside its own graph, so a saved model can be handed a raw crop by the web app without a second preprocessing manual.

Augmentation lives inside the model rather than in the loader: a horizontal flip, a rotation of about ±11 degrees, ±8% zoom, ±8% shift, and a small contrast jitter. Those layers do nothing at inference time. Reflect padding is used so the network cannot treat a black corner as a feature.

The same optimizer, the same early-stopping rule, the same class weights, and the same augmentation family are used for every model. The comparison is about architecture. Label smoothing and a learning-rate search are left as follow-up work so they do not get mixed into the architecture result.
""",
    )

    code(
        nb,
        r'''
IMG_SIZE = 48
BATCH = 128
SEED = 42
# Smoke runs prove the notebook executes. The graded run uses the full budget.
SMOKE = os.environ.get("FER_SMOKE") == "1"
PATIENCE = 1 if SMOKE else 6

def epoch_budget(full):
    return 1 if SMOKE else full

def make_dataset(split, color_mode, class_names, training):
    """Directory loader. Training batches are reshuffled each epoch; validation and test stay in order."""
    dataset = keras.utils.image_dataset_from_directory(
        DATA / split,
        labels="inferred",
        label_mode="int",
        class_names=class_names,
        color_mode=color_mode,
        batch_size=BATCH,
        image_size=(IMG_SIZE, IMG_SIZE),
        shuffle=training,
        seed=SEED,
        interpolation="bilinear",
        verbose=False,
    )
    names = list(dataset.class_names)
    dataset = dataset.cache()
    if training:
        batches = int(dataset.cardinality().numpy())
        if batches < 1:
            batches = 128
        dataset = dataset.shuffle(batches, seed=SEED, reshuffle_each_iteration=True)
    return dataset.prefetch(tf.data.AUTOTUNE), names

# Class order is fixed so a grayscale index and an RGB index mean the same emotion.
ordered_names = ["happy", "neutral", "sad", "surprise"]
train_gray, class_names = make_dataset("train", "grayscale", ordered_names, training=True)
val_gray, _ = make_dataset("validation", "grayscale", ordered_names, training=False)
test_gray, _ = make_dataset("test", "grayscale", ordered_names, training=False)
train_rgb, rgb_names = make_dataset("train", "rgb", ordered_names, training=True)
val_rgb, _ = make_dataset("validation", "rgb", ordered_names, training=False)
test_rgb, _ = make_dataset("test", "rgb", ordered_names, training=False)
if class_names != ordered_names or rgb_names != ordered_names:
    raise RuntimeError(f"Class order drifted: {class_names} {rgb_names}")

print("Caching the six loaders in memory so later epochs read pixels, not the disk.")
for dataset in (train_gray, val_gray, test_gray, train_rgb, val_rgb, test_rgb):
    for _ in dataset:
        pass

gray_images, gray_labels = next(iter(train_gray))
rgb_images, _ = next(iter(train_rgb))
print("Grayscale batch", tuple(gray_images.shape), "labels", tuple(gray_labels.shape))
print(
    "Pixel range",
    round(float(tf.reduce_min(gray_images)), 1),
    "to",
    round(float(tf.reduce_max(gray_images)), 1),
)
print("RGB batch", tuple(rgb_images.shape), "(three copies of the gray face)")

# Balanced class weights: n_samples / (n_classes * n_class). Surprise is lifted slightly, happy is eased slightly.
train_counts = np.array([counts["train"][name] for name in class_names], dtype=np.float64)
CLASS_WEIGHT = {
    index: float(train_counts.sum() / (len(class_names) * train_counts[index]))
    for index in range(len(class_names))
}
for index, name in enumerate(class_names):
    print(f"class weight {name:10} {CLASS_WEIGHT[index]:.3f}")
''',
    )

    md(
        nb,
        """
## Model Building

**Are convolutional networks the right approach, or should this be a flat neural network?** Convolution is the right approach. A smile is an arrangement of neighboring pixels, and the same mouth-corner pattern can sit a few pixels left or right depending on the crop. A convolutional layer looks at a small neighborhood and reuses that filter across the face. A dense network on a flattened 48×48 vector would need a separate weight for every position, would ignore the neighborhood, and would overfit 15,000 faces. Those advantages apply directly here: local receptive fields, shared weights, and pooling that tolerates a face that is not perfectly centered.

**What does "satisfactory" mean before the numbers?** Chance is 25%. A model is worth discussing once validation accuracy is clearly above that and macro F1 is in the same range. It is ready to influence a customer-facing tone only if the weak class is still usable, and only behind a rule that refuses low-margin decisions. The numbers below are judged against that bar.
""",
    )

    md(
        nb,
        """
### Creating the Base Neural Network

The base network is deliberately small: two convolutional layers, two pooling stages, one dense layer, and dropout. It is the floor. If a later network does not beat this floor on the validation set, it does not deserve to be deployed.

The same floor is trained twice, once on grayscale and once on RGB, with the same epoch budget. That is the color-mode experiment. The RGB run sees three identical channels.
""",
    )

    code(
        nb,
        r'''
RESULTS = []
TRAIN_COLOR = "#1f4d3a"
VAL_COLOR = "#9d3b28"

def apply_augmentation(x, prefix):
    """Augment raw 0-255 pixels. Inactive when the model is called with training=False."""
    # 0.03 of a full turn is about ±11 degrees, close to a ±10 degree face tilt.
    x = layers.RandomFlip("horizontal", seed=SEED, name=f"{prefix}_flip")(x)
    x = layers.RandomRotation(0.03, fill_mode="reflect", seed=SEED + 1, name=f"{prefix}_rotate")(x)
    x = layers.RandomZoom(0.08, fill_mode="reflect", seed=SEED + 2, name=f"{prefix}_zoom")(x)
    x = layers.RandomTranslation(0.08, 0.08, fill_mode="reflect", seed=SEED + 3, name=f"{prefix}_shift")(x)
    x = layers.RandomContrast(0.10, value_range=(0, 255), seed=SEED + 4, name=f"{prefix}_contrast")(x)
    return x

def parameter_counts(model):
    total = int(model.count_params())
    trainable = int(sum(int(tf.size(weight)) for weight in model.trainable_weights))
    return total, trainable

def plot_history(history, title):
    """Accuracy and loss, with the restored epoch marked. The faint line is chance."""
    acc = [float(v) for v in history.history["accuracy"]]
    val_acc = [float(v) for v in history.history["val_accuracy"]]
    loss = [float(v) for v in history.history["loss"]]
    val_loss = [float(v) for v in history.history["val_loss"]]
    best = int(np.argmax(val_acc))
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.5))
    axes[0].plot(acc, color=TRAIN_COLOR, label="Train")
    axes[0].plot(val_acc, color=VAL_COLOR, label="Validation")
    axes[0].axhline(0.25, color="#b7b1a6", linestyle="--", linewidth=1, label="Chance")
    axes[0].scatter([best], [val_acc[best]], color=VAL_COLOR, zorder=3)
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend(frameon=False)
    axes[1].plot(loss, color=TRAIN_COLOR, label="Train")
    axes[1].plot(val_loss, color=VAL_COLOR, label="Validation")
    axes[1].scatter([best], [val_loss[best]], color=VAL_COLOR, zorder=3)
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend(frameon=False)
    fig.suptitle(title, fontsize=13)
    show(fig)

def compile_and_fit(model, train_ds, val_ds, epochs, learning_rate):
    """Adam, accuracy, early stopping on validation accuracy, and a learning rate that halves when the loss stalls."""
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    class EpochLog(keras.callbacks.Callback):
        """Write one line per epoch. Notebook output stays quiet until the cell finishes."""

        def on_epoch_end(self, epoch, logs=None):
            logs = logs or {}
            line = (
                f"{datetime.now().isoformat(timespec='seconds')} {self.model.name} "
                f"epoch {epoch + 1} loss {float(logs.get('loss', 0)):.4f} "
                f"acc {float(logs.get('accuracy', 0)):.4f} "
                f"val_loss {float(logs.get('val_loss', 0)):.4f} "
                f"val_acc {float(logs.get('val_accuracy', 0)):.4f}\n"
            )
            with (MODELS / "training_log.txt").open("a") as handle:
                handle.write(line)

    callbacks = [
        EpochLog(),
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=PATIENCE,
            min_delta=0.001,
            restore_best_weights=True,
            verbose=0,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=0,
        ),
    ]
    # shuffle=False because the dataset already reshuffles. Passing True only emits a warning and is ignored.
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=CLASS_WEIGHT,
        callbacks=callbacks,
        shuffle=False,
        verbose=2,
    )
    return history

def aligned_predictions(model, dataset):
    """One pass, so labels and predictions cannot drift apart."""
    y_true = []
    y_prob = []
    for images, labels in dataset:
        y_true.append(labels.numpy())
        y_prob.append(model(images, training=False).numpy())
    return np.concatenate(y_true), np.concatenate(y_prob)

def evaluate_and_record(model, history, val_ds, test_ds, key, name, family, color_mode, summary, learning_rate):
    """Score the restored weights and keep a JSON-serializable record for the report and the web app."""
    val_loss, val_accuracy = model.evaluate(val_ds, verbose=0)
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    y_true, y_prob = aligned_predictions(model, test_ds)
    y_pred = y_prob.argmax(axis=1)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    per_class = {}
    for label in class_names:
        per_class[label] = {
            "precision": float(report[label]["precision"]),
            "recall": float(report[label]["recall"]),
            "f1": float(report[label]["f1-score"]),
            "support": int(report[label]["support"]),
        }
    acc = [float(v) for v in history.history["accuracy"]]
    val_acc_hist = [float(v) for v in history.history["val_accuracy"]]
    best_epoch = int(np.argmax(val_acc_hist)) + 1
    total, trainable = parameter_counts(model)
    manual_accuracy = float((y_pred == y_true).mean())
    if abs(manual_accuracy - float(test_accuracy)) > 1e-3:
        raise RuntimeError(f"Test accuracy mismatch for {key}: {manual_accuracy} vs {test_accuracy}")
    record = {
        "key": key,
        "name": name,
        "family": family,
        "color_mode": color_mode,
        "summary": summary,
        "total_params": total,
        "trainable_params": trainable,
        "epochs_ran": len(acc),
        "best_epoch": best_epoch,
        "learning_rate": learning_rate,
        "train_accuracy_at_best": acc[best_epoch - 1],
        "val_accuracy_at_best_epoch": val_acc_hist[best_epoch - 1],
        "val_accuracy": float(val_accuracy),
        "val_loss": float(val_loss),
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(range(len(class_names))), zero_division=0)),
        "per_class": per_class,
        "history": {
            "accuracy": acc,
            "val_accuracy": val_acc_hist,
            "loss": [float(v) for v in history.history["loss"]],
            "val_loss": [float(v) for v in history.history["val_loss"]],
        },
    }
    RESULTS.append(record)
    path = CHECKPOINT_DIR / f"{key}.keras"
    model.save(path)
    weak = min(per_class, key=lambda label: per_class[label]["f1"])
    print(
        f"{name}: val {val_accuracy:.3f} | test {test_accuracy:.3f} | "
        f"macro F1 {record['macro_f1']:.3f} | best epoch {best_epoch}/{len(acc)} | "
        f"weakest test class {weak}"
    )
    print(f"Saved {path.relative_to(ROOT)}")
    return record

def release(model):
    """Drop a fitted network before the next architecture is built."""
    del model
    gc.collect()
''',
    )

    code(
        nb,
        r'''
def build_base(channels, name, prep_kind):
    """Two-block floor. channels is 1 for grayscale and 3 for the color-mode twin."""
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, channels), name="image")
    x = apply_augmentation(inputs, prefix=name)
    x = InputPrep(kind=prep_kind, name=f"{name}_prep")(x)
    x = layers.Conv2D(32, 3, padding="same", activation="relu", kernel_initializer="he_normal", name=f"{name}_conv1")(x)
    x = layers.MaxPooling2D(name=f"{name}_pool1")(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu", kernel_initializer="he_normal", name=f"{name}_conv2")(x)
    x = layers.MaxPooling2D(name=f"{name}_pool2")(x)
    x = layers.Flatten(name=f"{name}_flatten")(x)
    x = layers.Dense(128, activation="relu", kernel_initializer="he_normal", name=f"{name}_dense")(x)
    x = layers.Dropout(0.30, name=f"{name}_drop")(x)
    outputs = layers.Dense(len(class_names), activation="softmax", name="emotion")(x)
    return keras.Model(inputs, outputs, name=name)

base_model = build_base(1, "base_cnn_gray", "rescale")
base_model.summary()
''',
    )

    md(nb, "### Compiling and Training the Model")

    code(
        nb,
        r'''
base_history = compile_and_fit(
    base_model,
    train_gray,
    val_gray,
    epochs=epoch_budget(30),
    learning_rate=1e-3,
)
plot_history(base_history, "Base CNN, grayscale")
''',
    )

    md(nb, "### Evaluating the Model on the Test Set")

    code(
        nb,
        r'''
evaluate_and_record(
    base_model,
    base_history,
    val_gray,
    test_gray,
    key="base_cnn_gray",
    name="Base CNN",
    family="custom",
    color_mode="grayscale",
    summary="Two convolutional layers (32 and 64 filters), max pooling, a 128-unit dense layer, and 30% dropout. Grayscale input, rescaled inside the model.",
    learning_rate=1e-3,
)
release(base_model)
''',
    )

    md(
        nb,
        "This cell is completed from the training metrics after the run, so the commentary matches the measured results.",
        insight="obs_base",
    )

    md(
        nb,
        """
### Color mode on the same base network

The hypothesis: grayscale should match or beat RGB. The files are mode `L`. The RGB loader stacks the same gray values three times, so the first convolutional layer has three times as many incoming weights and no new information to spend them on.
""",
    )

    code(
        nb,
        r'''
base_rgb = build_base(3, "base_cnn_rgb", "rescale")
base_rgb.summary()
base_rgb_history = compile_and_fit(
    base_rgb,
    train_rgb,
    val_rgb,
    epochs=epoch_budget(30),
    learning_rate=1e-3,
)
plot_history(base_rgb_history, "Base CNN, RGB")
evaluate_and_record(
    base_rgb,
    base_rgb_history,
    val_rgb,
    test_rgb,
    key="base_cnn_rgb",
    name="Base CNN (RGB)",
    family="custom",
    color_mode="rgb",
    summary="The same two-block network as the grayscale base, with three input channels that are copies of the gray face. Rescaled by 255, not ImageNet-centered, so the only change under test is the color mode.",
    learning_rate=1e-3,
)
release(base_rgb)
''',
    )

    md(
        nb,
        "This cell is completed from the training metrics after the run, so the commentary matches the measured results.",
        insight="obs_color",
    )

    md(
        nb,
        """
### Creating the second Convolutional Neural Network

A slightly larger network: three blocks, batch normalization, a Leaky ReLU, and dropout after each pool. The last map is flattened into a 256-unit layer, which is where the extra parameters sit. Convolution uses no bias before batch normalization, because the normalization will re-center the activations anyway.

Grayscale is kept for this model. The color experiment has its own section, and the later complex network is specified as grayscale by the assignment.
""",
    )

    code(
        nb,
        r'''
def build_second():
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="image")
    x = apply_augmentation(inputs, prefix="second")
    x = InputPrep(kind="rescale", name="second_prep")(x)
    specs = [(32, 0.20), (64, 0.25), (128, 0.30)]
    for index, (filters, dropout) in enumerate(specs, start=1):
        x = layers.Conv2D(
            filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal",
            name=f"second_conv{index}",
        )(x)
        x = layers.BatchNormalization(name=f"second_bn{index}")(x)
        x = layers.LeakyReLU(negative_slope=0.1, name=f"second_act{index}")(x)
        x = layers.MaxPooling2D(name=f"second_pool{index}")(x)
        x = layers.Dropout(dropout, name=f"second_drop{index}")(x)
    x = layers.Flatten(name="second_flatten")(x)
    x = layers.Dense(256, activation="relu", kernel_initializer="he_normal", name="second_dense")(x)
    x = layers.Dropout(0.40, name="second_drop_dense")(x)
    outputs = layers.Dense(len(class_names), activation="softmax", name="emotion")(x)
    return keras.Model(inputs, outputs, name="second_cnn")

second_model = build_second()
second_model.summary()
''',
    )

    md(nb, "### Compiling and Training the Model")

    code(
        nb,
        r'''
second_history = compile_and_fit(
    second_model,
    train_gray,
    val_gray,
    epochs=epoch_budget(35),
    learning_rate=1e-3,
)
plot_history(second_history, "Second CNN")
''',
    )

    md(nb, "### Evaluating the Model on the Test Set")

    code(
        nb,
        r'''
evaluate_and_record(
    second_model,
    second_history,
    val_gray,
    test_gray,
    key="second_cnn",
    name="Second CNN",
    family="custom",
    color_mode="grayscale",
    summary="Three convolutional blocks (32, 64, 128), batch normalization, Leaky ReLU, dropout, a flattened 256-unit dense layer, and 40% dropout. Grayscale.",
    learning_rate=1e-3,
)
release(second_model)
''',
    )

    md(
        nb,
        "This cell is completed from the training metrics after the run, so the commentary matches the measured results.",
        insight="obs_second",
    )

    md(
        nb,
        """
## Think About It

The questions in this part of the assignment are answered from the three runs above.

- Did the models have a satisfactory performance? If not, what are the likely reasons?
- Which color mode did better, and is RGB doing any work when the photographs are already black and white?

The measured answers are in the observation cells for the color-mode run and the second network.
""",
    )

    md(
        nb,
        """
## Transfer Learning Architectures

VGG16, ResNet50 v2, and EfficientNetB0 are trained as frozen ImageNet backbones with a new head: dropout, a 256-unit dense layer, dropout, and a four-way softmax. The backbone is called with `training=False` so its batch-normalization statistics stay at the values learned on ImageNet.

These backbones require three channels. They receive the RGB loader, whose channels are copies of the gray face. They are not resized to 224×224. At 48×48 the experiment asks a fair question: do filters trained on ordinary photographs help a face that is already only 48 pixels wide? Upsampling a 48×48 face to 224 invents pixels and hides the mismatch. VGG's five pooling stages reduce 48×48 to a 1×1 map. ResNet v2 and EfficientNetB0 keep a 2×2 map. That collapse is part of the finding, not an accident to be smoothed over.

Preprocessing is not the same function for each backbone, and getting it wrong makes transfer learning look worse than it is.

- VGG16 expects caffe preprocessing: RGB to BGR, then subtract the ImageNet means.
- ResNet50 v2 expects the torch-style scale to [-1, 1].
- EfficientNetB0 rescales inside the network. Its `preprocess_input` is a no-op, so dividing by 255 a second time would be a bug.

`InputPrep` applies the matching step and is saved with the model.
""",
    )

    md(
        nb,
        """
### Creating our Data Loaders for Transfer Learning Architectures

The RGB loaders from the color-mode section are reused. They already yield 48×48×3 batches in the 0–255 range, in the same class order as the grayscale loaders.
""",
    )

    code(
        nb,
        r'''
print("Transfer-learning input", tuple(rgb_images.shape), "class order", class_names)
print("Train batches", int(train_rgb.cardinality().numpy()), "validation batches", int(val_rgb.cardinality().numpy()))
''',
    )

    md(nb, "## VGG16 Model")
    md(nb, "### Importing the VGG16 Architecture")

    code(
        nb,
        r'''
def build_transfer(constructor, prep_kind, name):
    """Frozen ImageNet backbone plus a small head. Only the head is trained."""
    backbone = constructor(
        include_top=False,
        weights="imagenet",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        pooling="avg",
    )
    backbone.trainable = False
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="image")
    x = apply_augmentation(inputs, prefix=name)
    x = InputPrep(kind=prep_kind, name=f"{name}_prep")(x)
    x = backbone(x, training=False)
    x = layers.Dropout(0.40, name=f"{name}_drop_pool")(x)
    x = layers.Dense(256, activation="relu", kernel_initializer="he_normal", name=f"{name}_dense")(x)
    x = layers.Dropout(0.30, name=f"{name}_drop_dense")(x)
    outputs = layers.Dense(len(class_names), activation="softmax", name="emotion")(x)
    model = keras.Model(inputs, outputs, name=name)
    total, trainable = parameter_counts(model)
    print(
        f"{name}: backbone parameters {backbone.count_params():,} | "
        f"model parameters {total:,} | trainable {trainable:,}"
    )
    return model

vgg_model = build_transfer(keras.applications.VGG16, "vgg", "vgg16")
vgg_model.summary()
''',
    )

    md(
        nb,
        """
### Model Building

The head on top of VGG16 is global average pooling (requested from the backbone), dropout, a 256-unit ReLU layer, dropout, and the four-class softmax. The backbone weights stay frozen. This is the "architecture on top of the transfer layer" the assignment allows: a small classifier that has to work with a 512-dimensional description of a 1×1 map.
""",
    )

    md(nb, "### Compiling and Training the VGG16 Model")

    code(
        nb,
        r'''
vgg_history = compile_and_fit(
    vgg_model,
    train_rgb,
    val_rgb,
    epochs=epoch_budget(15),
    learning_rate=1e-3,
)
plot_history(vgg_history, "VGG16, frozen")
''',
    )

    md(nb, "### Evaluating the VGG16 model")

    code(
        nb,
        r'''
evaluate_and_record(
    vgg_model,
    vgg_history,
    val_rgb,
    test_rgb,
    key="vgg16",
    name="VGG16",
    family="transfer",
    color_mode="rgb",
    summary="Frozen ImageNet VGG16 with global average pooling, then dropout, a 256-unit dense layer, dropout, and softmax. Caffe preprocessing inside the model. Input is 48×48 RGB.",
    learning_rate=1e-3,
)
release(vgg_model)
''',
    )

    md(
        nb,
        """
**Think about it.**

- What is the general trend in the training curves?
- Is training accuracy consistently improving?
- Is validation accuracy improving in the same way?
""",
    )

    md(
        nb,
        "This cell is completed from the training metrics after the run, so the commentary matches the measured results.",
        insight="obs_vgg",
    )

    md(
        nb,
        """
The head above is already a custom classifier on the frozen VGG features. Unfreezing the last convolutional block would be a second experiment. It is not mixed into this comparison: the question here is whether the pretrained features, used as shipped, are the right representation for a 48×48 face.
""",
    )

    md(nb, "## ResNet V2 Model")

    code(
        nb,
        r'''
resnet_model = build_transfer(keras.applications.ResNet50V2, "torch", "resnet50v2")
resnet_model.summary()
''',
    )

    md(
        nb,
        """
### Model Building

ResNet50 v2 is imported without its classification head and pooled to a vector. The same dense head used for VGG16 is added, so the backbone is what changes, not the classifier on top. Preprocessing scales pixels to [-1, 1].
""",
    )

    md(nb, "### Compiling and Training the Model")

    code(
        nb,
        r'''
resnet_history = compile_and_fit(
    resnet_model,
    train_rgb,
    val_rgb,
    epochs=epoch_budget(15),
    learning_rate=1e-3,
)
plot_history(resnet_history, "ResNet50 v2, frozen")
''',
    )

    md(nb, "### Evaluating the ResNet Model")

    code(
        nb,
        r'''
evaluate_and_record(
    resnet_model,
    resnet_history,
    val_rgb,
    test_rgb,
    key="resnet50v2",
    name="ResNet50 v2",
    family="transfer",
    color_mode="rgb",
    summary="Frozen ImageNet ResNet50 v2 with global average pooling and the same 256-unit head as VGG16. Pixels are scaled to [-1, 1] inside the model.",
    learning_rate=1e-3,
)
release(resnet_model)
''',
    )

    md(
        nb,
        "This cell is completed from the training metrics after the run, so the commentary matches the measured results.",
        insight="obs_resnet",
    )

    md(nb, "## EfficientNet Model")

    code(
        nb,
        r'''
efficient_model = build_transfer(keras.applications.EfficientNetB0, "efficientnet", "efficientnet_b0")
efficient_model.summary()
''',
    )

    md(
        nb,
        """
### Model Building

EfficientNetB0 already contains a rescaling layer and an ImageNet normalization layer. `InputPrep` only casts the image to float. Applying a second 1/255 scaling would feed the backbone numbers near zero. The head matches the other two transfer models.
""",
    )

    md(nb, "### Compiling and Training the Model")

    code(
        nb,
        r'''
efficient_history = compile_and_fit(
    efficient_model,
    train_rgb,
    val_rgb,
    epochs=epoch_budget(15),
    learning_rate=1e-3,
)
plot_history(efficient_history, "EfficientNetB0, frozen")
''',
    )

    md(nb, "### Evaluating the EfficientNet Model")

    code(
        nb,
        r'''
evaluate_and_record(
    efficient_model,
    efficient_history,
    val_rgb,
    test_rgb,
    key="efficientnet_b0",
    name="EfficientNetB0",
    family="transfer",
    color_mode="rgb",
    summary="Frozen ImageNet EfficientNetB0. The backbone rescales internally, so the saved model is given raw 0–255 pixels. Same 256-unit head as the other transfer models.",
    learning_rate=1e-3,
)
release(efficient_model)
''',
    )

    md(
        nb,
        "This cell is completed from the training metrics after the run, so the commentary matches the measured results.",
        insight="obs_efficientnet",
    )

    md(
        nb,
        """
**Think about it.**

- How do the three transfer models compare with each other and with the custom networks trained so far?
- Is the accuracy something to be satisfied with?
- Is the RGB color mode the thing holding them back?
""",
    )

    md(
        nb,
        "This cell is completed from the training metrics after the run, so the commentary matches the measured results.",
        insight="obs_tl",
    )

    md(
        nb,
        """
Now that several pretrained models have been tried, a deeper network is trained from scratch on the grayscale faces. The point is to separate two explanations. Either these faces need a large pretrained prior, or they need filters that are allowed to learn a mouth and a pair of eyes from the only images that matter.
""",
    )

    md(nb, "## Building a Complex Neural Network Architecture")

    md(
        nb,
        """
Five convolutional blocks, two 3×3 convolutions each, with batch normalization, Leaky ReLU, and dropout. Filter counts are 64, 128, 256, 512, and 512. Pooling is applied on the first four blocks only.

A fifth pool would turn the 3×3 map into a single cell and throw away the last spatial arrangement of the face. Leaving the 3×3 map, then using global average pooling, mixes three positions across the face without the parameter explosion of flattening a 512-channel map. The parameter count lands in the range of the smaller transfer models, with one difference that matters: every filter is trained, and the input has the one channel the files actually contain.
""",
    )

    md(
        nb,
        """
## Creating our Data Loaders

The grayscale loaders are reused. Color mode is grayscale, as specified for this architecture.
""",
    )

    code(
        nb,
        '''
print("Complex-model input", tuple(gray_images.shape), "cached train batches", int(train_gray.cardinality().numpy()))
''',
    )

    md(nb, "### Model Building")

    code(
        nb,
        r'''
def conv_block(x, filters, dropout, pool, block_name):
    """Two 3×3 convolutions, normalization, and an optional pool. Bias is omitted because batch norm follows."""
    x = layers.Conv2D(
        filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal",
        name=f"{block_name}_conv_a",
    )(x)
    x = layers.BatchNormalization(name=f"{block_name}_bn_a")(x)
    x = layers.LeakyReLU(negative_slope=0.1, name=f"{block_name}_act_a")(x)
    x = layers.Conv2D(
        filters, 3, padding="same", use_bias=False, kernel_initializer="he_normal",
        name=f"{block_name}_conv_b",
    )(x)
    x = layers.BatchNormalization(name=f"{block_name}_bn_b")(x)
    x = layers.LeakyReLU(negative_slope=0.1, name=f"{block_name}_act_b")(x)
    if pool:
        x = layers.MaxPooling2D(name=f"{block_name}_pool")(x)
    x = layers.Dropout(dropout, name=f"{block_name}_drop")(x)
    return x

def build_complex():
    inputs = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1), name="image")
    x = apply_augmentation(inputs, prefix="complex")
    x = InputPrep(kind="rescale", name="complex_prep")(x)
    specs = [
        (64, 0.15, True),
        (128, 0.20, True),
        (256, 0.25, True),
        (512, 0.30, True),
        (512, 0.35, False),
    ]
    for index, (filters, dropout, pool) in enumerate(specs, start=1):
        x = conv_block(x, filters, dropout, pool, f"block{index}")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu", kernel_initializer="he_normal", name="complex_dense")(x)
    x = layers.Dropout(0.40, name="complex_drop_dense")(x)
    outputs = layers.Dense(len(class_names), activation="softmax", name="emotion")(x)
    return keras.Model(inputs, outputs, name="complex_cnn")

complex_model = build_complex()
complex_model.summary()
''',
    )

    md(nb, "### Compiling and Training the Model")

    code(
        nb,
        r'''
complex_history = compile_and_fit(
    complex_model,
    train_gray,
    val_gray,
    epochs=epoch_budget(40),
    learning_rate=1e-3,
)
plot_history(complex_history, "Complex CNN")
''',
    )

    md(nb, "### Evaluating the Model on Test Set")

    code(
        nb,
        r'''
evaluate_and_record(
    complex_model,
    complex_history,
    val_gray,
    test_gray,
    key="complex_cnn",
    name="Complex CNN",
    family="custom",
    color_mode="grayscale",
    summary="Five convolutional blocks with two 3×3 layers each (64, 128, 256, 512, 512), batch normalization, Leaky ReLU, dropout, pooling on the first four blocks, global average pooling, and a 256-unit dense layer. Grayscale.",
    learning_rate=1e-3,
)
release(complex_model)
''',
    )

    md(
        nb,
        "This cell is completed from the training metrics after the run, so the commentary matches the measured results.",
        insight="obs_complex",
    )

    md(nb, "### Plotting the Confusion Matrix for the chosen final model")

    md(
        nb,
        """
Selection rule, stated before looking at the test set:

1. Rank models by validation accuracy. The validation set has 4,977 images. The test set has 128.
2. Models within one percentage point of the leader are treated as tied. One point is about the noise of this validation size, and it is not a reason to prefer a 20-million-parameter backbone.
3. A tie goes to a grayscale network trained on these faces. It matches the real input, and it is the cheaper model to run beside an assistant.
4. If several grayscale models tie, the higher validation accuracy wins, then the smaller parameter count.

The test confusion matrix is what the assignment asks to plot. The validation matrix is plotted beside it because 32 images per class cannot support a story about which emotions collide.
""",
    )

    code(
        nb,
        r'''
def select_final(results):
    """Validation accuracy, with a one-point tie band that prefers a grayscale network trained here."""
    leader = max(result["val_accuracy"] for result in results)
    band = [result for result in results if leader - result["val_accuracy"] <= 0.01]

    def rank(result):
        custom_gray = result["family"] == "custom" and result["color_mode"] == "grayscale"
        return (custom_gray, result["val_accuracy"], -result["total_params"])

    band.sort(key=rank, reverse=True)
    return band[0], leader, band

def print_table(results, chosen_key):
    header = f"{'Model':<18} {'Mode':<10} {'Trainable':>12} {'Val':>7} {'Test':>7} {'F1':>7} {'Epoch':>7}"
    print(header)
    print("-" * len(header))
    for result in results:
        mark = "*" if result["key"] == chosen_key else " "
        print(
            f"{mark}{result['name']:<17} {result['color_mode']:<10} "
            f"{result['trainable_params']:>12,} {result['val_accuracy']:>7.3f} "
            f"{result['test_accuracy']:>7.3f} {result['macro_f1']:>7.3f} "
            f"{result['best_epoch']:>3}/{result['epochs_ran']:<3}"
        )

def plot_confusion(cm, title):
    fig, ax = plt.subplots(figsize=(5.1, 4.4))
    image = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)), class_names)
    ax.set_yticks(range(len(class_names)), class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    ax.grid(False)
    threshold = cm.max() / 2 if cm.max() else 0
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(
                col, row, int(cm[row, col]),
                ha="center", va="center",
                color="white" if cm[row, col] > threshold else "#1c1915",
            )
    fig.colorbar(image, ax=ax, fraction=0.046)
    show(fig)

chosen, leader, band = select_final(RESULTS)
print_table(RESULTS, chosen["key"])
print()
print(
    f"Selected {chosen['name']} on validation accuracy {chosen['val_accuracy']:.3f}. "
    f"Leader was {leader:.3f}. Models inside the one-point band: "
    + ", ".join(result["name"] for result in band)
)

final_model = keras.models.load_model(CHECKPOINT_DIR / f"{chosen['key']}.keras")
shutil.copyfile(CHECKPOINT_DIR / f"{chosen['key']}.keras", MODELS / "final_model.keras")

# Business rule embedded in the evaluation: quote validation when the two matrices disagree,
# because a stakeholder will otherwise remember the friendlier of two noisy test numbers.
test_ds = test_gray if chosen["color_mode"] == "grayscale" else test_rgb
val_ds = val_gray if chosen["color_mode"] == "grayscale" else val_rgb
y_test, p_test = aligned_predictions(final_model, test_ds)
y_val, p_val = aligned_predictions(final_model, val_ds)
cm_test = confusion_matrix(y_test, p_test.argmax(1), labels=list(range(len(class_names))))
cm_val = confusion_matrix(y_val, p_val.argmax(1), labels=list(range(len(class_names))))
plot_confusion(cm_test, "Test confusion matrix (32 images per class)")
plot_confusion(cm_val, "Validation confusion matrix (4,977 images)")
print("Test classification report")
print(classification_report(y_test, p_test.argmax(1), target_names=class_names, digits=3, zero_division=0))

layer_rows = []
for layer in final_model.layers:
    try:
        output_shape = [None if dim is None else int(dim) for dim in layer.output.shape]
    except Exception:
        output_shape = None
    layer_rows.append({
        "name": layer.name,
        "type": layer.__class__.__name__,
        "params": int(layer.count_params()),
        "output": output_shape,
    })

summary_buffer = []
final_model.summary(print_fn=lambda line: summary_buffer.append(line))

report = {
    "generated_at": datetime.now(timezone.utc).isoformat(),
    "smoke": SMOKE,
    "class_names": class_names,
    "image_size": IMG_SIZE,
    "counts": counts,
    "config": {
        "image_size": IMG_SIZE,
        "batch_size": BATCH,
        "seed": SEED,
        "optimizer": "Adam",
        "learning_rate": 0.001,
        "loss": "sparse categorical crossentropy",
        "early_stopping": "validation accuracy, patience 6, min delta 0.001, best weights restored",
        "reduce_lr": "validation loss, factor 0.5, patience 3, minimum 1e-6",
        "class_weight": {class_names[index]: CLASS_WEIGHT[index] for index in range(len(class_names))},
        "augmentation": [
            "horizontal flip",
            "rotation about ±11 degrees",
            "zoom ±8%",
            "translation ±8%",
            "contrast ±10%",
        ],
        "epoch_budget": {
            "base": epoch_budget(30),
            "second": epoch_budget(35),
            "transfer": epoch_budget(15),
            "complex": epoch_budget(40),
        },
        "selection_rule": (
            "Highest validation accuracy. Models within 1 percentage point are tied. "
            "Ties prefer a grayscale model trained from scratch, then the smaller parameter count."
        ),
    },
    "models": RESULTS,
    "final_model_key": chosen["key"],
    "final_model_name": chosen["name"],
    "confusion_matrix_test": cm_test.astype(int).tolist(),
    "confusion_matrix_validation": cm_val.astype(int).tolist(),
    "final_layers": layer_rows,
    "final_summary": "\n".join(summary_buffer),
}
(MODELS / "report.json").write_text(json.dumps(report, indent=2))
(MODELS / "class_names.json").write_text(json.dumps(class_names))
print("Wrote models/report.json and models/final_model.keras")
release(final_model)
''',
    )

    md(
        nb,
        "This cell is completed from the training metrics after the run, so the commentary matches the measured results.",
        insight="obs_cm",
    )

    md(nb, "## Conclusion")

    md(
        nb,
        "This cell is completed from the training metrics after the run, so the commentary matches the measured results.",
        insight="conclusion",
    )

    path = OUT
    nbformat.write(nb, path)
    print("Wrote", path)


if __name__ == "__main__":
    build()
