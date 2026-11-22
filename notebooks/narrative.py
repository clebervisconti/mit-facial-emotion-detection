"""Turn a finished training report into the observation and recommendation text.

The notebook trains first and writes models/report.json. This module is applied
afterward so every sentence uses the accuracies from that run.
"""


def pct(value):
    return f"{100 * value:.1f}%"


def points(value):
    return f"{100 * value:.1f} points"


def count(value):
    return f"{value:,}"


def params(value):
    if value >= 1_000_000:
        short = f"{value / 1_000_000:.2f} million"
    elif value >= 1_000:
        short = f"{value / 1_000:.1f} thousand"
    else:
        short = str(value)
    return f"{short} ({count(value)})"


def epochs_phrase(n):
    return "1 epoch" if n == 1 else f"{n} epochs"


def by_key(report):
    return {model["key"]: model for model in report["models"]}


def movement(series):
    if len(series) < 2:
        return "a single epoch"
    overall = series[-1] - series[0]
    late = series[-1] - series[max(0, len(series) - 4)]
    if overall > 0.03 and late > 0.01:
        return "still rising at the last logged epoch"
    if overall > 0.03 and late <= 0.005:
        return "up overall, then flat"
    if overall < -0.02:
        return "lower at the end than at the start"
    if abs(overall) <= 0.02:
        return "almost flat"
    return "uneven"


def fit_sentence(model):
    gap = model["train_accuracy_at_best"] - model["val_accuracy"]
    train = pct(model["train_accuracy_at_best"])
    val = pct(model["val_accuracy"])
    if gap > 0.08:
        relation = (
            f"a gap of {points(gap)}. The network is memorizing training faces faster "
            "than it is learning a rule that holds for a new face"
        )
    elif gap > 0.03:
        relation = (
            f"a gap of {points(gap)}. A gap of that size is ordinary once dropout and "
            "augmentation are in the model; the validation number is the one to trust"
        )
    elif gap < -0.01:
        relation = (
            f"validation {points(abs(gap))} ahead of training. Augmentation makes the "
            "training pass harder than the clean validation pass, so this is not a sign of a leak"
        )
    else:
        relation = "the two are close, so the fit is balanced rather than memorized"
    return (
        f"At the restored epoch, training accuracy is {train} and validation accuracy is {val}, {relation}."
    )


def trend_sentence(model):
    train_move = movement(model["history"]["accuracy"])
    val_move = movement(model["history"]["val_accuracy"])
    kept = model["best_epoch"]
    ran = model["epochs_ran"]
    if kept < ran:
        restore = (
            f" Early stopping restored epoch {kept} of {ran}. "
            "Later epochs did not improve validation accuracy, and those weights were discarded."
        )
    else:
        restore = f" The best validation epoch was the last one, epoch {kept} of {ran}."
    return (
        f"Training accuracy was {train_move}. Validation accuracy was {val_move}.{restore}"
    )


def class_sentence(model, split_name="test"):
    per_class = model["per_class"]
    strong = max(per_class, key=lambda label: per_class[label]["f1"])
    weak = min(per_class, key=lambda label: per_class[label]["f1"])
    return (
        f"On the {split_name} set the strongest class is {strong} "
        f"(F1 {pct(per_class[strong]['f1'])}, recall {pct(per_class[strong]['recall'])}) "
        f"and the weakest is {weak} "
        f"(F1 {pct(per_class[weak]['f1'])}, recall {pct(per_class[weak]['recall'])}). "
        "The test folder has 32 images per class, so one face moves accuracy by 0.8 points. "
        "Validation accuracy, on 4,977 images, is the number used to compare models."
    )


def header(model):
    return (
        f"**{model['name']}.** Validation accuracy {pct(model['val_accuracy'])}, "
        f"test accuracy {pct(model['test_accuracy'])}, macro F1 {pct(model['macro_f1'])}. "
        f"Trainable parameters {params(model['trainable_params'])}."
    )


def obs_base(report, models):
    model = models["base_cnn_gray"]
    return "\n\n".join([
        header(model),
        fit_sentence(model),
        trend_sentence(model),
        class_sentence(model),
        (
            "This network is the floor: two convolutional layers and a single dense layer. "
            "Beating chance by a wide margin on that floor means the 48×48 crop really does contain the expression. "
            "It is not, by itself, a model to put in front of a customer. The later networks have to clear this validation accuracy before they are candidates."
        ),
    ])


def obs_color(report, models):
    gray = models["base_cnn_gray"]
    rgb = models["base_cnn_rgb"]
    delta = gray["val_accuracy"] - rgb["val_accuracy"]
    if abs(delta) <= 0.01:
        verdict = (
            f"The two runs are within one point of each other "
            f"(grayscale {pct(gray['val_accuracy'])}, RGB {pct(rgb['val_accuracy'])}). "
            "Color mode is not the lever."
        )
    elif delta > 0:
        verdict = (
            f"Grayscale is ahead by {points(delta)} of validation accuracy "
            f"({pct(gray['val_accuracy'])} against {pct(rgb['val_accuracy'])} for RGB)."
        )
    else:
        verdict = (
            f"RGB is ahead by {points(-delta)} of validation accuracy "
            f"({pct(rgb['val_accuracy'])} against {pct(gray['val_accuracy'])} for grayscale). "
            "That is a real numerical lead, and it is still not evidence that the photographs contain color. "
            "The three channels are copies of one gray image, so the extra weights in the first layer are fitting a duplicate signal."
        )
    return "\n\n".join([
        header(rgb),
        fit_sentence(rgb),
        (
            f"**Which color mode did better?** {verdict} "
            "The hypothesis going in was that grayscale would match or beat RGB, because the files are single-channel and the RGB loader only repeats that channel. "
            "RGB is kept for the ImageNet backbones, which refuse a one-channel input. It is not kept because a face in this dataset has a color cue."
        ),
        (
            "The rest of the custom networks stay on grayscale. That is the representation the assignment specifies for the five-block model, and it is the representation the files actually have. "
            "A business consequence: the camera pipeline should convert the crop to gray before scoring. Sending a color frame into a model that was trained on three copies of gray only adds a place for a preprocessing bug."
        ),
    ])


def obs_second(report, models):
    model = models["second_cnn"]
    floor = models["base_cnn_gray"]
    lift = model["val_accuracy"] - floor["val_accuracy"]
    if lift > 0.01:
        comparison = f"It clears the grayscale floor by {points(lift)} of validation accuracy."
    elif lift < -0.01:
        comparison = (
            f"It lands {points(-lift)} below the simpler grayscale floor. "
            "Extra depth without a matching gain is a reason to stop adding layers of this shape, not a reason to deploy it."
        )
    else:
        comparison = "It is level with the grayscale floor. The extra block and the batch normalization did not buy a meaningful gain."
    satisfactory = (
        "A useful bar, stated before this run, was validation accuracy clearly above the 25% chance line, macro F1 in the same range, and no class the model essentially misses. "
    )
    weak = min(model["per_class"], key=lambda label: model["per_class"][label]["recall"])
    weak_recall = model["per_class"][weak]["recall"]
    if model["val_accuracy"] >= 0.70 and weak_recall >= 0.50:
        satisfactory += (
            f"This network clears the accuracy bar. The weakest test recall is {weak} at {pct(weak_recall)}. "
            "That is usable as a research result and not yet a reason for an assistant to act on a sad face without a second look."
        )
    elif model["val_accuracy"] >= 0.55:
        satisfactory += (
            f"This network is well above chance and short of a service target. The weakest test recall is {weak} at {pct(weak_recall)}. "
            "The likely reason is the one the mean faces showed: sad and neutral share a closed mouth and a quiet brow, and three convolutional blocks still blur that difference. "
            "It is also possible the validation set's surplus of happy faces inflates accuracy relative to macro F1, which is why both numbers are kept."
        )
    else:
        satisfactory += (
            "This is not a satisfactory model yet. The signal is real, because the floor beat chance, but the accuracy is too close to a coin flip among the harder classes to change how an assistant speaks."
        )
    return "\n\n".join([
        header(model),
        comparison,
        fit_sentence(model),
        trend_sentence(model),
        class_sentence(model),
        "**Did the custom models have a satisfactory performance?** " + satisfactory,
    ])


def obs_vgg(report, models):
    model = models["vgg16"]
    floor = models["base_cnn_gray"]
    delta = model["val_accuracy"] - floor["val_accuracy"]
    if delta > 0.01:
        against = f"Frozen VGG16 beats the grayscale floor by {points(delta)}."
    elif delta < -0.01:
        against = (
            f"Frozen VGG16 trails the two-layer grayscale floor by {points(-delta)}. "
            "A 14.7-million-parameter backbone, used as a frozen feature extractor, is less useful here than two convolutions trained on the faces themselves."
        )
    else:
        against = "Frozen VGG16 is level with the two-layer floor. The pretrained features are not adding a clear gain."
    train_move = movement(model["history"]["accuracy"])
    val_move = movement(model["history"]["val_accuracy"])
    if train_move == "still rising at the last logged epoch" and val_move == "still rising at the last logged epoch":
        reading = (
            "Both curves are still climbing at the last epoch, so this budget did not show the head memorizing after validation had stopped. "
            "The kept weights are that last epoch, which is also the best validation epoch. "
            "A longer run might add a little more. It would not close the gap to a two-layer network trained on these faces, because the representation itself is the limit."
        )
    elif train_move == "still rising at the last logged epoch" and val_move != "still rising at the last logged epoch":
        reading = (
            "Training keeps climbing after validation has leveled off, so the head is memorizing the 15,109 training faces from a representation that does not generalize. "
            "The weights that are kept are the restored best validation epoch, not the last epoch."
        )
    else:
        reading = (
            "The weights that are kept are the best validation epoch. "
            "A training curve that keeps rising after validation stalls would mean the head is memorizing the 15,109 training faces."
        )
    if val_move in ("up overall, then flat", "almost flat"):
        curve = (
            "That is a structural reason for a flat validation curve, on top of the domain gap between ImageNet photographs and a grayscale face."
        )
    else:
        curve = (
            "The curve can still rise a little, because the head is learning a linear readout of that one cell. "
            "A readout of one cell cannot recover the location the pooling threw away, which is why the accuracy stays behind a small network trained on these faces. "
            "The domain gap between ImageNet photographs and a grayscale face sits on top of that."
        )
    return "\n\n".join([
        header(model),
        against,
        fit_sentence(model),
        trend_sentence(model),
        (
            f"**Is training accuracy improving?** It is {train_move}. "
            f"**Is validation accuracy improving in the same way?** It is {val_move}. "
            + reading
        ),
        class_sentence(model),
        (
            "VGG16 at 48×48 ends in a 1×1 map. Global average pooling of a single cell is just that cell. "
            "The head never sees where in the face a feature fired, because the pooling stages have already thrown the location away. "
            + curve
        ),
    ])


def obs_resnet(report, models):
    model = models["resnet50v2"]
    vgg = models["vgg16"]
    delta = model["val_accuracy"] - vgg["val_accuracy"]
    if abs(delta) <= 0.01:
        versus = "It is level with VGG16."
    elif delta > 0:
        versus = f"It leads VGG16 by {points(delta)} of validation accuracy."
    else:
        versus = f"It trails VGG16 by {points(-delta)} of validation accuracy."
    return "\n\n".join([
        header(model),
        versus,
        fit_sentence(model),
        trend_sentence(model),
        class_sentence(model),
        (
            "ResNet50 v2 keeps a 2×2 map, so it has slightly more spatial information than VGG16's single cell, and it was given the correct scaling to [-1, 1]. "
            "The backbone is still frozen and was still trained on ordinary color photographs. "
            "Residual features of textures and object parts are a weak description of a raised brow. "
            "Building a different head on top of the same frozen vector would not repair that. The representation is the limit, not the 256-unit layer."
        ),
    ])


def obs_efficientnet(report, models):
    model = models["efficientnet_b0"]
    return "\n\n".join([
        header(model),
        fit_sentence(model),
        trend_sentence(model),
        class_sentence(model),
        (
            "EfficientNetB0 is the careful case in this section. Its public preprocessing function does nothing, because the network rescales internally. "
            "The saved model is given raw pixels on purpose. A second division by 255 would have made this backbone look broken for a reason that has nothing to do with faces. "
            "Read this result as a real test of the EfficientNet features, not as a preprocessing accident."
        ),
    ])


def obs_tl(report, models):
    transfer_keys = ["vgg16", "resnet50v2", "efficientnet_b0"]
    custom_keys = ["base_cnn_gray", "base_cnn_rgb", "second_cnn"]
    transfer = [models[key] for key in transfer_keys]
    custom = [models[key] for key in custom_keys]
    best_transfer = max(transfer, key=lambda model: model["val_accuracy"])
    best_custom = max(custom, key=lambda model: model["val_accuracy"])
    ranking = ", ".join(
        f"{model['name']} {pct(model['val_accuracy'])}"
        for model in sorted(transfer, key=lambda model: model["val_accuracy"], reverse=True)
    )
    delta = best_transfer["val_accuracy"] - best_custom["val_accuracy"]
    if delta > 0.01:
        compare = (
            f"The best frozen backbone, {best_transfer['name']}, leads the best custom network so far "
            f"({best_custom['name']}) by {points(delta)}. Pretrained features are earning a place, with the caveat that only the head was trained."
        )
    elif delta < -0.01:
        compare = (
            f"The best frozen backbone, {best_transfer['name']}, trails the best custom network so far "
            f"({best_custom['name']}) by {points(-delta)}. "
            "Filters trained on ImageNet are not a better description of these faces than filters trained on the faces."
        )
    else:
        compare = (
            f"The best frozen backbone ({best_transfer['name']}) and the best custom network so far ({best_custom['name']}) are within a point. "
            "Transfer learning is not buying accuracy."
        )
    satisfied = best_transfer["val_accuracy"] >= 0.75 and best_transfer["macro_f1"] >= 0.70
    if satisfied:
        satisfaction = (
            "The transfer result is strong enough to be a candidate. It is still not a reason to ignore the five-block grayscale network, "
            "which is the fair test of training every filter on this dataset."
        )
    else:
        satisfaction = (
            "This is not a satisfactory place to stop. The curves answer the assignment's question: training accuracy can move while validation does not follow it, "
            "and the absolute level is not something to ship as an emotion detector. "
            "The next cell trains a deeper grayscale network from scratch, which separates 'we needed ImageNet' from 'we needed filters that have seen these faces.'"
        )
    return "\n\n".join([
        f"**Transfer results, best validation accuracy first.** {ranking}.",
        compare,
        (
            "**Is RGB the thing holding them back?** It is a constraint, not the main explanation. "
            "The backbones cannot take one channel, so they receive three copies of the gray face. "
            "The color-mode experiment already showed that inventing those channels does not add expression signal for a network trained from scratch. "
            "The larger issue is domain. ImageNet features describe objects and textures. A 48×48 face has neither the resolution nor the color those filters expect, "
            "and VGG's map has already collapsed to one cell. Unfreezing the backbone would spend a great deal of compute to adapt filters that started in the wrong place. "
            "That is a reasonable follow-up. It is not required to see that the frozen features are the weak part."
        ),
        satisfaction,
    ])


def obs_complex(report, models):
    model = models["complex_cnn"]
    others = [item for item in report["models"] if item["key"] != "complex_cnn"]
    best_other = max(others, key=lambda item: item["val_accuracy"])
    delta = model["val_accuracy"] - best_other["val_accuracy"]
    if delta > 0.01:
        comparison = (
            f"It leads the previous best, {best_other['name']}, by {points(delta)} of validation accuracy. "
            "Training every filter on these grayscale faces beat a frozen ImageNet prior."
        )
    elif delta < -0.01:
        comparison = (
            f"It trails the previous best, {best_other['name']}, by {points(-delta)}. "
            "Depth alone did not win. The selection rule will follow the validation number rather than the hope that the deeper network must be better."
        )
    else:
        comparison = (
            f"It is within a point of the previous best, {best_other['name']}. "
            "If the tie band keeps this network, the reason will be the one-channel input and the smaller serving cost, not a large accuracy lead."
        )
    return "\n\n".join([
        header(model),
        comparison,
        fit_sentence(model),
        trend_sentence(model),
        class_sentence(model),
        (
            f"The network has {params(model['total_params'])} parameters, of which {params(model['trainable_params'])} are trained. "
            "That is in the range of a small transfer model, with the opposite training setup: nothing is frozen, and the input is one channel. "
            "Five pooling stages were avoided on purpose. After four pools the map is 3×3, and global average pooling mixes those three positions. "
            "A fifth pool would have thrown the last of the face's layout away, which is the failure mode already visible in VGG16."
        ),
    ])


def top_confusions(matrix, names, limit=3):
    pairs = []
    for row, true_name in enumerate(names):
        support = sum(matrix[row])
        for col, pred_name in enumerate(names):
            if row == col or support == 0:
                continue
            pairs.append((matrix[row][col] / support, matrix[row][col], true_name, pred_name, support))
    pairs.sort(reverse=True)
    return pairs[:limit]


def obs_cm(report, models):
    names = report["class_names"]
    chosen = models[report["final_model_key"]]
    val_pairs = top_confusions(report["confusion_matrix_validation"], names)
    test_pairs = top_confusions(report["confusion_matrix_test"], names)

    def phrase(pairs, kind):
        if not pairs:
            return f"The {kind} matrix has no off-diagonal mass."
        bits = []
        for share, raw, true_name, pred_name, support in pairs:
            bits.append(
                f"{pct(share)} of true {true_name} was called {pred_name} ({raw} of {support})"
            )
        return " ".join(bits) if False else "; ".join(bits) + "."

    return "\n\n".join([
        (
            f"**{chosen['name']}** is the model in both matrices. "
            f"Validation accuracy {pct(chosen['val_accuracy'])}, test accuracy {pct(chosen['test_accuracy'])}, "
            f"macro F1 {pct(chosen['macro_f1'])}."
        ),
        f"**Validation, which is large enough to read.** {phrase(val_pairs, 'validation')}",
        (
            f"**Test, which the assignment asks for and which is not large enough to rank errors.** {phrase(test_pairs, 'test')} "
            "With 32 images in a class, a handful of faces can reorder the off-diagonal. "
            "Use the test matrix to confirm that the same pairs collide. Use the validation matrix to estimate how often."
        ),
        (
            "The collision that matters for a product is sad with neutral, and the mean-face difference said it would be. "
            "Happy and surprise have positive cues: a lifted cheek, an open eye. Neutral is the absence of a cue, so a quiet sad face falls into it, and a blank face is sometimes called sad. "
            "An assistant can change tone on a high-margin happy or surprise. It should hand the turn to a person when the top two scores are sad and neutral."
        ),
    ])


def comparison_section(report, models):
    ordered = sorted(report["models"], key=lambda model: model["val_accuracy"], reverse=True)
    lines = ["| Model | Input | Trainable parameters | Validation accuracy | Test accuracy | Macro F1 |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for model in ordered:
        mark = "**" if model["key"] == report["final_model_key"] else ""
        lines.append(
            f"| {mark}{model['name']}{mark} | {model['color_mode']} | {count(model['trainable_params'])} | "
            f"{pct(model['val_accuracy'])} | {pct(model['test_accuracy'])} | {pct(model['macro_f1'])} |"
        )
    table = "\n".join(lines)
    best = ordered[0]
    custom = [model for model in report["models"] if model["family"] == "custom"]
    transfer = [model for model in report["models"] if model["family"] == "transfer"]
    best_custom = max(custom, key=lambda model: model["val_accuracy"])
    best_transfer = max(transfer, key=lambda model: model["val_accuracy"])
    prose = (
        f"Read validation accuracy first. {best['name']} leads that column"
        f"{'' if best['key'] == report['final_model_key'] else ', before the tie rule is applied'}. "
        f"The best network trained from scratch is {best_custom['name']} at {pct(best_custom['val_accuracy'])}. "
        f"The best frozen backbone is {best_transfer['name']} at {pct(best_transfer['val_accuracy'])}. "
        "Test accuracy is shown because the assignment asks for a test evaluation. It is not used to pick the winner: 128 images cannot settle a one-point argument. "
        "Macro F1 is the check against the happy-heavy validation folder. A model that wins accuracy and loses macro F1 by a wide margin would be choosing the common class, and it would not be proposed."
    )
    return table + "\n\n" + prose


def build_narrative(report):
    models = by_key(report)
    chosen = models[report["final_model_key"]]
    ordered = sorted(report["models"], key=lambda model: model["val_accuracy"], reverse=True)
    runner = next(model for model in ordered if model["key"] != chosen["key"])
    leader = ordered[0]["val_accuracy"]
    band = [model for model in report["models"] if leader - model["val_accuracy"] <= 0.01]
    margin = chosen["val_accuracy"] - runner["val_accuracy"]
    if len(band) > 1 and chosen["key"] != ordered[0]["key"]:
        others = ", ".join(model["name"] for model in band if model["key"] != chosen["key"])
        selection = (
            f"{chosen['name']} was inside a one-point validation band with {others}. "
            "The tie goes to a grayscale network trained on these faces: it matches the one channel in the files, and it is the model the camera path can run without an ImageNet preprocessing branch."
        )
    elif margin >= 0:
        selection = (
            f"{chosen['name']} leads the runner-up, {runner['name']}, by {points(margin)} of validation accuracy."
        )
    else:
        selection = (
            f"{chosen['name']} trails {runner['name']} by {points(-margin)} and is still the selected model under the published tie rule."
        )

    weak = min(chosen["per_class"], key=lambda label: chosen["per_class"][label]["f1"])
    strong = max(chosen["per_class"], key=lambda label: chosen["per_class"][label]["f1"])
    val_pairs = top_confusions(report["confusion_matrix_validation"], report["class_names"], limit=1)
    if val_pairs:
        share, raw, true_name, pred_name, support = val_pairs[0]
        collision = (
            f"The largest validation confusion is {true_name} predicted as {pred_name}: "
            f"{pct(share)} of that class, {raw} of {support}."
        )
    else:
        collision = "The validation matrix does not show a dominant off-diagonal pair."

    executive = "\n\n".join([
        (
            "The dataset is 20,214 grayscale faces at 48×48, in four classes. Training is nearly balanced apart from fewer surprise faces (3,173 of 15,109). "
            "Validation is happy-heavy (1,825 of 4,977). Test is balanced and tiny (32 per class). "
            "The expression signal is real: class-mean faces separate happy and surprise from a resting face, and every serious model lands far above the 25% chance line."
        ),
        (
            "The hard problem is not folder balance. Sad and neutral averages almost overlap, because neutral is the absence of an expression and a quiet sad face has little to show at 48 pixels. "
            f"{collision}"
        ),
        (
            "Color does not carry the label. Channels in the RGB loader are copies of the gray image. "
            f"The grayscale base reached {pct(models['base_cnn_gray']['val_accuracy'])} validation accuracy and the RGB twin reached {pct(models['base_cnn_rgb']['val_accuracy'])}. "
            "ImageNet backbones, which are forced to take that three-channel copy, did not justify themselves against filters trained on these faces. "
            f"Best frozen backbone: {max((models[key] for key in ('vgg16', 'resnet50v2', 'efficientnet_b0')), key=lambda model: model['val_accuracy'])['name']} "
            f"at {pct(max(models[key]['val_accuracy'] for key in ('vgg16', 'resnet50v2', 'efficientnet_b0')))}."
        ),
        selection,
        (
            f"**Final model specifications.** {chosen['name']}. {chosen['summary']} "
            f"Input {report['image_size']}×{report['image_size']} {chosen['color_mode']}, raw pixels from 0 to 255, preprocessing inside the saved file. "
            f"Total parameters {params(chosen['total_params'])}, trainable parameters {params(chosen['trainable_params'])}. "
            f"Optimizer Adam at learning rate {chosen['learning_rate']}, sparse categorical cross-entropy, balanced class weights, "
            "early stopping on validation accuracy with the best weights restored, and a learning rate that halves when validation loss stalls. "
            f"Restored epoch {chosen['best_epoch']} of {epochs_phrase(chosen['epochs_ran'])}. "
            f"Validation accuracy {pct(chosen['val_accuracy'])}, validation loss {chosen['val_loss']:.3f}, "
            f"test accuracy {pct(chosen['test_accuracy'])}, test loss {chosen['test_loss']:.3f}, macro F1 {pct(chosen['macro_f1'])}. "
            f"Strongest test class {strong} (F1 {pct(chosen['per_class'][strong]['f1'])}). "
            f"Weakest test class {weak} (F1 {pct(chosen['per_class'][weak]['f1'])}, recall {pct(chosen['per_class'][weak]['recall'])})."
        ),
    ])

    problem = "\n\n".join([
        (
            "**Problem.** A customer-facing system that only hears the words misses the channel the brief is about. "
            "The task is to classify one cropped face as happy, sad, surprise, or neutral, well enough that an assistant can change its tone, and to know when the score should not be acted on. "
            "The brief also names mental-health screening. A four-class model on a 48×48 frame is not a screening instrument, and the recommendation below refuses that use."
        ),
        (
            "**Why this design.** The cue is spatial, so the model is a convolutional network rather than a flat network on a vector of pixels. "
            "The files have one channel, so the proposed network reads grayscale; the RGB experiment is what justifies that, not habit. "
            f"The depth is the five-block network when that network wins the selection rule, and whatever won it in this run is {chosen['name']}: {chosen['summary']} "
            "Transfer backbones were given a correct, architecture-specific preprocessing path and a real training budget. "
            "They are not the proposal when a network trained on these faces matches or beats them, because a frozen ImageNet prior is the wrong inductive bias for a 48×48 expression and it is a heavier thing to serve."
        ),
        (
            "**Effect on the business.** Where the margin between the top two emotions is wide, an assistant can answer a clearly pleased or clearly startled person in kind, without waiting for a sentence that may never name the feeling. "
            "Where the top two are sad and neutral, the system should hand the moment to a person. "
            "That handoff is the product, not a footnote. It is also the difference between a useful tone control and a confident misread of a resting face. "
            "The same model does not diagnose a mood disorder, score an employee, or decide whether a student is paying attention."
        ),
    ])

    recommendations = "\n\n".join([
        (
            "**Implementation.**\n"
            "- Detect the face first, crop it, and only then score it. The training images are already crops. A frame of a room will be classified as an emotion if it is resized onto the 48×48 input.\n"
            "- Convert the crop to the selected model's channel count. Preprocessing stays inside the `.keras` file, which is what the studio serves, so a second rescaling script cannot drift.\n"
            "- Act on happy or surprise only when the top score is at least 0.45 and leads the runner-up by at least 0.12. Otherwise show the scores and leave the response to a person. The studio implements that rule.\n"
            "- Log the class, the margin, and whether a face was found. Review a sample of low-margin cases every week with someone who did not build the model.\n"
            "- Do not retrain on the model's own predictions. That loop will bake the sad/neutral collision into the next weights."
        ),
        (
            "**What stakeholders should do.**\n"
            "- Product: write the deferral into the assistant. Tone may change on a clear smile or a clear startle. A low-margin 'sad' may not open a clinical script, a refund policy, or a disciplinary note.\n"
            "- Data: before a percentage is written into a contract, replace the 32-image test folder with a few hundred images per class, labeled by two people, drawn from the real camera path rather than from the training distribution.\n"
            "- Support leads: show the score to the agent as a hint. Do not show it to the customer as a fact about them.\n"
            "- Legal and trust: emotion recognition is restricted. Article 5 of the EU AI Act prohibits inferring emotions in the workplace and in education, with narrow medical and safety exceptions. This model is not a medical device and is not a workplace monitor."
        ),
        (
            "**Benefits and costs.** The benefit is a faster, more natural turn in a virtual assistant, limited to the expressions the model can actually separate. "
            "Training cost is a laptop session, not a GPU cluster. The cost that matters is labeling, a second review of the errors, and the governance to refuse a surveillance use. "
            f"Serving cost is low if the chosen network stays a grayscale convolutional model: {chosen['name']} has {params(chosen['trainable_params'])} trainable parameters and reads a 48×48 crop."
        ),
        (
            f"**Risks.** {collision} "
            "A stakeholder who remembers only the headline accuracy will over-trust the weak class. "
            "The test set cannot support a service level. Softmax scores are not calibrated probabilities. "
            "The training faces are tight, posed crops; a phone camera in a kitchen is a different distribution, and accuracy will drop until that distribution is in the validation set. "
            "Grayscale hides some skin-tone signal and does not remove bias by age, pose, or the way an expression was posed for the camera. "
            "The largest organizational risk is reuse: a demo built for an assistant is easy to point at employees. That reuse should be declined."
        ),
        (
            "**Further analysis.**\n"
            "- Double-label a larger test set and publish the agreement between the two labelers. Some of the sad/neutral errors may be labels the two humans would also split.\n"
            "- Calibrate the scores on the validation set (temperature scaling) before a threshold is treated as a probability.\n"
            "- Test on short video clips. A blink in a single frame looks like surprise.\n"
            "- If the product needs anger, fear, or disgust, collect those labels. Do not stretch these four classes to cover them.\n"
            "- Run a fairness check by age and by how frontal the face is.\n"
            "- Only after the architecture is fixed, try label smoothing and a smaller learning rate. They were kept out of this comparison so the architecture result stays readable.\n"
            "- A later experiment can unfreeze the last block of the best backbone. It is worth doing as a research note. It is not required to make the deployment decision above."
        ),
    ])

    refined = "\n\n".join([
        (
            "The meaningful facts in the data are these. The photographs are 48×48 and grayscale, so a model that expects a 224×224 color scene is being asked a question the files cannot answer. "
            "Happy and surprise have a visible cue. Neutral is defined as the lack of one, and sad often looks like that lack. "
            "Training balance is mild and is handled with class weights. Validation balance is not mild, which is why macro F1 sits next to accuracy. "
            "The test split is a formality until it is larger."
        ),
        (
            "Those facts are what the business can use. An assistant should respond to the cues that survive the average face, and it should refuse to narrate the difference the average face does not contain. "
            "The 55% figure in the brief is a reason to take the face seriously as a channel. It is not a measurement of this model."
        ),
    ])

    proposal = "\n\n".join([
        (
            f"Adopt **{chosen['name']}**. {selection} "
            f"Validation accuracy {pct(chosen['val_accuracy'])} on 4,977 images, test accuracy {pct(chosen['test_accuracy'])} on 128 images, macro F1 {pct(chosen['macro_f1'])}."
        ),
        (
            f"Why this one. {chosen['summary']} "
            "It was compared under a shared protocol: Adam at 0.001, the same augmentation, the same class weights, the same early-stopping rule, and preprocessing that matches the architecture rather than a single shared rescale. "
            "The web app serves this file, and it can load the other saved networks when someone wants to see that the choice was not just the last model in the notebook."
        ),
        (
            "What adoption means in practice. A face detector crops the person, the crop is resized to 48×48 in the model's channel layout, and the softmax is shown with a deferral when sad and neutral are close. "
            "No workflow treats the score as a diagnosis, a performance review, or a classroom signal. "
            "The next money spent should go to a larger, doubly labeled test set from the real camera, not to a wider backbone."
        ),
    ])

    conclusion = "\n\n".join([
        "### Executive summary",
        executive,
        "### Problem and solution summary",
        problem,
        "### Recommendations for implementation",
        recommendations,
        "### Refined insights",
        refined,
        "### Comparison of various techniques and their relative performance",
        comparison_section(report, models),
        "### Proposal for the final solution design",
        proposal,
    ])

    return {
        "obs_base": obs_base(report, models),
        "obs_color": obs_color(report, models),
        "obs_second": obs_second(report, models),
        "obs_vgg": obs_vgg(report, models),
        "obs_resnet": obs_resnet(report, models),
        "obs_efficientnet": obs_efficientnet(report, models),
        "obs_tl": obs_tl(report, models),
        "obs_complex": obs_complex(report, models),
        "obs_cm": obs_cm(report, models),
        "conclusion": conclusion,
        "executive_summary": executive,
        "problem_solution": problem,
        "recommendations": recommendations,
    }
