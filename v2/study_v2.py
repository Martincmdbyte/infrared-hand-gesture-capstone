"""Infrared gesture study, version 2: can we do better on unseen people?

The original study (study.py, unchanged) showed the real challenge: a linear
SVM on edge features scored 99.5% on random frames but only 66.8% on people
it had never seen. Version 2 keeps the same data checks and the same
leave-one-person-out test, and tries four ideas aimed at that gap:

1. Richer edge features: the original 8x8-pixel patches PLUS coarser
   20x20-pixel patches. Fine patches capture finger detail; coarse patches
   capture overall hand shape, which should vary less from person to person.
2. Training augmentation: each training frame is also added shifted by a
   few pixels and with brightness scaled up and down. Different people hold
   their hands in slightly different places and the infrared brightness
   varies, so the model should learn not to rely on either.
3. Three model types, compared fairly: the original linear SVM, logistic
   regression, and a gradient-boosted tree model.
4. Smoothing over time: frames come from short recordings. A live
   controller can take a vote over the last few frames instead of trusting a
   single frame. This is measured separately, so the single-frame scores stay
   comparable with the original.

Everything is tested the same way as the original: train on nine people,
test on the tenth, repeat for all ten. No model ever sees the test person.

Run it from the repository folder:
    python v2/study_v2.py --data "path/to/leapGestRecog"
Results go to v2/results/.

Version 2 was written with help from an AI assistant (Claude).
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

# Reuse the original data loading and checks, so both versions see exactly
# the same 19,466 frames.
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from features import edge_features, prepare_hand, read_gray  # noqa: E402
from study import LABELS, find_frames, remove_duplicate_frames  # noqa: E402

SEED = 42
SHIFT_PIXELS = 2            # Augmentation: move the hand up to 2 pixels each way.
BRIGHTNESS_SCALES = (0.85, 1.15)  # Augmentation: 15% darker and 15% brighter copies.
VOTE_FRAMES = 5             # Smoothing: majority vote over 5 neighbouring frames.


# ---------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------


def coarse_edge_features(hand, patch=20):
    """Same idea as edge_features in features.py, but with bigger patches.

    A 40x40 hand split into 20x20 patches gives 4 patches x 9 directions = 36
    numbers that describe the rough outline of the hand.
    """
    dy, dx = np.gradient(hand)
    strength = np.hypot(dx, dy)
    angle = np.degrees(np.arctan2(dy, dx)) % 180
    direction = (angle / 20).astype(int).clip(0, 8)
    features = []
    for row in range(0, 40, patch):
        for col in range(0, 40, patch):
            directions = direction[row:row + patch, col:col + patch].ravel()
            weights = strength[row:row + patch, col:col + patch].ravel()
            histogram = np.bincount(directions, weights=weights, minlength=9)
            features.extend(histogram / (np.linalg.norm(histogram) + 1e-6))
    return np.array(features, dtype=np.float32)


def describe(hand):
    """Original 225 edge features + 36 coarse ones = 261 numbers per frame."""
    return np.concatenate([edge_features(hand), coarse_edge_features(hand)])


def shifted(hand, down, right):
    """Move the hand by whole pixels, filling the gap with black background."""
    moved = np.zeros_like(hand)
    height, width = hand.shape
    source_rows = slice(max(0, -down), height - max(0, down))
    source_cols = slice(max(0, -right), width - max(0, right))
    target_rows = slice(max(0, down), height - max(0, -down))
    target_cols = slice(max(0, right), width - max(0, -right))
    moved[target_rows, target_cols] = hand[source_rows, source_cols]
    return moved


def augmented_versions(hand):
    """The extra training copies made from one frame (not including the original)."""
    copies = []
    for down, right in ((SHIFT_PIXELS, 0), (-SHIFT_PIXELS, 0), (0, SHIFT_PIXELS), (0, -SHIFT_PIXELS)):
        copies.append(shifted(hand, down, right))
    for scale in BRIGHTNESS_SCALES:
        copies.append(np.clip(hand * scale, 0, 1))
    return copies


def load_everything(frames):
    """Read each frame once and keep what every experiment needs."""
    original = []   # The original 225 features, to reproduce the baseline.
    richer = []     # The 261 version 2 features.
    extra = []      # For each frame: an array of features for its augmented copies.
    labels, people, sequence, order = [], [], [], []
    for number, (path, person, label) in enumerate(frames):
        hand = prepare_hand(read_gray(path))
        original.append(edge_features(hand))
        richer.append(describe(hand))
        extra.append(np.array([describe(copy) for copy in augmented_versions(hand)]))
        labels.append(label)
        people.append(person)
        # Frame names look like frame_00_01_0057.png: the last number is the
        # position in the recording. Person + gesture identifies the recording.
        sequence.append(f"{person}_{label}")
        order.append(int(Path(path).stem.split("_")[-1]))
        if (number + 1) % 2000 == 0:
            print(f"  features for {number + 1:,} frames", flush=True)
    return {
        "original": np.array(original), "richer": np.array(richer), "extra": extra,
        "labels": np.array(labels), "people": np.array(people),
        "sequence": np.array(sequence), "order": np.array(order),
    }


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def make_model(name):
    if name == "Linear SVM":
        # Exactly the original model's settings.
        return LinearSVC(C=1.0, dual=False, tol=0.001, random_state=SEED, max_iter=5000)
    if name == "Logistic regression":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
    if name == "Gradient boosting":
        # Trees can combine features in non-linear ways that a linear model cannot.
        return HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, random_state=SEED)
    raise ValueError(name)


# (label shown in the results, which features, augment the training data?, model)
EXPERIMENTS = [
    ("Original: edges + linear SVM", "original", False, "Linear SVM"),
    ("Richer edges + linear SVM", "richer", False, "Linear SVM"),
    ("Richer edges + augmentation + linear SVM", "richer", True, "Linear SVM"),
    ("Richer edges + augmentation + logistic regression", "richer", True, "Logistic regression"),
    ("Richer edges + augmentation + gradient boosting", "richer", True, "Gradient boosting"),
]


def training_rows(data, feature_name, augment, rows):
    X = data[feature_name][rows]
    y = data["labels"][rows]
    if not augment:
        return X, y
    # Add every augmented copy of every training frame, with the same label.
    extra_X = [X]
    extra_y = [y]
    for row in rows:
        copies = data["extra"][row]
        extra_X.append(copies)
        extra_y.append(np.full(len(copies), data["labels"][row]))
    return np.vstack(extra_X), np.concatenate(extra_y)


# ---------------------------------------------------------------------------
# Smoothing over time
# ---------------------------------------------------------------------------


def vote_over_time(predictions, data, rows):
    """For each frame, take the most common prediction among it and the
    VOTE_FRAMES - 1 frames recorded just before it in the same recording.

    Only earlier frames are used, so a live controller could do the same.
    """
    smoothed = predictions.copy()
    by_sequence = {}
    for position, row in enumerate(rows):
        by_sequence.setdefault(data["sequence"][row], []).append(position)
    for positions in by_sequence.values():
        positions.sort(key=lambda p: data["order"][rows[p]])
        for index, position in enumerate(positions):
            window = positions[max(0, index - VOTE_FRAMES + 1):index + 1]
            votes = np.bincount(predictions[window], minlength=len(LABELS))
            smoothed[position] = int(np.argmax(votes))
    return smoothed


# ---------------------------------------------------------------------------
# Main study
# ---------------------------------------------------------------------------


def run(data, output):
    people = sorted(set(data["people"].tolist()))
    summary = []
    per_person = []
    for title, feature_name, augment, model_name in EXPERIMENTS:
        all_true, all_pred, all_voted = [], [], []
        accuracies = []
        for person in people:
            test_rows = np.flatnonzero(data["people"] == person)
            train_rows = np.flatnonzero(data["people"] != person)
            X_train, y_train = training_rows(data, feature_name, augment, train_rows)
            model = make_model(model_name)
            model.fit(X_train, y_train)
            predicted = model.predict(data[feature_name][test_rows])
            voted = vote_over_time(predicted, data, test_rows)
            truth = data["labels"][test_rows]
            accuracy = accuracy_score(truth, predicted)
            accuracies.append(accuracy)
            per_person.append({"experiment": title, "held_out_person": person, "frames": len(test_rows),
                               "accuracy": round(accuracy, 4),
                               "accuracy_with_vote": round(accuracy_score(truth, voted), 4)})
            all_true.append(truth)
            all_pred.append(predicted)
            all_voted.append(voted)
            print(f"{title} | person {person}: {accuracy:.1%}", flush=True)
        truth = np.concatenate(all_true)
        predicted = np.concatenate(all_pred)
        voted = np.concatenate(all_voted)
        summary.append({
            "experiment": title,
            "pooled_accuracy": round(accuracy_score(truth, predicted), 4),
            "pooled_macro_f1": round(f1_score(truth, predicted, average="macro"), 4),
            "worst_person_accuracy": round(min(accuracies), 4),
            "best_person_accuracy": round(max(accuracies), 4),
            "person_accuracy_std": round(float(np.std(accuracies)), 4),
            "pooled_accuracy_with_vote": round(accuracy_score(truth, voted), 4),
        })

    write_csv(output / "summary.csv", summary)
    write_csv(output / "by_person.csv", per_person)
    print()
    for row in summary:
        print(f"{row['experiment']:<52} {row['pooled_accuracy']:.1%}  "
              f"(worst person {row['worst_person_accuracy']:.1%}, "
              f"with {VOTE_FRAMES}-frame vote {row['pooled_accuracy_with_vote']:.1%})")


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=REPO / "data" / "leapGestRecog")
    parser.add_argument("--output", type=Path, default=REPO / "v2" / "results")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    frames = find_frames(args.data)
    frames, audit = remove_duplicate_frames(frames)
    print(f"{audit['retained_frames']:,} frames kept after the original duplicate checks.")
    data = load_everything(frames)
    run(data, args.output)


if __name__ == "__main__":
    main()
