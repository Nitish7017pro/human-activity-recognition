"""
Human Activity Recognition from Smartphone Sensor Data
--------------------------------------------------------
Trains a classifier to recognize human activities (walking, sitting,
standing, laying, walking upstairs/downstairs) from accelerometer and
gyroscope sensor readings.

Dataset: UCI HAR Dataset (Human Activity Recognition Using Smartphones)
Source: https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones

WHY THIS PROJECT:
This dataset is built from real embedded sensor signals (the same kind of
accelerometer/gyroscope data you'd read off a microcontroller), which makes
it a genuine, relevant stepping stone from embedded systems into applied ML
and edge AI -- not a toy/unrelated dataset.

HOW TO RUN:
1. pip install pandas numpy scikit-learn matplotlib --break-system-packages
   (drop --break-system-packages if you're in a virtual environment)

2. Download and unzip the dataset:
   https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip
   Unzip it so you have a folder named "UCI HAR Dataset" in the same
   directory as this script.

3. Run: python train_activity_classifier.py

4. Note your test accuracy printed at the end -- you'll want that number
   for your resume bullet.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

DATA_DIR = "UCI HAR Dataset"


def load_dataset():
    """Load the pre-extracted feature vectors and activity labels."""
    if not os.path.isdir(DATA_DIR):
        raise FileNotFoundError(
            f"Couldn't find '{DATA_DIR}' folder. Download and unzip the "
            f"dataset first -- see the instructions at the top of this file."
        )

    # Feature names (561 signal-processing features per sample window)
    features = pd.read_csv(
        os.path.join(DATA_DIR, "features.txt"),
        sep=r"\s+", header=None, names=["idx", "feature"]
    )
    feature_names = features["feature"].tolist()

    # Make feature names unique (the raw file has duplicates)
    seen = {}
    unique_names = []
    for name in feature_names:
        if name in seen:
            seen[name] += 1
            unique_names.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            unique_names.append(name)

    # Activity label names (WALKING, SITTING, etc.)
    activity_labels = pd.read_csv(
        os.path.join(DATA_DIR, "activity_labels.txt"),
        sep=r"\s+", header=None, names=["id", "activity"]
    )
    id_to_activity = dict(zip(activity_labels["id"], activity_labels["activity"]))

    # Training data
    X_train = pd.read_csv(
        os.path.join(DATA_DIR, "train", "X_train.txt"),
        sep=r"\s+", header=None, names=unique_names
    )
    y_train = pd.read_csv(
        os.path.join(DATA_DIR, "train", "y_train.txt"),
        sep=r"\s+", header=None, names=["activity_id"]
    )["activity_id"].map(id_to_activity)

    # Test data
    X_test = pd.read_csv(
        os.path.join(DATA_DIR, "test", "X_test.txt"),
        sep=r"\s+", header=None, names=unique_names
    )
    y_test = pd.read_csv(
        os.path.join(DATA_DIR, "test", "y_test.txt"),
        sep=r"\s+", header=None, names=["activity_id"]
    )["activity_id"].map(id_to_activity)

    return X_train, y_train, X_test, y_test


def main():
    print("Loading dataset...")
    X_train, y_train, X_test, y_test = load_dataset()
    print(f"Training samples: {len(X_train)}, Test samples: {len(X_test)}")
    print(f"Activities: {sorted(y_train.unique())}\n")

    print("Training Random Forest classifier...")
    clf = RandomForestClassifier(n_estimators=200, max_depth=20, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    print("Evaluating on test set...\n")
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"TEST ACCURACY: {acc * 100:.2f}%\n")
    print("Classification report:")
    print(classification_report(y_test, y_pred))

    # Feature importance -- which sensor signals mattered most
    importances = pd.Series(clf.feature_importances_, index=X_train.columns)
    top_features = importances.sort_values(ascending=False).head(10)
    print("Top 10 most important sensor features:")
    print(top_features)

    # Confusion matrix plot
    cm = confusion_matrix(y_test, y_pred, labels=sorted(y_test.unique()))
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    labels = sorted(y_test.unique())
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix (Accuracy: {acc*100:.1f}%)")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    print("\nSaved confusion_matrix.png -- a good visual for a portfolio/GitHub README.")


if __name__ == "__main__":
    main()
