# Human Activity Recognition — Sensor-Based ML Classifier

A real, from-scratch machine learning project: train a model to recognize
human activities (walking, sitting, standing, laying, walking up/down stairs)
from smartphone accelerometer and gyroscope readings.

This is a genuine bridge project — it uses real embedded sensor data (the
same kind you'd read off a microcontroller), so it legitimately connects
your embedded-systems background to applied ML / edge AI.

## Step 1 — Install dependencies

Open a terminal and run:

```bash
pip install pandas numpy scikit-learn matplotlib
```

(If you're on Mac/Linux and get a "system packages" error, add
`--break-system-packages` to the end of that command, or use a virtual
environment.)

## Step 2 — Download the dataset

Download this zip file:
https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip

Unzip it. You should end up with a folder called `UCI HAR Dataset` — place
it in the **same folder** as `train_activity_classifier.py`.

Your folder should look like:
```
your_project_folder/
├── train_activity_classifier.py
├── README.md
└── UCI HAR Dataset/
    ├── train/
    ├── test/
    ├── features.txt
    └── activity_labels.txt
```

## Step 3 — Run it

```bash
python train_activity_classifier.py
```

You'll see:
- Training progress
- **Test accuracy** (this dataset typically scores 90%+ with Random Forest — write down your exact number)
- A per-activity breakdown (precision/recall for each activity)
- Top 10 sensor features that mattered most for classification
- A `confusion_matrix.png` image saved in the folder — good for a GitHub README or portfolio

## Step 4 — What to do with the result

Once you have your real accuracy number, come back and tell me:
1. Your test accuracy %
2. Anything that surprised you (which activities got confused with each other, which features mattered most)

I'll turn this into a genuine, honest project bullet for your resume — something like:

> Built a Random Forest classifier in Python (scikit-learn) to recognize human
> activities from smartphone accelerometer/gyroscope sensor data, achieving
> [your %] test accuracy across 6 activity classes — applying sensor-driven
> ML foundational to edge AI deployment.

## Optional next step (if you want to go further)

Once this works, the natural next step toward "Edge AI" specifically is
shrinking this model to run on a microcontroller (e.g., using
**TensorFlow Lite Micro** or **Edge Impulse**) instead of just your laptop.
That's a bigger project, but it's the one that would make your resume
legitimately say "Edge AI" rather than just "applied ML." Ask me when
you're ready and I'll walk you through it.
