# Infrared gesture study, version 2

Version 2 sits beside the original study, which is unchanged. The original showed the real problem clearly. The edge model scored 99.5% on random frames but **66.8% on people it had never seen**, ranging from 41.8% to 81.7% across people. Version 2 tries four ideas aimed at that gap and tests every one of them the same way as the original: train on nine people, test on the tenth, and repeat for all ten.

Version 2 was written with help from an AI assistant (Claude).

> **Status: not yet run on the real dataset.** LeapGestRecog is hosted on Kaggle, which I couldn't reach from the environment where this was written. The code was checked end to end on a small synthetic dataset with the same folder layout. That only shows it runs; it says nothing about accuracy. The results table below is empty until the study is run on the real frames. No numbers are claimed until then.

## What changed, and why

| Change | Why it might help on unseen people |
|---|---|
| **Richer edge features**: the original 8×8-pixel patches (225 numbers) plus coarser 20×20-pixel patches (36 numbers) | Fine patches capture finger detail, which differs a lot between people. Coarse patches capture the overall hand outline, which should vary less from person to person. |
| **Training augmentation**: each training frame is also added shifted 2 pixels up, down, left and right, and 15% darker and brighter | People hold their hands in slightly different places, and infrared brightness changes with distance and skin. The model is shown that these differences don't change the gesture. Only training frames are augmented. Test frames are never changed. |
| **Three model types**: the original linear SVM (same settings), logistic regression, and gradient-boosted trees | Checks whether a non-linear model generalises better than a straight-line boundary. |
| **Five-frame vote** | Frames come from short recordings. A live controller can vote over the current frame and the four before it instead of trusting one frame. Only earlier frames are used, so this could run live. It is reported separately, so the single-frame scores stay comparable with the original. |
| **Worst person and spread reported** | The average hides people the model fails on. The worst-person accuracy is the number a real controller would have to live with. |

The experiments are added one at a time, so each row shows what that change alone added:

| Experiment | Pooled accuracy | Worst person | With 5-frame vote |
|---|---:|---:|---:|
| Original: edges + linear SVM | 66.8% (original run) | 41.8% | not yet run |
| Richer edges + linear SVM | not yet run | | |
| + augmentation | not yet run | | |
| + augmentation, logistic regression | not yet run | | |
| + augmentation, gradient boosting | not yet run | | |

The first row should reproduce the original 66.8%. If it doesn't, something differs between the two runs, and that has to be fixed before the other rows mean anything.

## Run it

Use the same environment and dataset folder as the original study:

```console
python v2/study_v2.py --data "path/to/leapGestRecog"
```

It reuses the original `find_frames` and duplicate checks, so both versions use the same 19,466 frames. Results go to `v2/results/summary.csv` (one row per experiment) and `v2/results/by_person.csv`. Augmentation multiplies the training rows by 7. On a 2,000-frame synthetic test, the whole study took about 3 minutes, so the full 19,466 frames will probably take 30 to 60 minutes on a laptop. Gradient boosting is the slowest step.
