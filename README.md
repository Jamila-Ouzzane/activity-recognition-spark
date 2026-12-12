# Activity Recognition from Wearable IoT Sensors with Spark

An end-to-end Big Data pipeline that recognises **what a person is doing** (walking, jogging, upstairs, downstairs, sitting, standing) from smartphone accelerometer data (**WISDM v1.1**, 36 users, about 1.1 M readings). It covers batch processing, classical ML, distributed deep learning and a streaming speed layer.

Notebook: [`Assignment2_ActivityRecognition.ipynb`](Assignment2_ActivityRecognition.ipynb)

```
raw .txt ─► BRONZE + QUARANTINE ─► SILVER ──────────────► GOLD ────────────────► MLlib classifiers ─► SPEED LAYER
            data-quality gate      de-duplicated,          4-s windows (2-s slide)                      Structured Streaming,
                                   sessionised,            16 features + raw sequences                  watermark, live predictions
                                   partitioned by user          └─► 1-D CNN (HARNet) with PyTorch DDP via Spark TorchDistributor
```

## What is in it

- **Ingestion with a quality gate:** 1,098,209 records → 1,085,363 in Bronze and 12,846 in quarantine, each with a rejection reason.
- **Silver:** 54k duplicates removed deterministically, 436 activity sessions found with window functions, data partitioned by `user_id`.
- **Gold:** 24,061 overlapping 4-second windows, with 16 aggregate features and 64×3 raw sequences.
- **Evaluation split by user:** validation and test users never appear in training, so overlapping windows don't leak into the test set.
- **Distributed deep learning:** HARNet trained on 2 workers with DDP (speedup 1.38, efficiency 0.69).
- **Speed layer:** a stream simulator with per-device clocks and late data, a 10-second watermark, scoring in `foreachBatch` and Spark SQL serving views.

## Results (6 test users, 4,800 windows)

| Model | Accuracy | Macro F1 |
|---|---|---|
| MLlib Random Forest (16 features) | 0.823 | 0.809 |
| **HARNet 1-D CNN (raw sequences, DDP)** | **0.877** | **0.876** |
| Live streaming (Random Forest, 20 micro-batches) | 0.819 | n/a |

The CNN is much better on the hard classes: recall for *Upstairs* goes from 0.40 to 0.65 and for *Downstairs* from 0.41 to 0.83.

## Repository layout

```
Assignment2_ActivityRecognition.ipynb
data/WISDM/readme.txt          dataset description (the raw file is downloaded by the notebook)
assignment2_outputs/
  metrics.json                 all measured results
  models/mllib_best/           Spark ML pipeline (Random Forest)
  models/harnet.pt             trained CNN weights
```

The Bronze, Silver, Gold, shards and stream folders are not committed. The notebook rebuilds them.

## How to run

Requirements: Java 17, Python 3.10+, then:

```bash
pip install "pyspark>=3.5" pandas pyarrow matplotlib torch
```

Run the notebook from top to bottom. It downloads the WISDM raw file into `data/WISDM/` on the first run. On Windows, it writes a small `win_fix/sitecustomize.py` patch so that `TorchDistributor` runs, and Spark needs `HADOOP_HOME` with `winutils.exe`.

Tested with Spark 4.2 and PyTorch 2.11 (CPU).

## Team

Jamila Ouzzane · Ayoub Moutik (Advanced Big Data course)

## Data

[WISDM Activity Prediction dataset v1.1](https://www.cis.fordham.edu/wisdm/dataset.php), Fordham University. J. R. Kwapisz, G. M. Weiss, S. A. Moore, "Activity Recognition using Cell Phone Accelerometers", SIGKDD Explorations 12(2), 2010.
