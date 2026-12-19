# HealthModel — training exercise

This repository is a training exercise from 2026. It contains simplified Python re-implementations of four published methods:

- three feature-selection algorithms: **McTwo**, **RIFS** and **TriVote**;
- the **HealthModel** pipeline: a model trained on healthy samples that predicts the expression of target genes from the expression of regulator genes, followed by a survival model for individual cancer types.

I wrote it to learn these methods before starting a separate project on transferring HealthModel from human to mouse. That project is in a private repository while the work is unpublished.

**What this repository is not.** It is not the official implementation of any of these methods, and several steps are simplified compared with the published versions. For the methods themselves, please refer to the original authors' papers and released code.

## Contents

| File | Purpose |
|---|---|
| `mctwo.py` | McTwo-style feature selection on a small built-in dataset |
| `RIFS.py` | RIFS-style feature selection on a colon cancer dataset |
| `TriVote.py` | TriVote-style feature selection on a small built-in dataset |
| `compare_all.py` | Runs the three methods side by side on local benchmark files |
| `HealthModel.py` | Model class and helpers imported by `step3_mouse_healthmodel.py` (`step2_train.py` keeps its own copy) |
| `step1_preprocess.py` | Human data: GTEx + TCGA preprocessing |
| `step2_train.py` | Human data: pre-train the model on GTEx, then train a survival model per TCGA cancer type |
| `step3_mouse_healthmodel.py` | An early test on one small mouse dataset |
| `datasets/` | Notes on the expected folder layout, and the output of one small mouse run |

No expression data, benchmark data, trained weights or processed arrays are included.

## Running it

Python 3 with the packages in `requirements.txt` (`pip install -r requirements.txt`). Run the scripts from the repository root.

```
python mctwo.py                   # no extra data needed
python TriVote.py                 # no extra data needed
python RIFS.py                    # downloads the Colon dataset from OpenML
python compare_all.py             # needs benchmark files in datasets/benchmark/human/
python step1_preprocess.py        # needs GTEx + TCGA files in datasets/human/raw/
python step2_train.py             # needs the output of step 1
python step3_mouse_healthmodel.py # needs GSE99791 in datasets/mouse/raw/train/
```

`datasets/README.txt` describes where each input file goes.

## What was run

The only output kept here is `datasets/mouse/output/mouse_results.json`, from one run of `step3_mouse_healthmodel.py` on GSE99791 (36 samples, 3,000 genes, 200 regulators, 50 epochs). It shows that the pipeline runs end to end on mouse data. It is not a performance result: the dataset is small, and in this simplified version the prediction targets include the regulator genes themselves.
