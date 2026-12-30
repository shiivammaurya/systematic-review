[README.md](https://github.com/user-attachments/files/36997688/README.md)
# Continual learning for network intrusion detection: code and results

Code, notebooks and result files for the paper "Continual Learning for Network Intrusion Detection: Review and Experimental Comparison of Replay, Regularization, Distillation and Expansion" (Shivam, Navjot Kaur, Geetika Sharma).

## What is here

| Folder | Content |
|---|---|
| `code/` | `cl_engine.py` (NumPy models and all strategies), `runner.py` (stages, jobs, paired statistics), `budget.py` (budget-aware test), `data_kaggle.py` (data preparation), `rev.py` (diagnostics, timing, deeper networks, preprocessing check) |
| `notebooks/` | Kaggle notebooks in the order they were run (see below) |
| `results/` | All raw result files (one JSON per part) and the text reports that the paper's numbers come from |
| `confusion_matrices/` | Confusion matrices after the last stage for fine-tuning and replay (m = 200), network and linear model, on the three datasets |
| `supplementary/` | `per_class_per_stage_precision_recall_f1.csv` and `macro_f1_after_each_stage.csv`, computed from the JSON files |

## Experiments

Datasets: NSL-KDD (5 classes, 4 stages), CICIoT2023 (34 classes, 5 stages, at most 5,000 flows per class) and Edge-IIoTset (15 classes, 5 stages). Models: a one-hidden-layer network (NN, 64 ReLU units, Adam 1e-3) and a softmax logistic regression (LR), both in NumPy. Ten seeds; each seed draws its own stratified 70/30 split with 10% of each training class held out for validation. All strength and width choices are made on the validation split.

Strategies: fine-tuning, EWC, LwF, expansion, replay (m = 50, 200, 1000), DER-style replay, Synaptic Intelligence (SI), an iCaRL-style method, full retraining and class-balanced retraining, and matched-sample fine-tuning.

| Notebook | Produces |
|---|---|
| `CL_NIDS_Complete_Experiment_Kaggle_LwF.ipynb`, `..._LwF_Expand.ipynb` | the whole first experiment on NSL-KDD and CICIoT2023 (the second notebook adds expansion) |
| `CL_NIDS_Revision_Experiments_Kaggle.ipynb` | revision experiments (Parts E and F): Edge-IIoTset and the diagnostics, timing, deeper-network and preprocessing checks |
| `CL_NIDS_Revision_Round2_Kaggle.ipynb` | SI, iCaRL-style, and the budget-aware test on Edge-IIoTset |

Result files: `results_<dataset>.json` (main), `results_lwf_*`, `results_expand_*`, `results_si_*`, `results_icarl_*`, `results_budget_*`, `results_rev_diag_*`, `results_rev_timing_*`, `results_rev_deep_*`, `results_rev_prepro_*`. Reports: `results_report.txt` (first round), `results_report_rev.txt` (revision) and `results_report_round2.txt` (SI, iCaRL-style, budget test on Edge-IIoTset).

In the main JSON files the structure is `model -> strategy -> list over seeds`. Each entry holds `full`, a list over stages of per-class `{p, r, f1}` for the classes seen so far, plus samples processed, memory and validation scores.

## Supplementary tables

* `per_class_per_stage_precision_recall_f1.csv`: precision, recall and F1 per class after every stage, for every strategy and setting, averaged over the seeds in which the class was seen. Class names follow the stage order in `code/runner.py`.
* `macro_f1_after_each_stage.csv`: macro-F1 over the classes seen so far after each stage, mean and standard deviation over ten seeds.

## Not included

The paper's search-record spreadsheets are not part of this repository. CNN/GRU experiments are not part of the paper and are not included.

## Data

NSL-KDD, CICIoT2023 and Edge-IIoTset must be downloaded from their original sources (Edge-IIoTset: Ferrag et al., IEEE Access, 2022). The data are not redistributed here.
