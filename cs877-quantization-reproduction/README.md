# Reproducing "The Impact of 8- and 4-Bit Quantization on the Accuracy and Silicon Area Footprint of Tiny Neural Networks"

CS877 Artificial Intelligence and Machine Learning, NUST SEECS
Zukhruf Iftikhar (Reg. No. 581098)

**Paper:** Tumialis, Skierkowski, Przychodny, Obszarski. *Electronics* (MDPI), 14(1):14, 2025. doi:10.3390/electronics14010014

**Status: Partially reproduced, plus an extension.** 8-bit results are reproduced on all three tasks. 4-bit results are reproduced on NSL-KDD but not on CIFAR-10 or Speech Commands. The paper's ASIC silicon-area results were not attempted; model memory and MACs are reported instead. The extension shows that on NSL-KDD, 4-bit quantization keeps accuracy but loses the rare attack classes (macro-F1 −10 points), and that per-channel scales with a class-weighted loss prevent this.

## Reproduce every table and figure in the Deliverable 3 report

Run from the repository root. Python 3.10+ with `pandas` and `matplotlib`; no GPU or dataset download is needed, because the scripts read the raw per-run CSVs in `results/`.

```bash
pip install pandas matplotlib
python scripts/make_tables.py                 # writes tables/*.csv
python scripts/make_figures.py                # writes figures/fig*.png
```

| Report item | Command | Output file | Raw input in `results/` |
|---|---|---|---|
| Table 1 Reproduction, mean ± std | `python scripts/make_tables.py` | `tables/table1_reproduction.csv` | `results_nsl.csv`, `results_cifar_thrifty.csv`, `results_speech_res8n.csv` |
| Table 2 Paired changes | `python scripts/make_tables.py` | `tables/table1b_paired_changes.csv` | same as Table 1 |
| Table 3 Accuracy vs macro-F1 (5 seeds) | `python scripts/make_tables.py` | `tables/table3_acc_vs_macro_f1.csv` | `results_bit_sweep.csv` |
| Table 4 Bit sweep | `python scripts/make_tables.py` | `tables/table5_bit_sweep.csv` | `results_bit_sweep.csv` |
| Table 5 Imbalance baselines | `python scripts/make_tables.py` | `tables/table6_imbalance_methods.csv` | `results_baselines.csv`, `results_bit_sweep.csv` |
| Table 6 Cost | `python scripts/make_tables.py` | `tables/table2_cost.csv` | `results_cost_nsl.csv`, `results_cost_gpu_models.csv`; MAC formulas are in the script |
| Table 7 Training-recipe and scale sensitivity | `python scripts/make_tables.py` | `tables/table3_thrifty_improved.csv`, `tables/table4_speech_scale.csv` | `results_thrifty_improved_3seeds.csv`, `results_speech_res8n_4bit_5seeds.csv` |
| Table 8 Recall by class frequency | `python scripts/make_tables.py` | `tables/table7b_recall_by_frequency.csv` | `per_class_recall_by_bits.csv` |
| Table 10 Architecture sensitivity | `python scripts/make_tables.py` | `tables/table9_architecture.csv` | `results_cifar_plaincnn.csv`, `results_speech_plaincnn.csv` + Table 1 files |
| Table 9 Error analysis | `python scripts/make_tables.py` | `tables/table_error_analysis.csv` | `*_confusion.csv`, `per_class_recall_by_bits.csv` |
| Table 11 Test-protocol check | `python scripts/make_tables.py` | `tables/table8_test_protocol.csv` | `results_test_protocol.csv` |
| Fig. 1 Accuracy vs memory | `python scripts/make_figures.py` | `figures/fig1_accuracy_vs_memory.png` | Table 1 files |
| Fig. 2 Per-seed spread | `python scripts/make_figures.py` | `figures/fig2_seed_spread.png` | Table 1 files |
| Fig. 3 Bit sweep, mean ± std | `python scripts/make_figures.py` | `figures/fig3_bit_sweep.png` | `results_bit_sweep.csv` |
| Fig. 4 Per-class recall heatmap | `python scripts/make_figures.py` | `figures/fig4_per_class_recall.png` | `per_class_recall_by_bits.csv` |
| Fig. 5 Recall by class frequency | `python scripts/make_figures.py` | `figures/fig5_recall_by_frequency.png` | `per_class_recall_by_bits.csv` |

A script prints `MISSING …` and skips a table or figure if its input CSV is not present; it never fills in values. To re-create the raw CSVs themselves, run the notebooks listed below.

## What is reproduced

Quantization-aware training (QAT) and knowledge distillation (KD) of ~3k-parameter networks at 32-bit, 8-bit (weights and activations) and 4-bit weights with 8-bit activations, in PyTorch with simulated (fake) quantization and a straight-through estimator.

| Task | Model | Parameters |
|---|---|---|
| NSL-KDD intrusion detection (23 classes; 3,750 unseen-attack test rows removed) | 3×24 MLP | 2,663 |
| CIFAR-10 | ThriftyNet (38 filters, T = 9, h = 5) | 2,914 |
| Speech Commands, 12 classes | ResNet-8-Narrow (7 maps) | 2,805 |

## Main results (test accuracy %, mean ± std over seeds, QAT)

| Task | Paper median (32 / 8 / 4-bit) | Mine (32 / 8 / 4-bit) | Seeds |
|---|---|---|---|
| NSL-KDD | 83.4 / 80.5 / 81.5 | 85.3 ± 0.5 / 85.3 ± 0.1 / 85.3 ± 0.3 | 5 |
| CIFAR-10, ThriftyNet | 84.4 / 70.8 / 23.2 | 67.1 ± 1.3 / 66.9 ± 1.6 / 56.7 ± 1.3 | 3 |
| Speech, ResNet-8-Narrow | 83.2 / 84.8 / 84.5 | 84.8 ± 1.6 / 83.9 ± 0.5 / 72.3 ± 4.0 | 3 |

Paper values are the medians of 8 runs from its Figures 2–4 (its Tables 5–7 report the best run). Improved ThriftyNet training (augmentation, 100 epochs SGD with cosine schedule, warm start; per-channel scales at 4 bits), 3 seeds: 75.6 ± 0.4 / 75.0 ± 0.5 / 70.8 ± 1.6.

## Extension: accuracy hides what low-bit quantization breaks (NSL-KDD)

From 32 to 4 bits (plain loss, per-tensor scales, 5 seeds), accuracy goes from 85.6 ± 0.2 to 85.1 ± 0.5 while macro-F1 falls from 51.0 ± 1.4 to 41.4 ± 2.1. Classes with fewer than 100 training rows fall from 19.0% to 3.5% mean recall, and 91% of the missed rare-attack rows are labelled normal. A bit sweep (8, 6, 5, 4, 3 bits × plain or class-weighted loss × per-tensor or per-channel scales × 5 seeds = 110 runs) shows that a class-weighted loss (w_c ∝ 1/√n_c) with per-channel scales brings 4-bit macro-F1 back to 52.4 ± 1.8 with no accuracy cost, beating focal loss and random oversampling.

## Repository layout

| Folder | Contents |
|---|---|
| `notebooks/` | The Colab notebooks that were run, with their outputs |
| `logs/` | Text logs extracted from the notebook outputs, plus `result_files.log` with each result file's save time |
| `results/` | Raw results: one CSV per experiment, one row per run |
| `scripts/` | `make_tables.py`, `make_figures.py` (`extract_macro_f1_from_log.py` rebuilds an earlier 5-seed check from its log) |
| `tables/` | Tables written by `make_tables.py` |
| `figures/` | Figures written by `make_figures.py` (plus the earlier presentation figures) |

### Notebooks and what they produce

| Notebook (original Colab name) | Produces |
|---|---|
| `01_reproduction_mlp_plaincnn.ipynb` (Copy of Untitled2) | `results_nsl.csv`, first plain-CNN runs |
| `01b_nsl_macro_f1_rerun.ipynb` (Untitled2_clean) | plain-CNN runs, NSL-KDD macro-F1 for 32/8/4 bits (log → `results_macro_f1_plain_5seeds_from_log.csv`) |
| `02_thriftynet_reproduction.ipynb` (paper_models_colab_kaggle) | `results_cifar_thrifty.csv` |
| `03_resnet8narrow_and_thriftynet_improved.ipynb` (today_runs) | `results_speech_res8n.csv`, `results_thrifty_improved_v2.csv` |
| `04_thriftynet_improved_3seeds.ipynb` (gpu_29nov) | `results_thrifty_improved_3seeds.csv`, `results_speech_res8n_pc.csv` |
| `05_novelty_bit_sweep.ipynb` (novelty_cpu_1dec) | `results_bit_sweep.csv`, `per_class_recall_by_bits.csv` |
| `06_speech_5seeds_thriftynet_pertensor_latency.ipynb` (GPU) | `results_speech_res8n_4bit_5seeds.csv`, 4-bit per-tensor rows in `results_thrifty_improved_3seeds.csv`, `results_cost_gpu_models.csv` |
| `07_nsl_baselines_confusion_cost_testprotocol.ipynb` (CPU) | `results_baselines.csv`, `*_confusion.csv`, `results_cost_nsl.csv`, `results_test_protocol.csv` |
| `08_bit_sweep_rerun_backup.ipynb` (CPU, optional) | backup only: re-runs the 110-run bit sweep in 3 parallel parts if `results_bit_sweep.csv` is ever lost |

Some notebooks were re-run in later sessions, so their logs contain a few `NameError` / `FileNotFoundError` lines from cells run before their setup cell. The result lines come from the complete runs; `logs/result_files.log` lists when each result file was saved.

Note: `results_cifar_thrifty.csv` was rebuilt from the run's printed output (4 decimal places), because the Colab runtime reset before the file was downloaded. The original output is in that notebook's log.

## Settings the paper does not report (chosen here)

30 epochs, Adam (lr 1e-3), batch size 128, KD α = 0.5 and T = 4, ThriftyNet T = 9 and h = 5, per-tensor symmetric max-based weight scales, 8-bit activations in the 4-bit setting, NSL-KDD StandardScaler fit on the training split and an 80/20 train/validation split (random_state 0). The same settings are used for every run so that comparisons between precisions and methods are fair.

## How to run the experiments

Open a notebook in Google Colab and run all cells. CIFAR-10 and Speech Commands download automatically. NSL-KDD needs `KDDTrain.parquet` and `KDDTest.parquet` in `/content` or in Google Drive. ThriftyNet and ResNet-8-Narrow need a GPU runtime; the NSL-KDD notebooks run on CPU. Every notebook appends each finished run to Google Drive, so a disconnected run can be resumed by running all cells again.
