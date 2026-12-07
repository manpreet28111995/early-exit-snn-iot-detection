# NeuroShield: calibrated early-exit spiking neural networks for IoT botnet detection

Code, raw results and figures accompanying the paper *Calibrated Early-Exit Spiking Neural Networks for IoT Botnet Detection with Leave-One-Device-Out Evaluation* (under review).

A leaky integrate-and-fire network (105-128-64-11) is trained with surrogate gradients and a per-step loss on the running-mean logits. A margin-based early exit stops inference once the decision is unlikely to change, with the threshold set by a split-conformal quantile of a disagreement score. Operations (first-layer MACs, spike-driven ACs) are counted explicitly and converted to a proxy energy with a sensitivity sweep. Evaluation uses random-row, block-disjoint and leave-one-device-out protocols on N-BaIoT, plus leave-one-attack-family-out on a CIC-IoT-2023 subsample.

> Energy values are a 45 nm operation-count proxy (E_MAC = 4.6 pJ, E_AC = 0.9 pJ). No hardware energy was measured.

## Headline results (leave-one-device-out, 9 devices, mean over 3 seeds; from `results/summary_main.csv`)
| Method | Macro-F1 (11 classes) | Binary macro-F1 | TPR@1%FPR | Benign recall |
|---|---|---|---|---|
| SNN, per-step loss, T=16 | 0.787 | 0.994 | 0.999 | 0.984 |
| SNN, final-step loss, T=16 | 0.789 | 0.994 | 0.999 | 0.986 |
| MLP (equal width) | 0.786 | 0.991 | 0.992 | 0.974 |
| LightGBM | 0.821 | 0.997 | 1.000 | 0.997 |
| Random forest | 0.834 | 0.997 | 1.000 | 0.990 |
| Benign-only autoencoder | n/a | 0.370 | 0.061 | 0.839 |

Other findings (all in the paper, including the negative ones):
- 87.4% of sampled rows have an identical feature vector on another device; random-row splits overstate 11-class macro-F1 by 0.057 to 0.072 relative to leave-one-device-out.
- The calibrated exit (epsilon = 1%) lowers proxy energy by 27.7% against the 16-step network, but a fixed 4-step network has equal or better macro-F1 at similar cost.
- The calibrated disagreement level is exceeded on 4 of 9 held-out devices and on unseen Mirai flows; it stays near nominal on the CIC-IoT-2023 subsample.
- No latency advantage in software on a CPU.

## Repository layout
| Path | Content |
|---|---|
| `code/` | `data_prep.py`, `load_check.py`, `jitter_artifact_check.py`, `e0_audit.py` (data and audit); `common.py`, `snn.py`, `baselines.py` (model, baselines, metrics); `run_experiments.py` + `run_all.sh` (E1 protocols, E2 main, E4 ablation), `run_robust.py` (E5), `run_e7.py` (second dataset), `e6_latency.py`; `analysis_exit.py`, `analysis_tables.py`, `make_tables.py`; `test_units.py`; `figs/` (one script per figure) |
| `results/` | `runs/` (315 per-run JSON), `runs_robust/` (16), `runs_e7/` (84); `runs_flat.csv`; `summary_*.csv`, `stats_main.csv` (Wilcoxon, Holm), `per_device_*.csv`; `exit_main_*.csv`, `exit_e7_*.csv` (early-exit analysis); `e0_audit.json`, `e6_latency.json`; `numbers.json` (all derived numbers); `tables/` (LaTeX result tables) |
| `logs/` | worker logs, data preparation log, unit test log |
| `figures/` | Figures 1 to 8 as PNG (600 dpi) and PDF |
| `data/e0_file_audit.csv` | per-file statistics from the audit (the only data file kept in the repository) |

## Setup
```bash
pip install -r requirements.txt          # Python 3.13, CPU only; versions listed there
```
Datasets are not redistributed.
1. **N-BaIoT** (Meidan et al., 2018): download from https://archive.ics.uci.edu/dataset/442 (DOI 10.24432/C5RC8J), unzip, and extract the `gafgyt_attacks.rar` and `mirai_attacks.rar` archive in each device folder (`unrar-cffi` or `unrar`). Expected layout: `<root>/<device>/benign_traffic.csv`, `<root>/<device>/gafgyt/*.csv`, `<root>/<device>/mirai/*.csv`. 89 CSV files, 7,062,606 rows, 115 columns. The UCI page text that we read did not state a licence.
2. **CIC-IoT-2023 mirror** (unofficial subsample, CC BY 4.0 per its card): 
   ```python
   from huggingface_hub import snapshot_download
   snapshot_download(repo_id="siyam21/CIC-IoT-2023", repo_type="dataset", local_dir="data_cic")
   ```
   `run_e7.py` reads `data_cic/random/train-00000-of-00001.parquet` and the matching test file (override the folder with `CIC_DIR`).

## Reproduce
```bash
bash run_pipeline.sh /path/to/N_BaIoT /path/to/data_cic
```
runs every stage in order (resumable). The stages are listed in the script; all random seeds are fixed in the code (main comparison 3 seeds; ablation, robustness and the protocol-study leave-one-device-out arm seed 0; second dataset 3 seeds). The full run uses about 1 GB of disk for logit caches (`cache/`, `cache_e7/`, git-ignored) and was executed on 2 CPU cores with 7 GB RAM and no GPU.

To regenerate only the result tables, numbers and figures from the stored results (no retraining):
```bash
cd code
python make_tables.py
for f in figs/fig_*.py; do python $f; done
python figs/fig_perdevice.py macro_f1_11
```
(`code/analysis_exit.py` additionally needs the logit caches; the CSVs it produced are included.)

What was verified: `make_tables.py` regenerates `results/numbers.json` and the result tables identically from `results/`, and `analysis_exit.py` reproduces `results/exit_main_*.csv` and `results/exit_e7_*.csv` exactly from the caches. The complete retraining was run in stages during the study but not re-executed as a single `run_pipeline.sh` call, and `run_pipeline.sh` itself has not been run end to end.

## Notes
- Figures use Liberation Serif as a metric-compatible substitute for Times New Roman.
- `LICENSE` (MIT) is a suggestion; replace it if the authors or institutions require another licence.
- Unit tests (`python code/test_units.py`) check the surrogate gradient, operation counts, running mean, the conformal guarantee under exchangeability, and the threshold edge case.

## Citation
Kaushik K., Anem M., Sripada N. K., Altayeb M., Gaur P., Rajput G. K. Calibrated Early-Exit Spiking Neural Networks for IoT Botnet Detection with Leave-One-Device-Out Evaluation. Under review, 2026 (citation to be updated after publication).
