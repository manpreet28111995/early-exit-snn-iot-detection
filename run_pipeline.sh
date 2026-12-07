#!/bin/bash
# End-to-end pipeline (CPU, about 2 cores). Usage: bash run_pipeline.sh <extracted_nbaiot_root> [cic_dir]
# <extracted_nbaiot_root> must contain one folder per device with benign_traffic.csv, gafgyt/*.csv, mirai/*.csv.
# cic_dir defaults to ./data_cic (Hugging Face mirror siyam21/CIC-IoT-2023, with the random/ parquet files).
# Each stage is resumable: finished jobs are skipped.
set -e
NBAIOT=${1:?path to extracted N-BaIoT folder}
[ -n "$2" ] && export CIC_DIR="$2"
cd "$(dirname "$0")/code"

python data_prep.py "$NBAIOT" ../data           # block sample, per-file audit, row hashes
python e0_audit.py                              # duplicate and cross-device audit (E0)
python test_units.py                            # 5 unit tests

bash run_all.sh 0 & bash run_all.sh 1 & wait    # E1 protocol study, E2 main comparison, E4 ablation
python analysis_exit.py ../cache 'tag-main*.npz' ../results/exit_main   # E3 calibrated early exit
python analysis_tables.py                       # summaries, Wilcoxon + Holm, per-device tables

python run_robust.py 0 2 & python run_robust.py 1 2 & wait             # E5 robustness
python run_e7.py 0 2 & python run_e7.py 1 2 & wait                     # E7 second dataset
cp ../cache_e7/clean_info.json ../results/e7_clean_info.json
python analysis_exit.py ../cache_e7 'e7_v-snn_ps16*.npz' ../results/exit_e7
python e6_latency.py                            # E6 software latency

python make_tables.py                           # results/tables/*.tex and results/numbers.json
for f in figs/fig_*.py; do python "$f"; done    # figures/ (PNG 600 dpi + PDF)
python figs/fig_perdevice.py macro_f1_11
