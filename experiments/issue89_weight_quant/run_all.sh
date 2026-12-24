#!/bin/bash
set -e
ROOT=/data/experiments/issue89_weight_quant
cd "$ROOT"
source /data/kernvane-env/bin/activate
export LD_LIBRARY_PATH=/opt/maca/lib:/opt/maca/ompi/lib:/opt/maca/ucx/lib:/opt/mxdriver/lib:${LD_LIBRARY_PATH:-}
export PYTHONPATH="$ROOT/src"
export PYTHONHASHSEED=1234
mkdir -p logs figures results/reproduction results/extended results/ablation

echo "== unit tests =="
python -m unittest discover -s tests -v 2>&1 | tee logs/unittest.log

echo "== model health =="
python src/run_experiment.py --stage model_health --threads 16 2>&1 | tee logs/model_health.log

echo "== benchmark =="
python src/run_experiment.py --stage benchmark --threads 16 2>&1 | tee logs/benchmark.log

echo "== reproduction (1A) =="
python src/run_experiment.py --stage reproduction --threads 16 2>&1 | tee logs/reproduction.log

echo "== extended (1B, resumable) =="
python src/run_experiment.py --stage extended --threads 16 2>&1 | tee logs/extended_run.log

echo "== group-size ablation =="
python src/run_experiment.py --stage ablation --threads 16 2>&1 | tee logs/ablation_run.log

echo "== analysis =="
python src/analyze.py --stage all 2>&1 | tee logs/analyze_all.log

echo "== figures (isolated matplotlib) =="
MPLBACKEND=Agg PYTHONPATH="$ROOT/.pydeps:$ROOT/src" \
  /opt/conda/bin/python3 src/plot_results.py 2>&1 | tee logs/plot_results.log

echo "DONE"
