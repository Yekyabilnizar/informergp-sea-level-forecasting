#!/usr/bin/env bash
# Iteration 3 pipeline (resumable: every stage skips work that is already saved).
#   1. validation-only tuning of InformerGP (gated internal AR path), same grid as LSTM
#   2. refit on train+validation, 10 seeds, one test evaluation per seed
#      (LSTM forecasts are reused from results/final_lstm: same selected configuration)
#   3. loss curves and tables/figures
set -e
cd "$(dirname "$0")/.."
DATA=data/PasutTJP.xlsx; TUNE=results/iter3/tune.jsonl; FIN=results/final_iter3
commit() { git add -A results src && git commit -q -m "$1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01KuiksiWiZoXnREQb2y9nx7" && git -c push.negotiate=true push -q || true; }
n_done() { grep -c '"kind": "InformerGP"' "$TUNE" || true; }
while [ "$(n_done)" -lt 16 ]; do
  python src/tune.py $DATA InformerGP $TUNE 0 80 nll gated
  commit "Iteration 3 tuning: $(n_done)/16 InformerGP configurations"
done
mkdir -p $FIN
cp -n results/final_lstm/LSTM_seed* $FIN/ 2>/dev/null || true
[ -f $FIN/runs.jsonl ] || grep '"kind": "LSTM"' results/final_lstm/runs.jsonl > $FIN/runs.jsonl
python src/final.py $DATA $TUNE $FIN InformerGP,LSTM
python -c "import json;a=json.load(open('$FIN/selected_configs.json'))['LSTM'];b=json.load(open('results/final_lstm/selected_configs.json'))['LSTM'];assert all(a[k]==b[k] for k in ('L','time','target','lr','best_epoch')),'LSTM config changed'"
commit "Iteration 3 final runs: InformerGP and LSTM, 10 seeds"
python src/curves.py $DATA $FIN/selected_configs.json results/curves_iter3 InformerGP,LSTM
python src/analysis.py $DATA $FIN results/curves_iter3 results/analysis_iter3
commit "Iteration 3 analysis: tables and figures"
echo PIPELINE_DONE
