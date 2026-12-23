#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"/../..
D="$1"
K="$2"
bash experiments/ascend_power/pack.sh "$K"
mkdir -p "$K/data" "$K/experiments/ascend_bank"
cp src/python/ascend_bank.py "$K/src/python/"
cp experiments/ascend_bank/{trial,subtract,revisit}.py "$K/experiments/ascend_bank/"
python - "$D" "$K" <<'PY'
from pathlib import Path
import json, shutil, sys
d,k=map(Path,sys.argv[1:])
base=d/'kit/data'
meta=json.loads((base/'inputs.json').read_text())
names=['first','tail12','tail16','eda23']
shutil.copyfile(base/'rank.npz',k/'data/rank.npz')
for channel in ('tail12','tail16'):
    shutil.copyfile(d/'rank'/(channel+'.npz'),k/'data'/('peaks-'+channel+'.npz'))
for name in names:
    shutil.copyfile(base/(name+'.npz'), k/'data'/(name+'.npz'))
(k/'data/inputs.json').write_text(json.dumps({n:meta[n] for n in names},indent=2)+'\n')
PY
sed 's@experiments/ascend_power/@experiments/ascend_bank/@' experiments/ascend_power/run.sh > "$K/bank.sh"
