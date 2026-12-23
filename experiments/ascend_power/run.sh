#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source ~/Ascend/ascend-toolkit/set_env.sh
source ~/Ascend/nnal/asdsip/set_env.sh
export LD_LIBRARY_PATH="/opt/buildtools/python-3.12.9/lib:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver:$LD_LIBRARY_PATH"
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=1
python "experiments/ascend_power/$1.py" data "${@:2}"
