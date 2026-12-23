#!/usr/bin/env bash
# Copy only this experiment's sources into a standalone replay directory.
set -eu
cd "$(dirname "$0")"/../..
d="$1"
mkdir -p "$d"/{src/python,src/ascend,experiments/ascend_power}
cp src/python/{ascend_power,field_kernel,field_imager,field_compute,lag_power}.py "$d/src/python/"
cp src/ascend/{asdsip_fft,fft_plan}.py "$d/src/ascend/"
cp experiments/ascend_power/*.py "$d/experiments/ascend_power/"
mkdir -p "$d/experiments/ascend_rank"
cp experiments/ascend_rank/rescore.py "$d/experiments/ascend_rank/"
cp experiments/ascend_power/run.sh "$d/"
mkdir -p "$d/experiments/ascend_lwa"
cp experiments/ascend_lwa/lattice.py "$d/experiments/ascend_lwa/"
