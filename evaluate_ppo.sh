#!/bin/bash

cd "$(dirname "$0")"

source .venv-rocm/bin/activate

export HSA_OVERRIDE_GFX_VERSION=10.3.0
#export OPENBLAS_CORETYPE=NEHALEM

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

python evaluate_locomotion.py
