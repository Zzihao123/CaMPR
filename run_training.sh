#!/usr/bin/env bash
set -euo pipefail
CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$CODE_ROOT"
python train.py prepare
for fold in 0 1 2 3 4; do
  for encoder in dce2 dwi t1 t2; do
    python train.py train --task cancer --variant "$encoder" --fold "$fold"
  done
  python train.py train --task cancer --variant dce_dwi_t1_t2 --fold "$fold"
  python train.py train --task mp --variant dce_dwi_t1_t2 --fold "$fold"
done
