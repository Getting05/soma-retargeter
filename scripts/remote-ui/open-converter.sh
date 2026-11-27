#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export DISPLAY="${DISPLAY:-:94}" XAUTHORITY="${XAUTHORITY:-$PWD/.remote-ui/Xauthority}"
export LIBGL_ALWAYS_SOFTWARE="${LIBGL_ALWAYS_SOFTWARE:-1}" __GLX_VENDOR_LIBRARY_NAME=mesa LP_NUM_THREADS="${LP_NUM_THREADS:-4}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" PYTHONFAULTHANDLER=1
config="${1:-local-configs/bones_seed_p2.json}"
if [ "$#" -gt 0 ]; then shift; fi
exec .venv/bin/python -u app/bvh_to_csv_converter.py --viewer gl --device cuda:0 --config "$config" "$@"
