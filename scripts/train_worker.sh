#!/usr/bin/env bash
# Invoked inside tmux by start_pretrain.sh; preserves logs and exit status.
set -uo pipefail
python_bin=$1
manifest=$2
config=$3
run_root=$4
device=$5
finish() {
    local code=$?
    printf '%s\n' "$code" > "$run_root/exit_code"
    if (( code == 0 )); then
        printf 'completed\n' > "$run_root/status"
    else
        printf 'failed_or_interrupted\n' > "$run_root/status"
    fi
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'running\n' > "$run_root/status"
printf 'Training log: %s/train.log\n' "$run_root"
"$python_bin" -u -m tacdex pretrain \
    --manifest "$manifest" --config "$config" \
    --out "$run_root/alignment" --device "$device" 2>&1 | tee "$run_root/train.log"
exit "$?"
