#!/usr/bin/env bash
# One explicit invocation starts training and TensorBoard in detached tmux.
set -euo pipefail
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"
python_bin=${TACDEX_PYTHON:-/home/joe/dexman_mujoco_replay/.venv/bin/python}
device=${TACDEX_DEVICE:-cpu}
session=${TACDEX_SESSION:-tacdex-id3}
run_name=${TACDEX_RUN_NAME:-id3_latest4_pretrain_v1}
port=${TACDEX_PORT:-6006}
manifest="$repo_root/configs/experiments/id3_latest4_pretrain_v1/manifest.json"
config="$repo_root/configs/experiments/id3_latest4_pretrain_v1/pretrain.json"
run_root="$repo_root/runs/$run_name"
if [[ ${1:-} != '' && ${1:-} != '--check' ]] || (( $# > 1 )); then
    printf 'Usage: bash scripts/start_pretrain.sh [--check]\n' >&2; exit 2
fi
if [[ ! $session =~ ^[a-zA-Z0-9_-]+$ || ! $run_name =~ ^[a-zA-Z0-9_-]+$ ]]; then
    printf 'Session and run names must use letters, numbers, underscores or hyphens.\n' >&2; exit 2
fi
command -v tmux >/dev/null
if [[ -e $run_root ]]; then
    printf 'Run directory already exists: %s; choose a new TACDEX_RUN_NAME.\n' "$run_root" >&2; exit 1
fi
if tmux has-session -t "=$session" 2>/dev/null; then
    printf 'tmux session already exists: %s; inspect it before launching another run.\n' "$session" >&2; exit 1
fi
export PYTHONPATH="$repo_root/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-4}
"$python_bin" - "$manifest" "$config" "$device" "$port" <<'PY'
import json,socket,sys
import torch
from torch.utils.tensorboard import SummaryWriter
from tensorboard import program
from tacdex.data import read_manifest
manifest,config,device,port=sys.argv[1:]
c=json.load(open(config))
assert c.get('tensorboard') is True, 'Enable tensorboard in the experiment config'
assert c['loss']['alignment']=='infonce' and c['loss']['positive_mode']=='paired'
if device.startswith('cuda') and not torch.cuda.is_available():
    raise SystemExit('This Python environment has no available CUDA device')
if device not in ('cpu','auto') and not device.startswith('cuda'):
    raise SystemExit('Expected cpu, auto, or cuda[:index]')
m=read_manifest(manifest)
assert {'align_train','align_val'} <= {r['split'] for r in m['episodes']}
with socket.socket() as s:
    s.bind(('127.0.0.1',int(port)))
print(f'Checks passed: {len(m["episodes"])} episodes, Python={sys.executable}, torch={torch.__version__}, device={device}')
PY
if [[ ${1:-} == '--check' ]]; then
    printf 'Check only: no training, tmux session, or run directory started.\n'; exit 0
fi
mkdir -p "$repo_root/runs"
mkdir "$run_root"
printf 'starting\n' > "$run_root/status"
printf -v board_command '%q ' "$python_bin" -m tensorboard.main \
    --logdir "$run_root/alignment/tensorboard" --host 127.0.0.1 --port "$port" --reload_interval 5
printf -v board_log '%q' "$run_root/tensorboard.log"
board_command+=" > $board_log 2>&1"
# Explicit env arguments also work when a tmux server already exists.
tmux new-session -d -s "$session" -n board -c "$repo_root" \
    -e "PYTHONPATH=$PYTHONPATH" -e "OMP_NUM_THREADS=$OMP_NUM_THREADS" \
    -e "MKL_NUM_THREADS=$MKL_NUM_THREADS" "$board_command"
if ! tmux new-window -d -t "$session:" -n train -c "$repo_root" \
    -e "PYTHONPATH=$PYTHONPATH" -e "OMP_NUM_THREADS=$OMP_NUM_THREADS" \
    -e "MKL_NUM_THREADS=$MKL_NUM_THREADS" bash; then
    tmux kill-session -t "=$session"
    printf 'launch_failed\n' > "$run_root/status"
    exit 1
fi
tmux set-window-option -t "$session:train" remain-on-exit on
if ! tmux respawn-pane -k -t "$session:train.0" \
    bash "$repo_root/scripts/train_worker.sh" "$python_bin" "$manifest" "$config" "$run_root" "$device"; then
    tmux kill-session -t "=$session"
    printf 'launch_failed\n' > "$run_root/status"
    exit 1
fi
tmux select-window -t "$session:train"
printf 'Started detached tmux session: %s\nRun directory: %s\n' "$session" "$run_root"
printf 'Attach: tmux attach -t %s\nLogs: tail -f %s/train.log\n' "$session" "$run_root"
printf 'On your local computer: ssh -N -L %s:127.0.0.1:%s joe@YOUR_SERVER\n' "$port" "$port"
printf 'Then open http://127.0.0.1:%s\n' "$port"
