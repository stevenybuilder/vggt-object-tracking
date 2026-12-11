#!/bin/bash
# Mac side, after the HOT3D VGGT run: wait until the runtime answers, pull every batch until DONE, run
# hot3d_final.py on the runtime (contact sheets, 12 figure tracks, logs), pull that, then fuse + score.
# Each step is resumable; re-running skips what is already pulled. Never stops the runtime.
S=gpu-l4-s-ass1a0-2cq475dcn45k4
C=/Users/stevenyang/Documents/vggt/tools/colab
P=/Users/stevenyang/Documents/vggt
ts() { TZ=America/New_York date "+%H:%M ET"; }
cd "$C" || exit 1
until timeout 150 python3 sh.py 'echo RUNTIME_OK' 2>&1 | grep -q RUNTIME_OK; do echo "[finish] runtime not answering $(ts)"; sleep 150; done
echo "[finish] runtime answers $(ts)"
python3 pull_hot3d.py "$S" >> "$P/track/results_hot3d/_pull_main.log" 2>&1
echo "[finish] main batches pulled $(ts)"
if [ ! -f "$P/track/results_hot3d/_xfer/final_done.ok" ]; then
  python3 rexec.py "$S" hot3d_final.py
  python3 pull_hot3d.py "$S" /content/vggt_run/_xfer/hot3d_final >> "$P/track/results_hot3d/_pull_final.log" 2>&1 \
    && touch "$P/track/results_hot3d/_xfer/final_done.ok"
fi
echo "[finish] final pulled $(ts)"
cd "$P" && .venv-sim/bin/python track/results_hot3d/_scripts/score_hot3d.py > track/results_hot3d/_score_final.log 2>&1
echo "[finish] scored (exit $?) $(ts)"
