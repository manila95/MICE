#!/usr/bin/env bash
# The pattern lives in this file, never on the invoking shell's command line -- a bare pkill
# whose cmdline contains the pattern matches itself and kills this shell (exit 144).
pkill -f "run_fix2.py rff_tuned " || true
sleep 3
pgrep -af "run_fix2.py rff_tuned" || echo "rff_tuned: no processes left"
