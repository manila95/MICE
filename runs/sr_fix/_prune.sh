#!/bin/bash
n=0
for p in $(pgrep python); do
  c=$(tr "\0" " " < /proc/$p/cmdline 2>/dev/null)
  case "$c" in
    *run_phi.py*cost_only*) kill -TERM $p 2>/dev/null && n=$((n+1)) ;;
  esac
done
sleep 4
echo "terminated $n cost_only processes"
echo "cost_only still alive: $(pgrep -f \"cost_only\" | wc -l)"
