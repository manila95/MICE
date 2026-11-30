#!/bin/bash
# Kill ONLY this fork's 1M-step ablation jobs (run_dim256.py) and their launcher.
#
# Run this as `bash kill_my_arm.sh` rather than inlining a pkill pattern. An inlined
# pattern appears in the invoking shell's own /proc/<pid>/cmdline, so the pattern matches
# the shell running it and the kill takes out its own caller -- bracketed regexes do not
# help, because the literal filename or path in the command line still matches. Keeping
# the pattern inside a file keeps it out of the caller's cmdline entirely. This file's own
# name deliberately contains no token the matcher below looks for.
set -u
SELF=$$
targets=()
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$SELF" ] && continue
  [ "$p" = "$PPID" ] && continue
  c=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null) || continue
  [ -z "$c" ] && continue
  case "$c" in
    *snapshot-bash*)  continue ;;   # Claude Code tool-call shells
    *run_phi.py*)     continue ;;   # coordinator's arms: best / cost_only / phi_reward
    *kill_my_arm.sh*) continue ;;   # this script and its shell
  esac
  case "$c" in
    *omnisafe/bin/python*run_dim256.py*) targets+=("$p") ;;
    *bash*launch_dim256*)               targets+=("$p") ;;
  esac
done
if [ ${#targets[@]} -eq 0 ]; then echo "nothing to kill"; exit 0; fi
echo "killing ${#targets[@]} processes: ${targets[*]}"
kill -TERM "${targets[@]}" 2>/dev/null
sleep 5
left=()
for p in "${targets[@]}"; do [ -d "/proc/$p" ] && left+=("$p"); done
if [ ${#left[@]} -gt 0 ]; then echo "SIGKILL ${#left[@]} stragglers"; kill -KILL "${left[@]}" 2>/dev/null; sleep 2; fi
echo "done"
