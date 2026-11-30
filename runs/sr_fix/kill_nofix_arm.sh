#!/bin/bash
# Kill ONLY the no-fix `dim256` seeds. Keep `dim256_phi`, and keep the coordinator's run_phi.py
# arms (best, phi_reward).
#
# The arm token must be matched WITH ITS TRAILING SPACE. /proc/<pid>/cmdline is NUL-separated;
# after `tr '\0' ' '` an argv of (python, .../run_dim256.py, dim256, 0, 1000000) becomes
#   "... run_dim256.py dim256 0 1000000 "
# so the glob '*run_dim256.py dim256 *' matches it but NOT "run_dim256.py dim256_phi 0",
# because 'dim256 ' with the space cannot match the prefix of 'dim256_phi'. Dropping that
# space would silently take out the arm we are trying to preserve.
#
# Run as `bash kill_nofix_arm.sh`: an inlined pattern would appear in the invoking shell's own
# cmdline and the kill would match its caller. This filename contains no token matched below.
#
# The xargs launcher is deliberately NOT killed -- it is shared with dim256_phi. Its job list is
# fully dispatched, so no new work starts, and its ALL_DIM256_FINISHED marker will now fire when
# dim256_phi alone completes, which is what the completion watcher wants.
set -u
SELF=$$
targets=()
for p in $(ls /proc 2>/dev/null | grep -E '^[0-9]+$'); do
  [ "$p" = "$SELF" ] && continue
  [ "$p" = "$PPID" ] && continue
  c=$(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null) || continue
  [ -z "$c" ] && continue
  case "$c" in
    *snapshot-bash*)      continue ;;   # Claude Code tool-call shells
    *run_phi.py*)         continue ;;   # coordinator: best / phi_reward
    *kill_nofix_arm.sh*)  continue ;;   # this script and its shell
    *dim256_phi*)         continue ;;   # the arm we are KEEPING -- belt and braces
  esac
  case "$c" in
    *"run_dim256.py dim256 "*) targets+=("$p") ;;
  esac
done
if [ ${#targets[@]} -eq 0 ]; then echo "nothing to kill"; exit 0; fi
echo "killing ${#targets[@]} processes"
kill -TERM "${targets[@]}" 2>/dev/null
sleep 5
left=(); for p in "${targets[@]}"; do [ -d "/proc/$p" ] && left+=("$p"); done
if [ ${#left[@]} -gt 0 ]; then echo "SIGKILL ${#left[@]} stragglers"; kill -KILL "${left[@]}" 2>/dev/null; sleep 2; fi
echo "done"
