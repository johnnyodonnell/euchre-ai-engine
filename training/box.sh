#!/usr/bin/env bash
# Run a command on asus-nvidia, in repo/training with box_env.sh loaded. Sync
# first with sync_to_box.sh.
#
#   training/box.sh cargo build --release -p euchre_train
#
# Away from home, set EUCHRE_BOX (user@host) and EUCHRE_JUMP (a jump host).
set -euo pipefail
[ $# -gt 0 ] || { echo "usage: training/box.sh <command...>" >&2; exit 2; }
ssh ${EUCHRE_JUMP:+-J "$EUCHRE_JUMP"} "${EUCHRE_BOX:-asus-nvidia}" \
  "cd Workspace/euchre-ai-engine/repo/training && source ./box_env.sh && $*"
