#!/usr/bin/env bash
# Copy this folder, uncommitted changes included, to asus-nvidia. Its build
# output stays put. See box.sh for reaching it from away.
set -euo pipefail
cd "$(dirname "$0")"
rsync -a --delete --exclude target/ -e "ssh ${EUCHRE_JUMP:+-J $EUCHRE_JUMP}" --rsync-path 'mkdir -p Workspace/euchre-ai-engine/repo/training && rsync' \
  ./ "${EUCHRE_BOX:-asus-nvidia}:Workspace/euchre-ai-engine/repo/training/"
