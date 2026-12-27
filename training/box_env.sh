# Source this on asus-nvidia before building or running anything.
#
# Everything this project puts on the box lives under $EUCHRE_HOME:
#
#   repo/training/   this folder (synced by sync_to_box.sh)
#   libtorch/        libtorch, unpacked from PyTorch's package (see README.md)
#   runs/            training runs
#   logs/            their logs
#   tmp/             scratch space (TMPDIR)
#   checks/          one-off check programs, with their own README (not in the repo)

export EUCHRE_HOME="$HOME/Workspace/euchre-ai-engine"
export TMPDIR="$EUCHRE_HOME/tmp"
export PATH="$HOME/.cargo/bin:$PATH"
export LIBTORCH="$EUCHRE_HOME/libtorch/lib/python3.12/site-packages/torch"
