#!/usr/bin/env bash
# Make a private copy of the MP-SPDZ checkout so that several jobs can run MPC at the same time.
#   scripts/spdz_copy.sh /tmp/spdz-alice            then:   export MPSPDZ_ROOT=/tmp/spdz-alice
# Object files and git data are left out; the built party binaries, the compiler and the SSL keys are kept.
set -euo pipefail
dest="${1:?usage: spdz_copy.sh <destination directory>}"
src="$(cd "$(dirname "$0")/.." && pwd)/MP-SPDZ"
mkdir -p "$dest"
rsync -a --delete --exclude='.git' --exclude='*.o' --exclude='*.a' --exclude='*.d' --exclude='obj' --exclude='Programs/Schedules/*' --exclude='Programs/Bytecode/*' "$src"/ "$dest"/
du -sh "$dest" | cut -f1 | sed 's/^/copy size: /'
