#!/usr/bin/env bash
# Update Basalt to upstream main and rebuild. Safe: models/ is gitignored, and
# the running server keeps the old bin/basalt inode until you restart it.
set -euo pipefail
cd /home/tip-tutaki/basalt

echo "== before =="; git log -1 --format='%h %ad %s' --date=short

git fetch origin main
git merge --ff-only origin/main

echo "== after =="; git log -1 --format='%h %ad %s' --date=short

cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build -j"$(nproc)"

echo "== done. binaries: =="; ls -l bin/basalt
echo "Restart the server to pick them up."
