#!/usr/bin/env bash
# Qwen4-5070 Runtime — preflight (этап 1). Linux-вариант; для Windows — check-5070.bat.
set -u
echo "=== GPU ==="
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv 2>&1 || echo "nvidia-smi not found"
echo
echo "=== CPU ==="
lscpu 2>/dev/null | grep -E "Model name|CPU\(s\)|Thread|Core|Socket|MHz|Flags" | head -12 || grep -m1 "model name" /proc/cpuinfo
grep -m1 flags /proc/cpuinfo | tr ' ' '\n' | grep -E "^avx2$|^avx512" | sort -u | tr '\n' ' '; echo "(AVX2 есть, AVX512 на 14600KF нет — так и должно)"
echo
echo "=== RAM ==="
free -h
echo
echo "=== NVMe (PLE direct зависит от скорости) ==="
lsblk -d -o NAME,MODEL,SIZE,ROTA 2>/dev/null | head -8
echo
echo "=== Pack ==="
ls -lh models/*.basalt 2>/dev/null || echo "models/*.basalt not found — скачайте STQ 2.75bpw пак в models/"
echo
echo "=== Binaries ==="
ls -lh bin/basalt bin/basalt-bench 2>/dev/null || echo "bin/basalt not found — соберите форк"
