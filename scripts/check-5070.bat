@echo off
REM Qwen4-5070 Runtime — preflight (этап 1), Windows.
echo === GPU ===
nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
echo.
echo === CPU ===
wmic cpu get name,numberofcores,numberoflogicalprocessors /format:list 2>nul || powershell -Command "Get-CimInstance Win32_Processor | Select-Object Name,NumberOfCores,NumberOfLogicalProcessors | Format-List"
echo (i5-14600KF: 6P+8E, 14 ядер / 20 потоков, AVX2 без AVX-512 — так и должно)
echo.
echo === RAM ===
powershell -Command "$os=Get-CimInstance Win32_OperatingSystem; '{0:N1} GB total / {1:N1} GB free' -f ($os.TotalVisibleMemorySize/1MB), ($os.FreePhysicalMemory/1MB)"
echo.
echo === NVMe (PLE direct зависит от скорости чтения) ===
powershell -Command "Get-PhysicalDisk | Select-Object FriendlyModel,MediaType,Size | Format-Table -AutoSize"
echo.
echo === Pack ===
dir /-c models\*.basalt 2>nul || echo models\*.basalt not found — скачайте STQ 2.75bpw пак в models\
echo.
echo === Binaries ===
dir /-c bin\basalt.exe bin\basalt-bench.exe 2>nul || echo bin\basalt.exe not found — соберите форк
