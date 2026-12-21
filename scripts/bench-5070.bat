@echo off
REM Qwen4-5070 Runtime — baseline-матрица B1..B7 (этап 1), Windows.
REM Запуск из корня форка. Пак — в models\.
setlocal
cd /d "%~dp0.."

set PACK=models\Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt
set BENCH=bin\basalt-bench.exe
if not exist "%PACK%" (echo ERROR: pack not found: %PACK% & exit /b 1)
if not exist "%BENCH%" (echo ERROR: bench not found: %BENCH% — соберите: cmake --workflow --preset release -DBASALT_MODELS=qwen4exp & exit /b 1)

set OUT=docs\fork-5070\bench-raw.log
echo Baseline matrix B1..B7 -^> %OUT%

call :run "B1 dflash2 kv-int8 direct" --kv int8 --ple-io direct --drafter dflash2
call :run "B2 mtp kv-int8 direct" --kv int8 --ple-io direct --drafter mtp
call :run "B3 dflash2 kv-nvfp4 direct" --kv nvfp4 --ple-io direct --drafter dflash2
call :run "B4 no-drafter" --kv int8 --ple-io direct --spec 0
call :run "B5 B1 + ple-io ram" --kv int8 --ple-io ram --drafter dflash2
call :run "B6 pool-workers 5" --kv int8 --ple-io direct --drafter dflash2 --pool-workers 5
call :run "B6 pool-workers 8" --kv int8 --ple-io direct --drafter dflash2 --pool-workers 8
call :run "B6 pool-workers 10" --kv int8 --ple-io direct --drafter dflash2 --pool-workers 10
call :run "B6 pool-workers 13" --kv int8 --ple-io direct --drafter dflash2 --pool-workers 13
call :run "B7 pool-affinity pcores" --kv int8 --ple-io direct --drafter dflash2 --pool-affinity pcores

echo Done. Raw log: %OUT%
echo Заполните docs\fork-5070\baseline-results.md по шаблону.
exit /b 0

:run
echo === %~1 ===>> "%OUT%"
echo === %~1 ===
"%BENCH%" --model "%PACK%" %* >> "%OUT%" 2>&1
echo.>> "%OUT%"
exit /b 0
