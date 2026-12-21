# Этап 1 — Baseline на RTX 5070 12 GB + i5-14600KF + 32 GB RAM

Цель: зафиксировать **реальные** цифры stock Basalt 0.10.0 на вашем железе до любых правок форка.
Без этого нельзя доказать, что форк что-то ускорил.

> ⚠️ В песочнице, где шёл аудит, GPU нет — замеры ниже выполняются **на вашем ПК** с Windows.
> Все команды — из корня форка (`qwen4-5070-runtime/`).

## 0. Предварительно

- Драйвер NVIDIA R580+ (для prebuilt-архивов; при сборке из исходников — CUDA 13, CMake 3.24+, Ninja, MSVC 19.44/VS2022, Python 3.12+).
- Пак: `Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt` (Hugging Face `florian862-art/Qwen4-35B-A3B-STQ-Basalt`, ~25.6 GiB) в `models/`.
- Сборка baseline (только Qwen4-архитектура — это уже шаг 2.1, на скорость не влияет, но собирает быстрее):

```bat
cmake --workflow --preset release -DBASALT_MODELS=qwen4exp
```

Или prebuilt-архив v0.10.0 (`basalt-v0.10.0-windows-x64.zip`) — для чистого baseline даже честнее.

## 1. Preflight

```bat
scripts\check-5070.bat
```

Проверяет: `nvidia-smi` (12 GB, sm_120, драйвер), RAM 32 GB, CPU (14600KF, AVX2 без AVX-512), NVMe (скорость чтения — PLE direct зависит от неё), наличие пака и `bin\basalt.exe`.

## 2. Что мерить (матрица)

Один запрос за раз (`--max-running 1`), контекст сначала 8 192, потом 32K / 128K. Каждый прогон — 2 раза, брать второй (первый греет кэши/профиль).

| # | Конфигурация | Зачем |
|---|---|---|
| B1 | `--drafter dflash2 --kv int8 --ple-io direct` (дефолт дока для 12 GB) | baseline |
| B2 | `--drafter mtp --kv int8 --ple-io direct` | дешевле overhead на 0.5 GiB → больше экспертов |
| B3 | `--drafter dflash2 --kv nvfp4 --ple-io direct` | KV 7.0 vs 11.8 KB/токен → больше экспертов при длинном контексте |
| B4 | `--spec 0` (без драфтера) | нижняя граница, проверка accept rate |
| B5 | B1 + `--ple-io ram` | цена PLE в RAM (10.73 GiB) vs скорость чтения с NVMe |
| B6 | B1 + `--pool-workers 5` / `8` / `10` / `13` | CPU-пул на 6P+8E (авто = ~13 с E-ядрами, tune_low сравнивает сам) |
| B7 | B1 + `--pool-affinity pcores` | только P-ядра для пула |

Команды — в `scripts/bench-5070.bat` (Windows) / `scripts/bench-5070.sh` (Linux, если соберёте там).

## 3. Метрики (из логов и `basalt-bench`)

- decode tok/s: conversation / structured / prose (bench-наборы `data/bench/`);
- prefill tok/s на 16K / 32K / 128K;
- draft accept rate и средняя длина драфта (DFlash 2 vs MTP vs DMTP);
- `R4 expert-cache hits` и доля CPU-посчитанных экспертов (`cli/report.cpp`);
- резидентных экспертов на карте (строка старта: weights placed, GiB on GPU / in RAM);
- VRAM/RAM в пике, время до первого токена на длинном промпте;
- **реальная сессия Claude Code**: 30–60 мин работы, длина контекста, число tool calls, ошибки парсинга.

## 4. Куда записывать

Скопируйте `docs/fork-5070/baseline-results.template.md` в `docs/fork-5070/baseline-results.md` и заполните. Коммит baseline — отдельная точка, от которой меряются все следующие этапы.

## 5. Критерий успеха форка (не «500 tok/s»)

1. ≥10% быстрее decode на B1–B3 при том же качестве (KLD/top-1 из `docs/precision/qwen4-35b-a3b.md` не хуже);
2. или +5% резидентных экспертов при том же tok/s (больше контекст без деградации);
3. и ноль регрессий tool calling в сессиях Claude Code.
