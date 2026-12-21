# Roadmap Qwen4-5070 Runtime

База: upstream v0.10.0 (`a4cfc94`), ветка `qwen4-5070`. Детали — в `AUDIT.md`.

| Этап | Содержание | Статус | Критерий готовности |
|---|---|---|---|
| 1. Baseline | `scripts/check-5070.*`, `scripts/bench-5070.*`, матрица B1–B7 на RTX 5070 | ⬜ на вашем ПК | `baseline-results.md` заполнен, коммит |
| 2. Qwen4-only | 2.1 `-DBASALT_MODELS=qwen4exp` (готово из коробки); 2.2 только шейп `kA3b` в `shape.hpp`; 2.3 отказ от peer/split на уровне флагов; 2.4 AVX2-only CPU | ⬜ | собирается, parity-тесты `tests/models/qwen4exp/` зелёные, tok/s не хуже baseline |
| 3. Hardware tuning | `--pool-workers`/`--pool-affinity` по B6/B7; переобучение экспертного профиля под код (`--expert-profile-save`); `--ple-row-cache`; `--kv nvfp4` по B3 | ⬜ | +5% резидентных экспертов или +10% decode без потери качества |
| 4. Speculation | MTP vs DFlash 2 vs DMTP vs `--spec 0` на 5070 (B1/B2/B4 + DMTP) | ⬜ | выбран драфтер для релизного профиля, accept rate зафиксирован |
| 5. CUDA profiling | `--profile`/`decode_timing`/`stage_timing`; точечные правки `dec_moe`/`gdn`/`qsa`/`hc_fused` | ⬜ | горячие ядра названы цифрами, правки только по профайлу |
| 6. Agent reliability | регрессионные тесты: последовательные и вложенные tool calls, массивы, streaming, отмена; Anthropic Messages API | ⬜ | ноль ошибок парсинга в тестовых сессиях Claude Code |
| 7. Release | финальный `presets/qwen4-5070.json`, README форка, тег `qwen4-5070-v1` | ⬜ | один конфиг запуска на вашем ПК, upstream pull без конфликтов |

## Правила форка

- `upstream` = `jesdga95/basalt`. `git fetch upstream && git merge upstream/main` — регулярно, конфликты только в `docs/fork-5070/`, `presets/`, `scripts/` и шейп-патче 2.2.
- Каждое изменение скорости — с замером до/после на матрице B1–B3. Нет замера — нет коммита.
- Качество не хуже stock: KLD/top-1 по `docs/precision/qwen4-35b-a3b.md` (STQ 2.75: KLD 0.1334, top-1 91.14%).
- Vision, multi-GPU, dense-модели — не удалять из upstream-ветки, только не собирать/не включать в профиле 5070.
