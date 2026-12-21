# Аудит Basalt 0.10.0 под Qwen4-only сборку для RTX 5070 12 GB

**Форк:** `qwen4-5070-runtime`, ветка `qwen4-5070`, база — upstream `v0.10.0` (`a4cfc94`, 19.12.2026)
**Целевой ПК:** RTX 5070 12 GB (Blackwell sm_120) + Core i5-14600KF (6P+8E, AVX2, без AVX-512) + 32 GB RAM, Windows x64
**Модель:** Qwen4-35B-A3B, STQ 2.75 bpw (`Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt`)
**Дата аудита:** 21.12.2026. Аудит выполнен по исходникам в этом репозитории; GPU в песочнице нет, поэтому все цифры скорости — из документации upstream, а не из локальных замеров. Замеры — этап 1 на вашем ПК (см. `BASELINE.md`).

---

## 1. Что сделано

```sh
git clone --branch v0.10.0 --depth 1 https://github.com/jesdga95/basalt qwen4-5070-runtime
cd qwen4-5070-runtime
git remote rename origin upstream   # upstream = jesdga95/basalt, можно pull'ить фиксы
git switch -c qwen4-5070            # вся работа форка — здесь
```

- 3 287 файлов, ~367 тыс. строк C++/CUDA/Python в `src`+`include`+`serve`.
- Remote назван `upstream` (как и предлагалось в переписке). Push-URL пока указывает на upstream — перед первым push замените на свой форк: `git remote set-url upstream <ваш-форк>` или добавьте `origin`.

## 2. Сверка переписки с GPT с реальным кодом

| Утверждение из переписки | Статус | Факт по коду |
|---|---|---|
| Qwen4: 40 слоёв, 30 Gated DeltaNet + 10 QSA, 256 экспертов, 4 Hyper-Connections, PLE | ✅ Подтверждено | `docs/models/qwen4-35b-a3b.md`, раздел Architecture |
| STQ 2.75 bpw: эксперты 10.46 GiB, overhead 4.5 GiB (DFlash 2) / 4.0 GiB (MTP), PLE 10.73 GiB | ✅ Подтверждено | Там же, таблица STQ-паков |
| Адаптивный экспертный кэш уже есть | ✅ Подтверждено | `src/models/qwen4exp/serve/tier_rank.hpp` (`SwapRanker`), `src/core/expert_tier*.cpp`, флаги `--adapt-swaps`, `--expert-profile-save` |
| Авто-выбор CPU workers, «может быть не оптимален» | ⚠️ Частично устарело | `src/kernels/cpu/pool.cpp`: `auto_pool_workers()` + встроенный A/B-тест `tune_low_` (сравнивает два числа воркеров на прогревных батчах и сам выбирает). Ручной `--pool-workers` всё равно стоит проверить — см. §5B |
| MTP vs DFlash 2 — два варианта | ⚠️ Неполно | Драфтеров **три**: MTP (`decode/mtp/`), DFlash 2 (`decode/dflash2.cpp`) и **DMTP** (`decode/dmtp.cpp`), про который переписка не знала |
| OpenAI + Anthropic API, tool calls | ✅ Подтверждено | `serve/api/openai.py`, `serve/api/anthropic.py`, `serve/tool_calls.py`, `serve/models/qwen4.py` + `qwen4_encoding.py` (собственный энкодер Qwen4, не Jinja) |
| Vision — отдельная опция | ✅ Подтверждено | `--vision dynamic`, по умолчанию выкл; энкодер заимствует слоты экспертного кэша (`load/vision.cpp`) |
| Удаление чужих архитектур не ускорит Qwen4 | ✅ Подтверждено | `cmake/models.cmake`: `BASALT_MODELS` уже гейтит компиляцию/линковку/регистрацию. Горячий путь Qwen4 не зависит от остальных моделей |
| Baseline v0.10.0 `a4cfc94` от 19.12.2026 | ✅ Подтверждено | Клон именно этого тега |

### Что переписка пропустила (важно для форка)

1. **Архитектура `qwen4exp` — это ТРИ шейпа, а не один.** `include/basalt/models/qwen4exp/shape.hpp`:
   `kFlash{2560,24,48,128,640,320}` (Qwen3.8-Flash-Next), `kMoe{2048,16,32,256,512,320}`, `kA3b{2048,16,32,128,512,256}` (Qwen4-35B-A3B). Ядра инстанцируются на каждый шейп (`static_assert` на `kShapeCount`), выбор — по геометрии пака (`meta.hpp: shape_of/select_shape`). Поэтому `-DBASALT_MODELS=qwen4exp` **не даёт** Qwen4-only: Flash-Next остаётся внутри. Настоящая Qwen4-only работа — на уровне шейпов (§6).
2. **`--kv nvfp4` существует и важен для 12 GB.** 7.0 KB/токен против 11.8 KB у int8 (`docs/models/qwen4-35b-a3b.md`, KV cache formats). На 128K это ~0.6 GiB разницы — примерно +5–6% резидентных экспертов. В переписке не упомянут.
3. **Готовый экспертный профиль уже в репо:** `data/profiles/qwen4exp-40x256.prof` (81 KB), натренирован на RTX 5060 Ti 16 GB. Это стартовая точка, а не «писать с нуля». Для Claude Code его стоит переобучить на кодовых сессиях (`--expert-profile-save`).
4. **STQ-паки одно-GPU по определению:** `--gpu-mode peer/split` для EXL3/STQ отклоняются на старте (`docs/models/qwen4-35b-a3b.md`). Код peer/split компилируется, но для STQ-пака недостижим — его удаление даст только размер бинарника, не скорость.
5. **AVX-512 мёртв на 14600KF, но безвреден:** CPU-ядра диспетчеризуются через `cpu_avx512_ok()` (`src/kernels/cpu/expert_layout.cpp`), на AVX2-машине просто не вызываются. Удаление — только ради времени компиляции.
6. **`--ple-row-cache N`** (`docs/models/qwen4-35b-a3b.md`): кэш строк PLE при `--ple-io direct`, LRU по группам из 8 слотов. Ещё один рычаг для NVMe, в переписке не было.
7. **Скорости из доков — с RTX 5090, не 5070.** Таблица decode (5090, NVFP4-пак, `--ple-io ram`): conversation 445 / structured 1 080 / prose 369 tok/s с DFlash 2. На 5070 с STQ 2.75 и экспертами в RAM будет заметно ниже — поэтому baseline на вашем железе обязателен, а не «цель 500–700 tok/s» из воздуха.

## 3. Карта архитектуры (что где лежит)

```
src/models/qwen4exp/          ← вся Qwen4/Flash-Next логика (333 файла, 4.3 MB, ~75k строк)
  kernels/                    ← CUDA-ядра: dec_moe*, gdn*, qsa*, hc_fused*, ple*, kv_*, verify_*
  decode/                     ← decode-сессии, verify-окна, mtp/, dflash2.cpp, dmtp.cpp
  prefill/                    ← prompt path (cuBLAS GEMM, expert_fp4/mx8/fp16, moe_fused)
  load/                       ← планирование VRAM/RAM, resident_plan, cache_size/fill, vision
  serve/                      ← слоты, KV-пул, tiers (адаптивные свопы), tier_rank/profile
  cli/                        ← флаги и отчёты (options.cpp, report.cpp)
src/core/expert_tier*.cpp     ← общий тиринг экспертов: VRAM ↔ pinned RAM ↔ файл (LRU, homes, copies)
src/core/expert_cache.cpp     ← слоты экспертного кэша на карте
src/kernels/cpu/pool.cpp      ← CPU-пул экспертов (воркеры, affinity, tune_low A/B)
src/kernels/cpu/stq_pair_*.cpp, exl3_*.cpp ← CPU-ядра STQ/EXL3 (AVX2/AVX512/NEON варианты)
src/kernels/cuda/exl3_*.cu    ← GPU-ядра STQ (exl3_expert_grouped_v8_dev)
src/ngram/ple_reader.cpp      ← чтение PLE-таблицы (direct с NVMe / ram)
src/vision/                   ← vision-энкодер (отключаем в базовом профиле)
serve/                        ← Python-сервер: OpenAI/Anthropic API, Qwen4-энкодер/парсер, tool_calls
cmake/models.cmake            ← BASALT_MODELS: какие модели компилируются
src/models/qwen4exp/qwen4exp.cmake ← библиотеки model_qwen4exp_{kernels,engine,prefill}
```

Остальные модели (`deepseek41`, `ernie55`, `gemma4`, `glm5next`, `hy4flash`, `inkling2`, `mistral5`, `museglimmer`, `qwen35`) — ~6.7 MB исходников, к Qwen4 не подключены в рантайме. `src/dense/` (6.3k строк) — dense-модели, Qwen4 его не использует.

## 4. Математика памяти на RTX 5070 12 GB (STQ 2.75 bpw)

| Компонент | Размер | Источник |
|---|---|---|
| Эксперты (все 40×256) | 10.46 GiB | docs, таблица STQ |
| Overhead без KV (DFlash 2) | ~4.5 GiB | docs |
| Overhead без KV (MTP) | ~4.0 GiB | docs |
| KV int8 | 11.8 KB/токен (128K ≈ 1.5 GiB) | docs |
| KV nvfp4 | 7.0 KB/токен (128K ≈ 0.9 GiB) | docs |
| PLE-таблица | 10.73 GiB, при `--ple-io direct` — 0 GiB RAM/VRAM | docs |
| RAM под «не влезшие» эксперты | ~11.5–13.6 GiB суммарно при direct | docs |

Вывод: 10.46 + 4.5 = 14.96 GiB > 12 GiB. Даже без KV на карте поместится ~7.5 GiB экспертов (~72% при DFlash 2, ~76% при MTP). Остальные ~2.5–3 GiB экспертов живут в RAM и считаются CPU-пулом или копируются по PCIe. **Именно это соотношение, а не «удаление Muse/Mistral», определяет скорость.** Каждый сэкономленный 0.5 GiB overhead'а (MTP вместо DFlash 2, nvfp4-KV вместо int8) = ~+5% резидентных экспертов.

32 GB RAM хватает с запасом при `--ple-io direct` (PLE не занимает RAM). `--ple-io ram` добавит 10.73 GiB — влезет, но съест запас под ОС и Claude Code; имеет смысл только если NVMe медленный/вращающийся диск.

## 5. Где теряется производительность (приоритизировано под 5070 + 14600KF)

### A. Экспертный кэш и PCIe — приоритет №1 (подтверждено)
Механизм уже есть и он нетривиальный: `SwapRanker` (`tier_rank.hpp`) ранжирует кандидатов/жертв по usage-счётчикам с порогами (кандидат ≥1.5, жертва <1.5, margin 1.5; peer-вес 0.35, promote-margin 10). Плюс `--adapt-swaps`, `--adapt-every`, `--adapt-decay`, `--expert-profile-save`, shipped-профиль `qwen4exp-40x256.prof`.
Что делать в форке (не переписывать, а настраивать и измерять):
- переобучить профиль на **кодовых** сессиях Claude Code, сравнить с shipped;
- подобрать `--adapt-every` / `--adapt-decay` под смену темы (код ↔ тесты ↔ доки);
- смотреть в логах `R4 expert-cache hits` (`cli/report.cpp`) и долю экспертов, посчитанных CPU.

### B. CPU-пул на 14600KF (6P+8E, AVX2)
`auto_pool_workers()`: на гибриде `n = p_cores-1 = 5`, при `Auto` добавляются E-ядра: `min(5+8, worker_cores)`. Плюс встроенный A/B (`tune_low_`) сравнивает «половину E-ядер» против «всех» на прогревных батчах. То есть авто-подбор уже умнее, чем описано в переписке.
Рычаги для замера: `--pool-workers N` вручную (5, 8, 10, 13), `--pool-affinity pcores|all`, pinned-память (`src/core/pinned.cu`), конкуренция с CUDA-потоками. E-ядра слабее на экспертных ядрах, но задач много и мелких — замер решает, а не теория.

### C. CUDA-ядра Qwen4 (высокая сложность, делать после A+B)
Горячие кандидаты по структуре: `dec_moe*.cu` (decode MoE на тензорных ядрах), `gdn*.cu`/`fused_gdn.cu` (30 слоёв!), `qsa_*.cu` + `native_qsa_indexer.cu` (10 слоёв + indexer), `hc_fused*.cu` (hyper-connections), `ple*.cu`, `verify_kernels.cu`, STQ GPU-путь `exl3_kernels.cu`. Сначала — CUDA-профайлинг на 5070 (`--profile`, `diag.decode_timing`, `stage_timing`), потом точечные правки. Переписывать всё — не делать (согласен с перепиской).

### D. MTP vs DFlash 2 vs DMTP vs без драфтера
DFlash 2 по докам быстрее на structured (1 080 vs 529 у MTP на 5090), чуть медленнее на prose; MTP дешевле на 0.5 GiB overhead'а = больше экспертов в VRAM. DMTP — третий вариант, в переписке отсутствовал. Замерять на 5070: decode tok/s, accept rate, число резидентных экспертов, длинный контекст Claude Code. Флаги: `--drafter dflash2|mtp|dmtp`, `--spec N`, `--spec 0` = выкл.

### E. Агентная надёжность (Claude Code)
Уже есть: собственный энкодер Qwen4 (`serve/models/qwen4_encoding.py`, 618 строк) — tool schemas, tool results отдельной ролью, reasoning effort; парсер по control-токенам (`serve/models/qwen4.py`), а не по строкам — текст про tool calling не превращается в вызовы. Anthropic API: `serve/api/anthropic.py`. Что добавить в форке: регрессионные тесты на последовательные/вложенные tool calls, массивы в аргументах, streaming, отмену. Grammar не отключать как костыль.

### F. Vision — оставить выключенным в базовом профиле
`--vision dynamic` заимствует слоты экспертного кэша под энкодер; на 12 GB это больно. Включать только опционально.

## 6. План Qwen4-only сборки (этап 2, безопасный и инкрементальный)

**Шаг 2.1 — уже работает из коробки:** `-DBASALT_MODELS=qwen4exp`. Остальные 10 архитектур не компилируются, не линкуются, не регистрируются (`cmake/models.cmake`, `builtin_models.inc`). Это даёт меньший бинарник и быструю сборку, но **не** tok/s.

**Шаг 2.2 — шейп-уровень (настоящая Qwen4-only работа):** в `shape.hpp` оставить только `kA3b`, убрать `kFlash`/`kMoe` из `kShapes[]` и все `case` по шейпам в ядрах (`static_assert(kShapeCount)` подскажет каждое место). Риск: ядра с fast-path'ами под Flash-ширины (`shape_is_flash()`). Делать отдельным коммитом, с parity-тестами (`tests/models/qwen4exp/`). Ожидаемый выигрыш: размер/время компиляции; tok/s — только если какой-то Flash-путь случайно брался для A3b (проверить профайлером).

**Шаг 2.3 — одно-GPU жёстко:** для STQ-пака peer/split и так отклоняются на старте; в форке можно отказать в них на уровне флагов с понятной ошибкой и не собирать `dec_moe_peer_*.cu`, `model_qwen4exp_peer_tiles`. Осторожно: peer-тайлы используются и в verify-окнах — проверить зависимости перед удалением.

**Шаг 2.4 — AVX2-only CPU:** не собирать `*_avx512.cpp`, `*_neon.cpp` на Windows x64 AVX2-машине. Только время компиляции.

**Шаг 2.5 — не трогать:** `src/core/expert_tier*`, `SwapRanker`, PLE-ридер, Qwen4-энкодер/парсер, Anthropic/OpenAI API, STQ-ядра. Это ядро ценности.

## 7. Что НЕ делать (согласен с перепиской, с уточнениями)

- Не переписывать CUDA backend и не делать свой формат квантования.
- Не удалять адаптивный тиринг — он уже есть и настроен; переобучить профиль под код.
- Не отключать grammar/проверки tool calls.
- Не гнаться за абстрактными tok/s: метрика — реальная сессия Claude Code (длинный контекст + инструменты).
- Не удалять Flash-шейп «в лоб» без parity-тестов: ядра скомпилированы на каждый шейп, удаление — хирургическая операция, а не `rm`.

## 8. Следующие шаги

1. **Этап 1 (на вашем ПК):** прогнать `scripts/check-5070.sh` и `scripts/bench-5070.sh` из этого форка (см. `BASELINE.md`), зафиксировать baseline в `docs/fork-5070/baseline-results.md`.
2. **Этап 2:** Qwen4-only сборка по §6 (2.1 сразу, 2.2–2.4 отдельными коммитами).
3. **Этап 3:** hardware tuning — `--pool-workers`, `--pool-affinity`, профиль экспертов под код, `--ple-row-cache`, `--kv nvfp4`.
4. **Этап 4:** MTP vs DFlash 2 vs DMTP на 5070.
5. **Этап 5:** CUDA-профайлинг горячих ядер.
6. **Этап 6:** тесты tool calling под Claude Code.
7. **Этап 7:** релизный профиль запуска (`presets/qwen4-5070.json`).

Все скрипты и конфиги — в этом репозитории: `scripts/`, `presets/`, `docs/fork-5070/`.
