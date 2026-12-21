# Baseline results — RTX 5070 12 GB + i5-14600KF + 32 GB RAM, Basalt 0.10.0 (a4cfc94)

Дата: YYYY-MM-DD
Пак: Qwen4-35B-A3B-STQ-2.750bpw-12GB.basalt
Драйвер / CUDA / Windows: ...

## Железо (из check-5070)

- GPU: RTX 5070 12 GB, sm_120, драйвер Rxxx
- CPU: i5-14600KF (6P+8E), AVX2, AVX-512: нет
- RAM: 32 GB
- NVMe: модель, скорость чтения ...

## Матрица B1–B7 (второй прогон из двух)

| # | Конфиг | Decode conv | Decode struct | Decode prose | Prefill 16K | Prefill 128K | Accept rate | Экспертов в VRAM | R4 hits | VRAM пик | RAM пик |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B1 | dflash2, kv int8, direct | | | | | | | | | | |
| B2 | mtp, kv int8, direct | | | | | | | | | | |
| B3 | dflash2, kv nvfp4, direct | | | | | | | | | | |
| B4 | spec 0 | | | | | | | | | | |
| B5 | B1 + ple-io ram | | | | | | | | | | |
| B6a | B1 + pool-workers 5 | | | | | | | | | | |
| B6b | B1 + pool-workers 8 | | | | | | | | | | |
| B6c | B1 + pool-workers 10 | | | | | | | | | | |
| B6d | B1 + pool-workers 13 | | | | | | | | | | |
| B7 | B1 + pool-affinity pcores | | | | | | | | | | |

## Сессия Claude Code (30–60 мин)

- Задача: ...
- Макс. контекст: ...
- Tool calls: N, ошибок парсинга: 0/...
- Заметки: ...

## Выводы

- Лучший драфтер на 5070: ...
- Лучший KV: ...
- Лучший pool-workers: ...
- Следующий шаг форка: ...
