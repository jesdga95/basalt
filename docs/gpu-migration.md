# Sleeping engine migration

`POST /wake {"gpu": 1}` explicitly requests restoration of a sleeping engine on physical NVIDIA GPU index 1 (the index reported by nvidia-smi, independent of CUDA_VISIBLE_DEVICES). An optional `model` selects one model. Migration requires exactly one sleeping single-GPU engine; multi-GPU and replica-pool migrations are refused before restoration. `/v1/status` reports `sleep_migratable` and physical `gpu_ids`.

Ordinary `/wake {}` retains its existing behavior. Successful migration keeps the process, conversation history, KV and video cache. A preflight refusal, or a driver refusal that leaves a valid checkpoint, returns HTTP 409 and keeps the engine asleep. An unrecoverable driver failure returns an error without falling back to a cold load. Subsequent sleep and wake cycles use the current physical GPU.
