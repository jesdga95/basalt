# Expert Release and Reload

Expert Release moves routed expert tiers off peer GPU cards while the engine keeps serving. Dense weights, KV caches,
and conversations stay loaded. Released experts remain available from host RAM or the pack file.

## Endpoints

- `GET /v1/experts` - current state and per-card expert accounting. Each card entry has `gpu`, `slots`, `bytes`
  (mapped), `capacity_bytes`, `released_bytes`, `resident_experts`, and `released_experts`.
- `POST /v1/experts/release` - move experts off the selected peer card(s).
- `POST /v1/experts/reload` - restore released experts.

Release accepts either one target or a per-card list:

```json
{"gpu": -1, "all": true, "keep_warm_gib": 0}
```

```json
{"gpu": 1, "release_gib": 12, "keep_warm_gib": 8}
```

```json
{"cards": [
  {"gpu": 1, "release_gib": 12, "keep_warm_gib": 8},
  {"gpu": 2, "all": true, "keep_warm_gib": 4}
]}
```

- `gpu`: CUDA device id for a peer expert tier, or `-1` for every peer tier.
- `all: true`: release the whole peer tier for that card.
- `release_gib` / `release_mib`: release at least that much of the peer tier, rounded to expert slot boundaries.
- `keep_warm_gib` / `warm_mib`: host-RAM budget for the released experts; omitted or `-1` keeps all released experts
  warm, `0` leaves them available on SSD/pack only.
- `cards`: non-empty list of per-card objects, sent instead of top-level release fields. Release validates every
  entry first; if a later card fails, cards already changed are reloaded.

Reload accepts `{"gpu": -1}` for every released peer tier, `{"gpu": N}` for one card, or
`{"cards": [{"gpu": 1}, {"gpu": 2}]}` for selected cards.

## Expert lookup accounting

The console shows three compute buckets: main-card VRAM, peer card, and CPU (plus SSD only when experts spill to
disk). PCIe is a transport, not a compute bucket.

- **VRAM / main card**: main-card slot hits plus main-card scratch experts fetched from host RAM/pack over PCIe into
  main-card VRAM. They are computed on the main card.
- **Peer card**: experts resident on a peer slot plus host RAM/pack experts fetched into peer scratch and computed on
  the peer.
- **CPU**: experts computed on the host CPU.

The old main Experts panel combined peer lookups and host-to-main PCIe fetches in `pcie_share` and labeled the whole
share as Peer card. The slot XSLOT counters split `peer` from `bus`; peer scratch fetches are counted as peer, and
main-card scratch fetches are merged into the main/VRAM bucket in the UI. With the peer fully released the Peer bucket
is zero, and VRAM/main + Peer + CPU still total 100%.

## Behavior and limits

- `gpu` ids are real CUDA device ids; any card holding a peer expert tier can be targeted, not only GPU 1.
- The warm-RAM budget is capped by the planner reserve rules: available host memory less `plan_reserve(ram-reserve-mib)`
  and a 512 MiB buffer. Anything above the cap stays pack/file-backed.
- Reload checks free VRAM before mapping anything. When short, it returns 409 naming needed and free GiB without
  allocating; the tier stays released and serving continues from host RAM or the pack. Free VRAM and retry.
- Normal peer cache is one unsegmented allocation. Partial release stages the resident prefix in host memory, frees the
  full block, reopens a smaller unsegmented block, and copies the prefix back. Reload stages the prefix, reopens the full
  block, and restores experts from host RAM/pack. No segmented cache layout is kept after restore.
- Release and reload write engine log lines and server lines. Failures are logged with the reason.
- Web console: the model menu has an Expert Release icon. The dialog shows one row per peer card with a release slider
  (1..All) and warm-RAM slider (0..released), with 3-character text boxes. Expert Reload asks which released cards to
  restore.
- Main-card release is not implemented. Release currently targets peer expert tiers.
- Hardware validation was performed with one main card and one peer card; 2+ peer-card placement and release still
  need validation on a multi-peer machine.
