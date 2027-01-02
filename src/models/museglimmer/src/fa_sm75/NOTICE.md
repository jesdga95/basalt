# FlashAttention-2 sm75 forward headers

The forward kernel headers in `src/` and the CUTLASS/CuTe headers in
`cutlass/` are vendored from the local `flash-attention-sm75` port of
FlashAttention-2 (Copyright (c) 2023-2024 Tri Dao; BSD-3-Clause), with the
forward-only Turing head-width-128 path used by Muse Glimmer.  The local
backend in `src/models/muse_glimmer/fa_sm75.cu` strips the PyTorch, dropout,
backward, split-KV and non-Turing paths, and stores the output as FP32.
