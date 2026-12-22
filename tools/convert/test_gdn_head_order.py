"""The GDN value-head permutation, pinned against the upstream reference for every ratio the converter supports.

The gated delta-net's value heads are ordered differently in the checkpoint and in the pack, and the order decides
which key head serves which value head.  Upstream (transformers' Qwen3_5MoeGatedDeltaNet, in
`torch_chunk_gated_delta_rule` and `torch_recurrent_gated_delta_rule`) says:

    "Grouped value attention: each query/key head serves num_v_heads // num_k_heads consecutive value heads"
    query = query.repeat_interleave(num_v_heads // num_k_heads, dim=2)

so the value head at NATURAL index v is served by the key head v // ratio, and the ratio is the number of value
heads per key head.  Basalt's engine pairs the value head at GGUF position j with the key head j % h_k
(include/basalt/models/qwen4exp/kernels/gdn.hpp pins that as MODULO, and says both conventions produce
well-formed output, so a wrong order is silently wrong).

The converter's `gdn_block_source(v_heads)` is the permutation between them: position j holds the checkpoint's
value head `gdn_block_source(v_heads)[j]`.  This test pins, for every (h_v, h_k) the converter supports, that the
engine's pairing agrees with upstream's at every position.  A ratio that fails here would decode to plausible
nonsense rather than crash, so it is worth the test.

The ratios in play: 32 value heads over 16 key heads (Qwen3.6-35B-A3B, Ornith-1.5-35B-A3B), 48 over 16
(Qwen3.8-Flash-Next), 64 over 16 (Ornith-1.5-122B).
"""
import unittest

import numpy as np

import model_sections as S


def upstream_key_head(value_head: int, ratio: int) -> int:
    """The key head upstream serves the value head at natural index `value_head`."""
    return value_head // ratio


def engine_key_head(gguf_position: int, h_k: int) -> int:
    """The key head Basalt's engine pairs the value head at GGUF position `gguf_position` with."""
    return gguf_position % h_k


class GdnHeadOrder(unittest.TestCase):
    def test_permutation_agrees_with_upstream(self):
        """At every GGUF position, the engine's key head is the one upstream serves that value head."""
        for h_v in (32, 48, 64):
            ratio = h_v // S.GDN_K_HEADS
            self.assertEqual(h_v % S.GDN_K_HEADS, 0, f"{h_v} value heads over {S.GDN_K_HEADS} key heads")
            src = S.gdn_block_source(h_v)
            self.assertEqual(len(src), h_v)
            self.assertEqual(len(set(src.tolist())), h_v, "the permutation is not a bijection")
            for j in range(h_v):
                self.assertEqual(engine_key_head(j, S.GDN_K_HEADS), upstream_key_head(int(src[j]), ratio),
                                 f"h_v={h_v}: GGUF position {j} pairs with key head {engine_key_head(j, S.GDN_K_HEADS)}, "
                                 f"upstream serves the value head there with key head {upstream_key_head(int(src[j]), ratio)}")

    def test_permutation_matches_the_documented_order(self):
        """The permutation is the one the converter's comment describes: (ratio r, key head k) = r * h_k + k."""
        for h_v in (32, 48, 64):
            ratio = h_v // S.GDN_K_HEADS
            src = S.gdn_block_source(h_v)
            for j in range(h_v):
                # the GGUF lists the value heads as r * h_k + k; the checkpoint as k * ratio + r
                r, k = j // S.GDN_K_HEADS, j % S.GDN_K_HEADS
                self.assertEqual(int(src[j]), k * ratio + r,
                                 f"h_v={h_v}: position {j} should hold the checkpoint's value head {k * ratio + r}")

    def test_gdn_index_is_the_permutation_over_head_blocks(self):
        """gdn_index reorders the rows above the q and k parts; below them it is the identity."""
        for h_v in (32, 48, 64):
            head, k = S.GDN_HEAD, S.GDN_K_HEADS
            n = 2 * k * head + h_v * head
            idx = S.gdn_index(n, 2 * k * head, h_v)
            np.testing.assert_array_equal(idx[: 2 * k * head], np.arange(2 * k * head))
            self.assertEqual(len(idx), n)
            self.assertEqual(len(set(idx.tolist())), n, "gdn_index is not a bijection")


if __name__ == "__main__":
    unittest.main()
