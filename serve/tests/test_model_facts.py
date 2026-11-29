"""/v1/models reports what a model file says it is: family, architecture, quantization and parameters."""
import unittest

from serve.engine.modelfile import model_facts
from serve.service import Service

QWEN_KV = {"general.architecture": "qwen4exp", "qwen4exp.embedding_length": 2560,
           "qwen4exp.expert_feed_forward_length": 640, "qwen4exp.expert_count": 512, "qwen4exp.expert_used_count": 10}
V5 = "# experts v5: layer gu_type d_type offset blob_bytes (n_expert 512, total 773324800)\n0 22 42 0 1510400\n"


def dense(**more):
    t = {"output.weight": {"type": "IQ4_NL", "shape": [4, 8], "bytes": 18},
         "token_embd.weight": {"type": "IQ4_NL", "shape": [4, 8], "bytes": 18},
         "blk.0.norm.weight": {"type": "F32", "shape": [4], "bytes": 16}}
    t.update(more)
    return t


class ModelFactsTest(unittest.TestCase):
    def test_dense_file(self):
        meta = {"gguf_kv": {"general.architecture": "gemma4"},
                "tensors": dense(**{"blk.0.ffn.weight": {"type": "F8_E4M3", "shape": [8, 8], "bytes": 64}})}
        facts = model_facts(meta)
        self.assertEqual((facts["family"], facts["quantization"]), ("gemma", "F8_E4M3"))
        self.assertEqual(facts["quantization_mix"], {"F8_E4M3": 0.64, "IQ4_NL": 0.36})   # 1-D norms do not count
        self.assertEqual(facts["bits_per_weight"], round(8 * 100 / 128, 2))
        self.assertEqual(facts["parameters"], 32 + 32 + 4 + 64)
        self.assertNotIn("active_parameters", facts)                                    # dense

    def test_v5_experts_count_exactly_from_geometry(self):
        facts = model_facts({"gguf_kv": QWEN_KV, "tensors": dense()}, V5)
        values = 2560 * 640
        gu, down = 2 * values * 82 // 256 * 512, values * 18 // 64 * 512                # IQ2_S, Q2_0
        self.assertEqual(gu + down, 1510400 * 512)
        self.assertEqual(facts["quantization"], "IQ2_S")
        self.assertEqual(facts["parameters"], 3 * values * 512 + 68)
        # token_embd is a lookup table here (the model has an output matrix): total only
        self.assertEqual(facts["active_parameters"], 68 - 32 + round(3 * values * 512 * 10 / 512))

    def test_v6_nvfp4_scale_tail_is_not_weights(self):
        kv = {"general.architecture": "inkling2", "inkling2.embedding_length": 2304,
              "inkling2.expert_feed_forward_length": 1152, "inkling2.expert_count": 2, "inkling2.expert_used_count": 1}
        layout = "# experts v6: layer gu_type d_type offset blob_bytes (n_expert 2, total 0)\n0 40 40 0 4478992\n"
        facts = model_facts({"gguf_kv": kv, "tensors": {}}, layout)
        self.assertEqual(facts["parameters"], 3 * 2304 * 1152 * 2)                     # no phantom values
        self.assertEqual(facts["bits_per_weight"], 4.5)                                 # NVFP4: 36 bytes / 64 values

    def test_v7_up_type_column(self):
        kv = dict(QWEN_KV, **{"qwen4exp.expert_count": 1, "qwen4exp.expert_used_count": 1})
        values = 2560 * 640
        blob = values * 82 // 256 + values * 74 // 256 + values * 18 // 64            # gate IQ2_S, up IQ2_XS, down Q2_0
        layout = f"# experts v7: layer gu_type d_type offset blob_bytes up_type (n_expert 1, total {blob})\n0 22 42 0 {blob} 17\n"
        mix = model_facts({"gguf_kv": kv, "tensors": {}}, layout)["quantization_mix"]
        self.assertEqual(set(mix), {"IQ2_S", "IQ2_XS", "Q2_0"})

    def test_anything_unaccounted_omits_the_weight_facts(self):
        for layout in ("# experts v8: (n_expert 512)\n0 22 42 0 1510400\n",          # newer version
                       V5.replace("1510400", "1510401"),                                 # blob of another size
                       V5.replace(" 42 ", " 99 "),                                       # unknown encoding
                       "# experts v5: (n_expert 512)\n0 22\n"):                         # malformed line
            facts = model_facts({"gguf_kv": QWEN_KV, "tensors": dense()}, layout)
            self.assertEqual(set(facts), {"architecture", "family"}, layout)
        no_geometry = {k: v for k, v in QWEN_KV.items() if "length" not in k}
        self.assertEqual(set(model_facts({"gguf_kv": no_geometry, "tensors": dense()}, V5)), {"architecture", "family"})

    def test_tied_embedding_stays_active(self):
        tensors = {k: v for k, v in dense().items() if k != "output.weight"}
        facts = model_facts({"gguf_kv": QWEN_KV, "tensors": tensors}, V5)
        self.assertEqual(facts["active_parameters"], 36 + round(3 * 2560 * 640 * 512 * 10 / 512))
        tensors["blk.0.per_layer_token_embd.weight"] = {"type": "IQ4_NL", "shape": [8, 100], "bytes": 450}
        facts = model_facts({"gguf_kv": QWEN_KV, "tensors": tensors}, V5)
        self.assertEqual(facts["active_parameters"], 36 + round(3 * 2560 * 640 * 512 * 10 / 512))   # a lookup

    def test_families(self):
        self.assertEqual(model_facts({"arch": "gemma4"})["family"], "gemma")
        self.assertEqual(model_facts({"arch": "newmodel7"})["family"], "newmodel")
        self.assertEqual(model_facts({}), {})

    def test_models_row_carries_the_facts(self):
        class Engine:
            max_context = 4096
            asleep = False

        svc = Service.__new__(Service)
        svc.engine, svc.model, svc.started_at, svc.vision, svc.loading = Engine(), "m", 0, None, False
        svc.loaded = lambda: False
        svc.model_facts = {"architecture": "gemma4", "family": "gemma", "quantization": "F8_E4M3", "parameters": 7,
                           "quantization_mix": {"F8_E4M3": 1.0}, "bits_per_weight": 8.0}
        row = svc.model_entry()
        self.assertEqual((row["family"], row["quantization"], row["parameters"]), ("gemma", "F8_E4M3", 7))
        self.assertEqual(row["meta"], {"n_ctx": 4096, "architecture": "gemma4", "quantization_mix": {"F8_E4M3": 1.0},
                                       "bits_per_weight": 8.0})
        svc.model_facts = None                                                          # the mock engine: no file
        self.assertNotIn("family", svc.model_entry())


if __name__ == "__main__":
    unittest.main()
