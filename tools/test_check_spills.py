"""Fixture tests for tools/check_spills.py (no GPU or build needed).

    python3 -m unittest tools.test_check_spills
"""
import importlib.util
import pathlib
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("check_spills", ROOT / "tools" / "check_spills.py")
cs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cs)

SAMPLE = """\
 Function _ZN6basalt7kernels42_GLOBAL__N__3badd162_13_iq_kernels_cu_32b16f2c24native_down_multi_kernelILi46ELb0ELi0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf:
  REG:64 STACK:24 SHARED:5376 LOCAL:0 CONSTANT[0]:1048 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN6basalt7kernels12gate_up_tileEPNS0_8ExpertsENS0_8TilePlanEPKvPmPv:
  REG:128 STACK:0 SHARED:4096 LOCAL:0 CONSTANT[0]:1048 TEXTURE:0 SURFACE:0 SAMPLER:0
 Function _ZN6basalt7kernels42_GLOBAL__N__3badd162_13_iq_kernels_cu_32b16f2c24native_down_multi_kernelILi46ELb0ELi0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf:
  REG:64 STACK:8 SHARED:5376 LOCAL:0 CONSTANT[0]:1048 TEXTURE:0 SURFACE:0 SAMPLER:0
"""
DOWN = "_ZN6basalt7kernels42_GLOBAL__N__3badd162_13_iq_kernels_cu_32b16f2c24native_down_multi_kernelILi46ELb0ELi0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf"
DOWN40 = "_ZN6basalt7kernels42_GLOBAL__N__3badd162_13_iq_kernels_cu_32b16f2c24native_down_multi_kernelILi40ELb0ELi0EEEvPKyPKiS6_S6_PK10block_q8_1NS0_18NativeExpertLayoutEPf"


class ParseTest(unittest.TestCase):
    def test_max_stack_across_arch_sections(self):
        found = cs.parse_resource_usage(SAMPLE)
        self.assertEqual(found[DOWN], 24)
        self.assertEqual(found["_ZN6basalt7kernels12gate_up_tileEPNS0_8ExpertsENS0_8TilePlanEPKvPmPv"], 0)
        self.assertEqual(len(found), 2)

    def test_empty_output(self):
        self.assertEqual(cs.parse_resource_usage(""), {})


class NormalizeTest(unittest.TestCase):
    def test_mangled_hash_churn_collapses(self):
        a = cs.normalize_mangled(DOWN)
        churned = DOWN.replace("3badd162", "9f00aa11").replace("32b16f2c24", "77aa10bc99")
        self.assertEqual(a, cs.normalize_mangled(churned))

    def test_mangled_template_args_stay_distinct(self):
        self.assertNotEqual(cs.normalize_mangled(DOWN), cs.normalize_mangled(DOWN40))

    def test_demangled_clone_suffix_stripped(self):
        got = cs.normalize_demangled("void basalt::kernels::foo<46>(int) [clone .constprop.0]")
        self.assertEqual(got, "void basalt::kernels::foo<46>(int)")

    def test_demangled_distinct_templates_stay_distinct(self):
        a = cs.normalize_demangled("void basalt::kernels::foo<46, false>(int)")
        b = cs.normalize_demangled("void basalt::kernels::foo<40, false>(int)")
        self.assertNotEqual(a, b)


class BaselineTest(unittest.TestCase):
    def test_round_trip(self):
        table = {"b kernel": 8, "a kernel": 0, "c kernel": 24}
        text = cs.format_table(table, "demangled")
        mode, parsed = cs.parse_baseline(text)
        self.assertEqual(mode, "demangled")
        self.assertEqual(parsed, {"b kernel": 8, "c kernel": 24})
        self.assertEqual(text.splitlines(), ["# spill baseline: demangled", "8\tb kernel", "24\tc kernel"])

    def test_missing_header_fails(self):
        with self.assertRaises(RuntimeError):
            cs.parse_baseline("8\tfoo\n")

    def test_malformed_line_fails(self):
        with self.assertRaises(RuntimeError):
            cs.parse_baseline("# spill baseline: demangled\nnope\n")


class UpdateTest(unittest.TestCase):
    def test_uninspected_entries_preserved_and_inspected_zero_drops(self):
        current = {"a kernel": 0, "b kernel": 16, "d kernel": 8}
        old = {"a kernel": 8, "b kernel": 8, "c kernel": 24}
        self.assertEqual(cs.updated_table(current, old), {"b kernel": 16, "c kernel": 24, "d kernel": 8})

    def test_update_without_old_baseline_is_current_nonzero(self):
        self.assertEqual(cs.updated_table({"a kernel": 0, "b kernel": 8}, {}), {"b kernel": 8})


class RatchetTest(unittest.TestCase):
    def test_growth_fails(self):
        self.assertEqual(cs.offenders({"k": 32}, {"k": 24}), [("k", 32, 24)])

    def test_equal_and_shrunk_pass(self):
        self.assertEqual(cs.offenders({"k": 24}, {"k": 24}), [])
        self.assertEqual(cs.offenders({"k": 0}, {"k": 24}), [])

    def test_new_spilling_kernel_fails(self):
        self.assertEqual(cs.offenders({"new": 8}, {}), [("new", 8, 0)])
        self.assertEqual(cs.offenders({"new": 0}, {}), [])


class FailClosedTest(unittest.TestCase):
    def test_no_objects_is_an_error(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(RuntimeError):
                cs.collect(pathlib.Path(d), "/bin/true")

    def test_missing_build_dir_returns_1(self):
        self.assertEqual(cs.main(["check_spills.py", "/nonexistent-build-dir-xyz"]), 1)

    def test_usage_returns_2(self):
        self.assertEqual(cs.main(["check_spills.py"]), 2)


if __name__ == "__main__":
    unittest.main()
