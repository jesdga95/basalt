"""Fixture tests for tools/check_spills.py (no GPU or build needed).

    python3 -m unittest tools.test_check_spills
"""
import contextlib
import importlib.util
import io
import pathlib
import tempfile
import unittest
from unittest import mock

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

    def test_architectures_from_fatbin_sections(self):
        text = "arch = sm_120\narch = sm_89\narch = sm_120\n"
        self.assertEqual(cs.parse_architectures(text), {"sm_120", "sm_89"})
        self.assertEqual(cs.parse_architectures(""), set())


class ResourceTest(unittest.TestCase):
    def test_resources_keep_architecture_and_object(self):
        rows = []
        text = "arch = sm_120\n" + SAMPLE + "arch = sm_89\n" + SAMPLE.replace("STACK:24", "STACK:48")
        self.assertEqual(cs.parse_resource_usage(text, rows)[DOWN], 48)
        names = {name: name for _, name, _ in rows}
        table = cs.resource_table([("a.cu.o", rows), ("b.cu.o", rows[:1])], names)
        self.assertEqual(table["sm_120", "a.cu.o", DOWN], (64, 24, 5376, 0))
        self.assertEqual(table["sm_89", "a.cu.o", DOWN], (64, 48, 5376, 0))
        self.assertEqual(len(table), 5)

    def test_incomplete_report_does_not_invent_zeroes(self):
        text = "arch = sm_120\n Function k:\n REG:32 STACK:8\n"
        self.assertEqual(cs.parse_resource_usage(text), {"k": 8})
        with self.assertRaisesRegex(RuntimeError, "incomplete resource"):
            cs.parse_resource_usage(text, [])

    def test_compare_reports_changes_and_unmatched_rows(self):
        key = ("sm_121a", "a.cu.o", "foo(int, float)")
        old = {key: (64, 8, 100, 0), ("sm_89", "a.cu.o", "bar"): (32, 0, 0, 0)}
        new = {key: (80, 4, 100, 8), ("sm_86", "a.cu.o", "bar"): (32, 0, 0, 0)}
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out:
            path = pathlib.Path(d) / "resources.csv"
            cs.write_resources(path, old)
            cs.compare_resources(path, new)
            self.assertIn("foo(int, float): REG 64 -> 80, STACK 8 -> 4, LOCAL 0 -> 8", out.getvalue())
            self.assertIn("1 matched, 1 changed, 1 added, 1 removed", out.getvalue())
            path.write_text("invalid header\n")
            with self.assertRaises(ValueError):
                cs.compare_resources(path, new)

    def test_report_reuses_scan_and_preserves_stack_gate(self):
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out:
            root = pathlib.Path(d)
            baseline, report = root / "baseline", root / "report.csv"
            (root / "k.cu.o").touch()
            baseline.write_text("# spill baseline: mangled\n")
            args = ["check_spills.py", d, "--baseline", str(baseline), "--resources", str(report)]
            proc = mock.Mock(returncode=0, stdout="arch = sm_120\n" + SAMPLE)
            with mock.patch.object(cs, "find_cuobjdump", return_value="cuobjdump"), \
                    mock.patch.object(cs, "demangler", return_value=(None, "mangled")), \
                    mock.patch.object(cs.subprocess, "run", return_value=proc) as run:
                self.assertEqual(cs.main(args), 1)
                run.assert_called_once()
                self.assertIn("stack grew: 24 B", out.getvalue())
                self.assertIn("sm_120,k.cu.o,", report.read_text())
                self.assertEqual(baseline.read_text(), "# spill baseline: mangled\n")
                baseline.write_text(cs.format_table({cs.normalize_mangled(DOWN): 24}, "mangled"))
                before = report.read_text().replace(",64,24,", ",32,24,")
                (root / "before.csv").write_text(before)
                self.assertEqual(cs.main(args + ["--compare-resources", str(root / "before.csv")]), 0)
                self.assertIn("REG 32 -> 64", out.getvalue())

    def test_report_cannot_overwrite_baseline(self):
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cs.main(["check_spills.py", ".", "--resources", str(cs.DEFAULT_BASELINE)]), 2)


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
        mode, parsed, archs = cs.parse_baseline(text)
        self.assertEqual(mode, "demangled")
        self.assertEqual(parsed, {"b kernel": 8, "c kernel": 24})
        self.assertIsNone(archs)
        self.assertEqual(text.splitlines(), ["# spill baseline: demangled", "8\tb kernel", "24\tc kernel"])

    def test_architectures_round_trip(self):
        text = cs.format_table({"a kernel": 8}, "demangled", {"sm_120a", "sm_89", "sm_120"})
        mode, parsed, archs = cs.parse_baseline(text)
        self.assertEqual(archs, {"sm_89", "sm_120", "sm_120a"})
        self.assertEqual(text.splitlines()[1], "# spill architectures: sm_89,sm_120,sm_120a")

    def test_missing_header_fails(self):
        with self.assertRaises(RuntimeError):
            cs.parse_baseline("8\tfoo\n")

    def test_malformed_line_fails(self):
        with self.assertRaises(RuntimeError):
            cs.parse_baseline("# spill baseline: demangled\nnope\n")


class CoversTest(unittest.TestCase):
    def test_baseline_without_architectures_never_covers(self):
        self.assertFalse(cs.covers(None, {"sm_120"}))
        self.assertFalse(cs.covers(set(), {"sm_120"}))

    def test_superset_covers_subset_does_not(self):
        self.assertTrue(cs.covers({"sm_120", "sm_89"}, {"sm_120", "sm_89", "sm_120a"}))
        self.assertFalse(cs.covers({"sm_120", "sm_89"}, {"sm_120"}))
        self.assertFalse(cs.covers({"sm_120", "sm_121"}, {"sm_120", "sm_120a"}))


class UpdateTest(unittest.TestCase):
    def test_complete_update_replaces_inspected_and_preserves_uninspected(self):
        current = {"a kernel": 0, "b kernel": 16, "d kernel": 8}
        old = {"a kernel": 8, "b kernel": 8, "c kernel": 24}
        self.assertEqual(cs.updated_table(current, old, complete=True), {"b kernel": 16, "c kernel": 24, "d kernel": 8})

    def test_partial_update_preserves_shared_maxima(self):
        current = {"a kernel": 0, "b kernel": 8}
        old = {"a kernel": 24, "b kernel": 32}
        self.assertEqual(cs.updated_table(current, old), {"a kernel": 24, "b kernel": 32})

    def test_two_build_sequence_partial_then_unchanged_architecture(self):
        # Regression: build A (one architecture) regenerates the baseline,
        # then build B (the other architecture, unchanged) is checked
        # against the regenerated baseline and must still pass.
        old = {"a kernel": 24, "b kernel": 32}
        after_a = cs.updated_table({"a kernel": 0, "b kernel": 8}, old)
        self.assertEqual(cs.offenders({"a kernel": 24, "b kernel": 32}, after_a), [])

    def test_partial_update_still_raises_new_growth(self):
        current = {"a kernel": 0, "b kernel": 40, "c kernel": 8, "d kernel": 0}
        old = {"a kernel": 24, "b kernel": 32}
        self.assertEqual(cs.updated_table(current, old), {"a kernel": 24, "b kernel": 40, "c kernel": 8})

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


class CollectTest(unittest.TestCase):
    def collect(self, files):
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            for name in files:
                obj = root / name
                obj.parent.mkdir(parents=True, exist_ok=True)
                obj.touch()
            with mock.patch.object(cs, "scan_object", return_value=({"kernel": 0}, {"sm_120"})) as scan:
                cs.collect(root, "cuobjdump")
            return sorted(call.args[1].name for call in scan.call_args_list)

    def test_cuda_objects_skip_host_and_test_objects(self):
        files = ["CMakeFiles/engine.dir/src/kernel.cu.obj", "CMakeFiles/engine.dir/src/host.cpp.obj",
                 "CMakeFiles/check.dir/tests/check.cu.obj", "CMakeFiles/compiler_id.obj"]
        self.assertEqual(self.collect(files), ["kernel.cu.obj"])

    def test_both_cuda_suffixes(self):
        self.assertEqual(self.collect(["a.cu.o", "b.cu.obj", "host.obj"]), ["a.cu.o", "b.cu.obj"])

    def test_plain_obj_fallback(self):
        self.assertEqual(self.collect(["kernel.obj"]), ["kernel.obj"])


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
