"""Tests for tools/check_model_layering.py and tools/check_model_layering.sh."""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import check_model_layering as cml  # noqa: E402


class TestCheckModelLayering(unittest.TestCase):
    def test_models_match_cmake_builtin_models(self):
        for model in ("qwen35moe", "gemma4", "museglimmer"):
            self.assertIn(model, cml.MODELS)
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            (tmp / "cmake").mkdir()
            (tmp / "cmake" / "models.cmake").write_text(
                "set(BASALT_BUILTIN_MODELS alpha beta betamoe)\n", encoding="utf-8"
            )
            self.assertEqual(cml.load_models(tmp), ("alpha", "beta", "betamoe"))
            (tmp / "cmake" / "models.cmake").write_text(
                "set(BASALT_BUILTIN_MODELS alpha beta # comment with )\n    betamoe)\n", encoding="utf-8"
            )
            self.assertEqual(cml.load_models(tmp), ("alpha", "beta", "betamoe"))
            (tmp / "cmake" / "models.cmake").write_text("# empty\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                cml.load_models(tmp)

    def test_owner_resolves_aliases_and_ignores_shared_targets(self):
        self.assertEqual(cml.owner("model_qwen35moe"), "qwen35")
        self.assertEqual(cml.owner("model_qwen35"), "qwen35")
        self.assertEqual(cml.owner("model_gemma4"), "gemma4")
        self.assertEqual(cml.owner("museglimmer_kernels"), "museglimmer")
        self.assertIsNone(cml.owner("model_file"))
        self.assertIsNone(cml.owner("core"))
        self.assertEqual(cml.owner("model_betamoe", ("beta", "betamoe")), "betamoe")

    def test_name_and_serve_regexes_cover_all_non_shared_models(self):
        for model in ("qwen35moe", "gemma4", "museglimmer", "hy4flash", "inkling2", "ernie55", "mistral5"):
            self.assertRegex(f"// {model}", cml.NAMES)
            self.assertRegex(f"arch = '{model}'", cml.SERVE_NAMES)
        # qwen35 is the shared pre-tokenizer name, and prose mentions of Gemma 4 / Muse Glimmer are allowed.
        self.assertNotRegex("pretok_qwen35", cml.NAMES)
        self.assertNotRegex('get("pre", "qwen35")', cml.SERVE_NAMES)
        self.assertNotRegex("for Gemma 4", cml.NAMES)
        self.assertNotRegex("Muse Glimmer:", cml.NAMES)

    def test_shell_script_checks_all_builtin_models_and_namespaces(self):
        bash = shutil.which("bash")
        if bash is None:
            self.skipTest("bash not available")
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            for rel in ("cmake/models.cmake", "tools/check_model_layering.py", "tools/check_model_layering.sh"):
                dst = tmp / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(ROOT / rel, dst)
            (tmp / "CMakeLists.txt").write_text("", encoding="utf-8")
            (tmp / "cmake" / "core_libs.cmake").write_text(
                "target_link_libraries(core PUBLIC model_file)\n", encoding="utf-8"
            )
            (tmp / "include" / "basalt" / "models" / "qwen4exp").mkdir(parents=True)
            (tmp / "src" / "models" / "gemma4").mkdir(parents=True)
            (tmp / "serve").mkdir(parents=True)
            # Route python3 to the running interpreter so checks 4 and 6 run the real script on every platform.
            bin_dir = tmp / "bin"
            bin_dir.mkdir()
            py_path = Path(sys.executable).as_posix()
            (bin_dir / "python3").write_text(f'#!/usr/bin/env bash\nexec "{py_path}" "$@"\n', encoding="utf-8")
            (bin_dir / "python3").chmod(0o755)
            env = dict(os.environ)
            env["PATH"] = str(bin_dir) + os.pathsep + env.get("PATH", "")

            wrapped = (
                "set(BASALT_BUILTIN_MODELS qwen4exp deepseek41 qwen35 qwen35moe hy4flash "
                "inkling2 ernie55 gemma4 glm5next mistral5 # last model\n    museglimmer)\n"
            )
            (tmp / "cmake" / "models.cmake").write_text(wrapped, encoding="utf-8")
            res = subprocess.run([bash, "tools/check_model_layering.sh"], cwd=tmp, env=env,
                                 capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)

            (tmp / "cmake" / "core_libs.cmake").write_text(
                "target_link_libraries(core PRIVATE model_museglimmer)\n", encoding="utf-8"
            )
            res = subprocess.run([bash, "tools/check_model_layering.sh"], cwd=tmp, env=env,
                                 capture_output=True, text=True)
            self.assertEqual(res.returncode, 1)
            self.assertIn("shared library links a model library", res.stderr)

            (tmp / "cmake" / "core_libs.cmake").write_text(
                "target_link_libraries(core PUBLIC model_file)\n", encoding="utf-8"
            )
            (tmp / "src" / "models" / "gemma4" / "bad.cpp").write_text(
                "namespace basalt::program {}\n", encoding="utf-8"
            )
            res = subprocess.run([bash, "tools/check_model_layering.sh"], cwd=tmp, env=env,
                                 capture_output=True, text=True)
            self.assertEqual(res.returncode, 1)
            self.assertIn("opens a shared namespace", res.stderr)


if __name__ == "__main__":
    unittest.main()
