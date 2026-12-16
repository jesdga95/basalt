"""Tests for tools/optimize and bin/basalt-optimize."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from tools.optimize.baselines import BaselineMatch, BaselineSummary, compare_to_baseline, match_baseline
from tools.optimize.cli import _build_anchor, _parse_kv_pairs, discover_models, main
from tools.optimize.doe import (
    ARRAYS,
    analyze_morris,
    detect_out_of_bounds,
    generate_morris_design,
    meets_targets,
    narrow_factors,
    pareto_frontier,
    select_orthogonal_array,
    taguchi_main_effects,
    verify_mapped_orthogonality,
    verify_orthogonality,
)
from tools.optimize.drivers import probe_context_ceiling, run_bench_trial, validate_measurements
from tools.optimize.factors import (
    USE_CASES,
    Factor,
    FitCache,
    build_factor_space,
    config_to_basalt_config,
    config_to_engine_flags,
    config_to_server_flags,
    recommend_instant_config,
)
from tools.optimize.probe import (
    GpuInfo,
    HardwareInfo,
    PackInfo,
    ProbeResult,
    _detect_quant,
    _iter_expert_layout,
    _kv_by_suffix,
    _lookup_models_json_max_context,
    _parse_hardware_output,
    _probe_pack,
    classify_hardware,
    get_largest_context,
    parse_nvidia_smi_csv,
)
from tools.optimize.report import format_terminal_report, write_html_report
from tools.optimize.state import TrialLedger

ROOT = Path(__file__).resolve().parent.parent


def _sample_probe() -> ProbeResult:
    hw = HardwareInfo(
        cpu_name="Test CPU",
        cpu_cores=16,
        ram_total_mib=131072,
        ram_available_mib=100000,
        ram_gbps=60.0,
        driver="620.0",
        cuda="13.5",
        gpus=[
            GpuInfo(index=0, name="RTX 5090", arch="12.0", vram_mib=32607, pcie="5.0 x16", h2d_gbps=26.0),
            GpuInfo(index=1, name="RTX 5060 Ti", arch="12.0", vram_mib=8151, pcie="4.0 x4", h2d_gbps=6.8),
        ],
    )
    return ProbeResult(
        hardware=hw,
        profile=classify_hardware(hw),
        pack=PackInfo(
            path="/tmp/fake.basalt",
            arch="qwen4exp",
            model="Qwen4-35B-A3B",
            quant="NVFP4",
            block_count=48,
            expert_count=128,
            context_length=262144,
            has_ple=True,
            has_drafter=True,
        ),
        supported_flags=[
            "--gpu", "--gpu-mode", "--kv", "--max-context", "--kv-resident",
            "--spec", "--drafter", "--suffix-draft", "--ple-io",
            "--prefill-cpu-share", "--pool-affinity", "--adapt-every",
            "--adapt-swaps", "--max-running", "--kv-pool", "--prompt-cache",
        ],
        flag_specs={},
        gpu_plan={
            "arch": "qwen4exp",
            "model": "Qwen4-35B-A3B",
            "community_kv": "int8",
            "kv": {"supported": ["fp16", "int8", "nvfp4", "k8v4", "k8v5"], "default": "fp16", "experimental": ["k8v5"]},
            "spec": 8,
            "max_context": 16384,
            "memory": {"verdict": "ram", "experts": {"total": 10240}},
            "largest_context": {
                "fp16": {"starts": 131072, "fits": 65536},
                "int8": {"starts": 262144, "fits": 131072},
            },
        },
        valid_modes=["peer", "split", "pool"],
        pool_eligible=True,
    )


def test_taguchi_arrays_orthogonal():
    for name, (_, builder) in ARRAYS.items():
        mat = builder()
        assert verify_orthogonality(mat), f"{name} is not orthogonal"


def test_morris_and_taguchi_recovery():
    factors = [
        Factor("a", [1, 2, 3]),
        Factor("b", [10, 20, 30]),
        Factor("inert", ["x", "y", "z"]),
    ]

    def objective(cfg: dict) -> float:
        return 50.0 * cfg["a"] + 5.0 * cfg["b"]

    trajs, m_cfgs = generate_morris_design(factors, trajectories=4, seed=7)
    by_sig = {}
    for c in m_cfgs:
        by_sig[str(sorted(c.items()))] = {"status": "OK", "tg_tps": objective(c), "config": c}
    morris = analyze_morris(factors, trajs, by_sig)
    assert morris[0].factor == "a"
    assert morris[-1].factor == "inert" and morris[-1].mu_star == 0.0

    _, oa_cfgs = select_orthogonal_array(factors)
    trials = [{"status": "OK", "tg_tps": objective(c), "config": c} for c in oa_cfgs]
    effects, predicted = taguchi_main_effects(factors, trials)
    assert effects[0].factor == "a"
    assert predicted["a"] == 3 and predicted["b"] == 30


def test_oob_and_narrowing():
    factors = [Factor("kv", ["fp16", "int8"]), Factor("ctx", [8192, 65536, 131072, 262144])]
    trials = [
        {"status": "OK", "tg_tps": 80.0, "config": {"kv": "int8", "ctx": 8192}},
        {"status": "OK", "tg_tps": 70.0, "config": {"kv": "fp16", "ctx": 65536}},
        {"status": "OOM", "tg_tps": 0.0, "config": {"kv": "fp16", "ctx": 262144}},
        {"status": "OOM", "tg_tps": 0.0, "config": {"kv": "int8", "ctx": 262144}},
    ]
    oob = detect_out_of_bounds(factors, trials)
    assert oob == {"ctx": [262144]}
    effects, _ = taguchi_main_effects(factors, trials)
    narrowed = narrow_factors(factors, effects, oob)
    ctx_f = next(f for f in narrowed if f.name == "ctx")
    assert 262144 not in ctx_f.levels


def test_pareto_and_targets():
    trials = [
        {"status": "OK", "context": 8192, "tg_tps": 100.0},
        {"status": "OK", "context": 16384, "tg_tps": 110.0},  # dominates 8192
        {"status": "OK", "context": 65536, "tg_tps": 75.0},
    ]
    pf = pareto_frontier(trials)
    assert [t["context"] for t in pf] == [16384, 65536]
    assert meets_targets(pf[1], target_tps=70.0, target_ctx=65536)
    assert not meets_targets(pf[1], target_tps=80.0, target_ctx=65536)


def test_community_baseline_matching():
    probe = _sample_probe()
    summary = match_baseline(probe, ROOT / "docs" / "community")
    assert summary.total_rows_for_model > 0
    assert len(summary.top_matches) > 0
    assert summary.expected_decode_tps > 0


def test_fit_cache_key_and_flag_consistency():
    probe = _sample_probe()
    baseline = match_baseline(probe, ROOT / "docs" / "community")
    factors = build_factor_space(probe, baseline, USE_CASES["single"], min_kv="any")
    base_cfg = {f.name: f.levels[0] for f in factors}
    fc = FitCache("bin/basalt", "/tmp/fake.basalt", probe)
    base_key = fc.cache_key(base_cfg)

    for f in factors:
        if f.footprint_relevant and len(f.levels) > 1:
            alt = dict(base_cfg)
            alt[f.name] = f.levels[1]
            if f.name in ("gpu_share", "peer_exclusive"):
                alt["gpu_topology"] = "peer"
                cmp_base = fc.cache_key(dict(base_cfg, gpu_topology="peer"))
                assert fc.cache_key(alt) != cmp_base, f"{f.name} did not perturb FitCache key"
            else:
                assert fc.cache_key(alt) != base_key, f"{f.name} did not perturb FitCache key"

    # Constrained pair checks
    flags_k8v4 = config_to_engine_flags({"kv": "k8v4", "kv_resident": 20480}, probe)
    assert "--kv-resident" not in flags_k8v4

    flags_split = config_to_engine_flags({"gpu_topology": "split", "drafter": "dmtp"}, probe)
    assert "--drafter" in flags_split and flags_split[flags_split.index("--drafter") + 1] == "mtp"

    # basalt_config.json schema shape
    bcfg = config_to_basalt_config(base_cfg, "/tmp/fake.basalt", probe)
    assert bcfg["version"] == 2 and len(bcfg["models"]) == 1


def test_measurement_validity_and_ledger():
    med, spread, rej, _ = validate_measurements([
        {"tps": 120.0, "tokens": 240, "wall_s": 2.0},
        {"tps": 126.0, "tokens": 252, "wall_s": 2.0},
        {"tps": 0.0, "tokens": 0, "wall_s": 0.0},
    ])
    assert med == 123.0 and rej == 1 and spread > 0

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        l1 = TrialLedger(td)
        l1.record_pending("t1", "k1", {"kv": "int8"})
        l2 = TrialLedger(td)
        assert l2.get("k1")["status"] == "CRASHED_PREV"

        html_p = write_html_report(Path(td) / "r.html", _sample_probe(), match_baseline(_sample_probe(), ROOT / "docs" / "community"), [], [])
        assert html_p.is_file() and "Pareto Frontier" in html_p.read_text(encoding="utf-8")


def test_launcher_binary():
    launcher = ROOT / "bin" / "basalt-optimize"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td_path = Path(td).resolve()
        if not launcher.is_file():
            gxx = shutil.which("g++")
            if not gxx:
                pytest.skip("g++ is required to build basalt-optimize")
            platform_sources = [
                "file", "memory", "memory_advise", "memory_available", "direct_file",
                "process", "mapped_file", "cpu", "system", "dynlib", "shared_memory",
            ]
            sources = [ROOT / "src" / "program" / "optimize_main.cpp"]
            sources.extend(ROOT / "src" / "platform" / f"{name}.cpp" for name in platform_sources)
            if not all(p.is_file() for p in sources):
                pytest.skip("platform launcher sources are missing")
            build_dir = td_path / "bin"
            build_dir.mkdir(parents=True, exist_ok=True)
            launcher = build_dir / "basalt-optimize"
            cmd = [gxx, "-std=c++20", "-O0", "-I", str(ROOT / "include"), *map(str, sources), "-ldl", "-pthread", "-o", str(launcher)]
            built = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            assert built.returncode == 0, built.stderr
        d = td_path / "work"
        d.mkdir()
        (d / "m.basalt").write_text("")
        out = d / "argv.txt"
        stub = d / "py"
        stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{out}"\n')
        stub.chmod(0o755)

        r = subprocess.run([str(launcher), "m.basalt", "--python", str(stub), "--run"], cwd=d, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        argv = out.read_text().splitlines()
        assert argv[:2] == ["-m", "tools.optimize"]
        assert "--engine-bin" in argv and "--bench-bin" in argv and "--device-bin" in argv
        assert "--model" in argv and str(d / "m.basalt") in argv

        r2 = subprocess.run([str(launcher), "--run", "--python", "py", "m.basalt"], cwd=d, capture_output=True, text=True)
        assert r2.returncode == 0, r2.stderr
        argv2 = out.read_text().splitlines()
        assert "--model" in argv2 and str(d / "m.basalt") in argv2

        r3 = subprocess.run([str(launcher), "--run", "--python=py", "--model=m.basalt"], cwd=d, capture_output=True, text=True)
        assert r3.returncode == 0, r3.stderr
        argv3 = out.read_text().splitlines()
        assert f"--model={d / 'm.basalt'}" in argv3


def test_drafter_gating_and_hy4_kv():
    probe = _sample_probe()
    probe.pack.has_dmtp = False
    probe.pack.has_dflash2 = False
    probe.pack.has_mtp = True
    baseline = match_baseline(probe, ROOT / "docs" / "community")
    factors = build_factor_space(probe, baseline, USE_CASES["single"])
    assert not any(f.name == "drafter" for f in factors)

    probe.gpu_plan["kv"] = {"supported": ["fp16", "fp8", "f32"], "default": "fp16", "experimental": []}
    factors_hy = build_factor_space(probe, baseline, USE_CASES["single"])
    kv_f = next(f for f in factors_hy if f.name == "kv")
    assert kv_f.levels == ["fp16", "fp8"]


def test_quant_detection_variants():
    class FakeMF:
        def __init__(self, names_list, layout_text=""):
            self._names = names_list
            self._layout = layout_text

        def names(self):
            return self._names

        def read(self, name):
            assert name == "experts.layout"
            return self._layout.encode("utf-8")

    assert _detect_quant(FakeMF(["experts.layout"], "0 40 40 0 1769488\n"), {}, Path("m.basalt")) == "NVFP4"
    assert _detect_quant(FakeMF(["experts.layout"], "0 46 46 0 3244032\n"), {}, Path("m.basalt")) == "MXFP8"
    assert _detect_quant(FakeMF(["experts.layout"], "e 0 0 192 192 192 6680064\n"), {}, Path("m.basalt")) == "STQ"
    assert _detect_quant(FakeMF(["experts.layout"], "e 0 0 46 40 40 1000\n"), {}, Path("m.basalt")) == "NVFP4"
    dense_meta = {"tensors": {"w": {"type": "NVFP4_PLANES", "bytes": 1000}, "emb": {"type": "BF16", "bytes": 5000}}}
    assert _detect_quant(FakeMF(["gguf"]), dense_meta, Path("m.basalt")) == "NVFP4"


def test_expert_layout_parser_probe_pack_and_exl3_boundaries(tmp_path, monkeypatch):
    class FakeLayoutMF:
        def __init__(self, layout):
            self.layout = layout
        def names(self):
            return ["experts.layout"]
        def read(self, name):
            return self.layout.encode("utf-8")

    assert list(_iter_expert_layout(FakeLayoutMF("0 46 40 0 1000\n"))) == [(46, 40, 46, 1000)]
    assert list(_iter_expert_layout(FakeLayoutMF("e 0 0 46 40 40 1000\n"))) == [(46, 40, 40, 1000)]
    assert list(_iter_expert_layout(FakeLayoutMF("# comment\n0 40 40 0 1000\n"))) == [(40, 40, 40, 1000)]
    from tools.optimize.probe import _is_exl3_or_stq_type
    for tid in (162, 167, 168, 176, 192, 212):
        assert _is_exl3_or_stq_type(tid)
    for tid in (161, 177, 191, 213):
        assert not _is_exl3_or_stq_type(tid)

    model = tmp_path / "m.basalt"
    model.write_bytes(b"")
    class FakePackMF:
        def names(self):
            return ["experts.layout"]
        def read(self, name):
            if name == "meta":
                return json.dumps({"gguf_kv": {"general.architecture": "qwen4exp"}}).encode("utf-8")
            if name == "experts.layout":
                return b"e 0 0 46 46 46 1000\n"
            raise KeyError(name)

    monkeypatch.setattr("tools.optimize.probe.ModelFile", lambda p: FakePackMF())
    info = _probe_pack(model)
    assert info.quant == "MXFP8" and info.expert_types == [46]


def test_baseline_warning_requires_similarity():
    match = BaselineMatch(similarity=78.6, submitter="test", model="Qwen4-35B-A3B", quant="NVFP4", kv="int8",
                          gpu_summary="2x RTX 5090", gpu_mode="peer", decode_tps=974.1, prefill_16k_tps=0.0,
                          engine_args="--gpu 0,1 --gpu-mode peer")
    low = BaselineSummary(model="Qwen4-35B-A3B", total_rows_for_model=1, top_matches=[match], expected_decode_tps=974.1)
    result = compare_to_baseline(698.4, 0.0, low)
    assert result["tg_pct"] == 71.7 and result["warnings"] == []
    high = BaselineSummary(model="Qwen4-35B-A3B", total_rows_for_model=1,
                           top_matches=[BaselineMatch(**{**match.__dict__, "similarity": 90.0})], expected_decode_tps=974.1)
    assert compare_to_baseline(698.4, 0.0, high)["warnings"]


def test_qwen4exp_expert_mode_constraints(monkeypatch):
    from tools.optimize.probe import _qwen4exp_mode_errors, probe_system

    assert _qwen4exp_mode_errors(PackInfo(path="x", arch="qwen4exp", expert_types=[46])) == {
        "split": "MXFP8 experts do not support layer split"
    }
    assert _qwen4exp_mode_errors(PackInfo(path="x", arch="qwen4exp", expert_types=[192])) == {
        "peer": "EXL3/STQ experts run on one GPU only",
        "split": "EXL3/STQ experts run on one GPU only",
    }
    assert _qwen4exp_mode_errors(PackInfo(path="x", arch="deepseek41", expert_types=[192])) == {}

    hw = HardwareInfo(
        cpu_cores=16, ram_total_mib=131072, ram_available_mib=100000,
        gpus=[GpuInfo(0, "RTX 5090", "12.0", 32607), GpuInfo(1, "RTX 5060 Ti", "12.0", 8151)],
    )
    monkeypatch.setattr("tools.optimize.probe._probe_hardware", lambda *a: hw)
    monkeypatch.setattr("tools.optimize.probe._run_cmd", lambda cmd, timeout=60: (0, "--gpu\n--kv\n", ""))
    monkeypatch.setattr("tools.optimize.probe._probe_pack", lambda p: PackInfo(path=str(p), arch="qwen4exp", model="Qwen4-35B-A3B", expert_types=[46]))
    monkeypatch.setattr("tools.optimize.probe._run_gpu_plan", lambda engine, model, args: {"model": "Qwen4-35B-A3B", "arch": "qwen4exp", "memory": {"verdict": "fits"}, "largest_context": {}})
    p = probe_system("/tmp/m.basalt", "engine", "bench", "device", ROOT)
    assert "split" not in p.valid_modes and "peer" in p.valid_modes
    assert "MXFP8" in p.mode_plans["split"]["error"]


def test_agents_report_no_false_baseline_warning():
    probe = _sample_probe()
    baseline = match_baseline(probe, ROOT / "docs" / "community")
    trials = [{"trial_id": "t001", "status": "OK", "tg_tps": 150.0, "agg_tps": 250.0, "min_stream_tps": 140.0, "pp_tps": 0.0, "context": 32768, "config": {"kv": "int8"}}]
    rep = format_terminal_report(probe, baseline, trials, [], [], {}, engine_bin="bin/basalt", model_path="/tmp/m.basalt", metric_key="agg_tps")
    assert "single-stream ref:" in rep
    assert "check GPU power limit" not in rep


def test_native_max_context_resolution_and_ceiling_probe(monkeypatch):
    assert _kv_by_suffix({"hy_v4_flash.context_length": 1048576}, "hy4flash", "context_length") == 1048576
    assert _lookup_models_json_max_context(ROOT, "Qwen3.8-27B") == 262144
    assert _lookup_models_json_max_context(ROOT, "Hy4-flash") == 1048576
    assert _lookup_models_json_max_context(ROOT, "Inkling-2-Mini") == 1048576

    probe = _sample_probe()
    probe.pack.context_length = 1048576
    probe.gpu_plan["largest_context"] = {"int8": {"starts": 1048576, "fits": 131072}}
    baseline = match_baseline(probe, ROOT / "docs" / "community")
    factors_1m = build_factor_space(probe, baseline, USE_CASES["max-context"], max_ctx_cap=0)
    ctx_f = next(f for f in factors_1m if f.name == "max_context")
    assert ctx_f.levels[-1] == 1048576

    # Ceiling probe tests model max (262144) first and keeps it without shaving 10%
    probe.pack.context_length = 262144
    probe.gpu_plan["largest_context"] = {"int8": {"starts": 262144, "fits": 262144}}
    calls = []

    def fake_bench(bench_bin, model_path, cfg, p, uc, **kw):
        calls.append(cfg["max_context"])
        return {"status": "OK", "tg_tps": 300.0}

    monkeypatch.setattr("tools.optimize.drivers.run_bench_trial", fake_bench)
    res = probe_context_ceiling("bin/basalt-bench", "/tmp/m.basalt", {"kv": "int8", "max_context": 65536}, probe, USE_CASES["max-context"])
    assert calls == [262144]
    assert res["ceiling_ctx"] == 262144 and res["recommended_ctx"] == 262144 and res["at_model_max"] is True


def test_multi_hardware_profiles_and_largest_context():
    # 1. get_largest_context reads nested memory.largest_context
    nested_plan = {"memory": {"largest_context": {"int8": {"starts": 262144, "fits": 262144}}}}
    assert get_largest_context(nested_plan)["int8"]["starts"] == 262144

    # 2. RTX 5060 8GB + 32GB RAM on Windows
    hw_5060 = HardwareInfo(
        cpu_cores=16, ram_total_mib=32768, ram_available_mib=26000, os_name="Windows",
        gpus=[GpuInfo(index=0, name="RTX 5060", arch="12.0", vram_mib=8151)],
    )
    prof_5060 = classify_hardware(hw_5060)
    assert prof_5060.vram_tier == "tight" and prof_5060.ram_tier == "tight" and prof_5060.vram_reserve_floor_mib == 256
    p_5060 = _sample_probe()
    p_5060.hardware = hw_5060
    p_5060.profile = prof_5060
    p_5060.valid_modes = []
    p_5060.supported_flags.extend(["--vram-reserve-mib", "--resident-budget-gib"])
    p_5060.gpu_plan["memory"] = {"verdict": "ram", "experts": {"total": 10240}, "host": {"total": 20000 * 1024 * 1024}}
    fs_5060 = build_factor_space(p_5060, match_baseline(p_5060, ROOT / "docs" / "community"), USE_CASES["single"])
    kv_5060 = next(f for f in fs_5060 if f.name == "kv")
    assert "nvfp4" in kv_5060.levels
    assert next(f for f in fs_5060 if f.name == "vram_reserve_mib").levels == [512, 700, 1024]
    assert next(f for f in fs_5060 if f.name == "ple_io").levels == ["direct"]

    # 3. Mixed-gen GPU order: GPU 0 = RTX 4060 Ti (8.9), GPU 1 = RTX 5070 Ti (12.0)
    hw_mix = HardwareInfo(
        cpu_cores=16, ram_total_mib=65536, ram_available_mib=56000, os_name="Linux",
        gpus=[
            GpuInfo(index=0, name="RTX 4060 Ti", arch="8.9", vram_mib=16380),
            GpuInfo(index=1, name="RTX 5070 Ti", arch="12.0", vram_mib=16300),
        ],
    )
    prof_mix = classify_hardware(hw_mix)
    assert prof_mix.main_gpu == 1 and prof_mix.peer_gpus == "1,0" and prof_mix.split_gpus == "1"

    # 4. Heterogeneous 5090 (32G) + 5060 Ti (16G) -> gpu_share 2,1
    p_het = _sample_probe()
    p_het.hardware.gpus[1].vram_mib = 16384
    p_het.profile = classify_hardware(p_het.hardware)
    fs_het = build_factor_space(p_het, match_baseline(p_het, ROOT / "docs" / "community"), USE_CASES["single"])
    gs_f = next(f for f in fs_het if f.name == "gpu_share")
    assert "2,1" in gs_f.levels


def test_discover_models_instant_config_and_nvidia_smi(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        d = Path(td)
        (d / "a.basalt").write_text("")
        (d / "b-01.basalt").write_text("")
        (d / "b-02.basalt").write_text("")
        found = discover_models([d])
        names = [p.name for p in found]
        assert names == ["a.basalt", "b-01.basalt"]

    hw = HardwareInfo()
    parse_nvidia_smi_csv("0, NVIDIA GeForce RTX 5080, 16303, 15900, 5, 16, 360.00, 620.73.04\n", hw)
    assert len(hw.gpus) == 1
    assert hw.gpus[0].name == "NVIDIA GeForce RTX 5080"
    assert hw.gpus[0].vram_mib == 16303 and hw.gpus[0].power_limit_w == 360.0
    assert hw.driver == "620.73.04"

    p = _sample_probe()
    b = match_baseline(p, ROOT / "docs" / "community")
    inst = recommend_instant_config(p, b, USE_CASES["single"])
    bcfg = config_to_basalt_config(inst, "/tmp/fake.basalt", p)
    assert bcfg["version"] == 2 and bcfg["models"][0]["kv"] in ("fp16", "int8")


def test_5090_1m_server_kv_unlock_and_45pct_ram_roof():
    p = _sample_probe()
    p.pack.context_length = 1048576
    p.gpu_plan["kv"]["supported"] = ["fp16", "int8", "nvfp4"]
    p.gpu_plan["largest_context"] = {
        "fp16": {"starts": 262144},
        "int8": {"starts": 524288},
        "nvfp4": {"starts": 1048576},
    }
    fs_agents = build_factor_space(p, match_baseline(p, ROOT / "docs" / "community"), USE_CASES["agents"])
    kv_f = next(f for f in fs_agents if f.name == "kv")
    assert "nvfp4" in kv_f.levels

    bcfg = config_to_basalt_config(
        {"kv": "nvfp4", "max_context": 1048576, "max_running": 8, "pool_workers": 8, "fit_max_tokens": True, "conversation_cache_mib": 13312},
        "/tmp/fake.basalt",
        p,
    )
    assert bcfg["models"][0]["fit-max-tokens"] is True
    assert bcfg["models"][0]["pool-workers"] == 8
    assert bcfg["models"][0]["conversation-cache-mib"] == 13312
    assert bcfg["models"][0]["conversation-cache-eviction"] == "value"

    p_ram = _sample_probe()
    p_ram.supported_flags.append("--resident-budget-gib")
    p_ram.hardware.os_name = "Windows"
    p_ram.hardware.ram_total_mib = 32768
    p_ram.hardware.ram_available_mib = 28000
    p_ram.profile = classify_hardware(p_ram.hardware)
    p_ram.gpu_plan["memory"]["host_total_mib"] = 24000
    fs_ram = build_factor_space(p_ram, match_baseline(p_ram, ROOT / "docs" / "community"), USE_CASES["single"])
    rb_f = next(f for f in fs_ram if f.name == "resident_budget_gib")
    assert rb_f.levels[1] <= 14

    p_ram.hardware.os_name = "Linux"
    fs_ram_lin = build_factor_space(p_ram, match_baseline(p_ram, ROOT / "docs" / "community"), USE_CASES["single"])
    rb_f_lin = next(f for f in fs_ram_lin if f.name == "resident_budget_gib")
    assert rb_f_lin.levels[1] > 14

    p_ram.supported_flags.extend(["--ple-row-cache", "--ram-reserve-mib", "--checkpoint-pool-mib"])
    p_ram.hardware.os_name = "Windows"
    inst_win = recommend_instant_config(p_ram, match_baseline(p_ram, ROOT / "docs" / "community"), USE_CASES["single"])
    assert inst_win.get("ple_row_cache") == 24000000
    assert inst_win.get("ram_reserve_mib") == 4096
    bcfg_win = config_to_basalt_config(inst_win, "/tmp/fake.basalt", p_ram)
    assert bcfg_win["engine"]["ple-row-cache"] == 24000000
    assert bcfg_win["engine"]["ram-reserve-mib"] == 4096


def test_ridge_main_effects_removes_survivorship_bias():
    # True model: int8 is +10 tok/s faster than fp16, 1048576 ctx is -40 tok/s slower than 16384.
    # (fp16, 1048576) is pruned (OOM). Raw marginal means would wrongly prefer fp16 (100 vs 90);
    # ridge-adjusted main effects must recover int8 > fp16.
    factors = [Factor("kv", ["fp16", "int8"]), Factor("max_context", [16384, 1048576])]
    trials = [
        {"status": "OK", "tg_tps": 100.0, "config": {"kv": "fp16", "max_context": 16384}},
        {"status": "OK", "tg_tps": 110.0, "config": {"kv": "int8", "max_context": 16384}},
        {"status": "OK", "tg_tps": 70.0, "config": {"kv": "int8", "max_context": 1048576}},
        {"status": "SKIP_PRED", "tg_tps": 0.0, "config": {"kv": "fp16", "max_context": 1048576}},
    ]
    effects, pred = taguchi_main_effects(factors, trials)
    assert pred["kv"] == "int8"
    kv_eff = next(e for e in effects if e.factor == "kv")
    assert kv_eff.level_means["int8"] > kv_eff.level_means["fp16"]


def test_oa_no_column_wrapping_and_endpoint_preservation():
    factors = [
        Factor("max_context", [16384, 65536, 262144, 524288, 1048576]),
        *[Factor(f"f{i}", [1, 2, 3]) for i in range(15)],
    ]
    oa_name, cfgs = select_orthogonal_array(factors)
    assert oa_name == "L27" and len(cfgs) == 27
    ctxs = {c["max_context"] for c in cfgs}
    assert 16384 in ctxs and 1048576 in ctxs
    # Overflow factors past column 13 are pinned cleanly instead of aliased
    assert len({c["f14"] for c in cfgs}) == 1


def test_dflash2_on_split_and_no_prompt_split_gating():
    p = _sample_probe()
    p.supported_flags.append("--no-prompt-split")
    flags_df2 = config_to_engine_flags({"gpu_topology": "split", "drafter": "dflash2"}, p)
    assert "--drafter" in flags_df2 and flags_df2[flags_df2.index("--drafter") + 1] == "dflash2"
    flags_dmtp = config_to_engine_flags({"gpu_topology": "split", "drafter": "dmtp"}, p)
    assert flags_dmtp[flags_dmtp.index("--drafter") + 1] == "mtp"

    p.hardware.gpus.append(GpuInfo(1, "RTX 5060 Ti", "12.0", 8192, h2d_gbps=6.8))
    p.profile = classify_hardware(p.hardware)
    inst = recommend_instant_config(p, match_baseline(p, ROOT / "docs" / "community"), USE_CASES["single"])
    assert inst.get("gpu_topology") == "peer" and inst.get("no_prompt_split") is True
    assert "--no-prompt-split" in config_to_engine_flags(inst, p)
    assert config_to_basalt_config(inst, "/tmp/m.basalt", p)["engine"]["no-prompt-split"] is True

    p.supported_flags.append("--peer-reserve-mib")
    inst["peer_reserve_mib"] = "450,2600"
    assert "--peer-reserve-mib" in config_to_engine_flags(inst, p)
    assert config_to_basalt_config(inst, "/tmp/m.basalt", p)["engine"]["peer-reserve-mib"] == "450,2600"


def test_center_outward_categorical_and_overflow_defaults():
    factors = [
        Factor("gpu_topology", ["single", "peer", "split", "pool"]),
        Factor("kv", ["fp16", "int8", "fp8", "nvfp4"]),
        *[Factor(f"f{i}", [1, 2, 3]) for i in range(13)],
    ]
    oa_name, cfgs = select_orthogonal_array(factors, defaults={"gpu_topology": "peer", "kv": "int8", "f12": 3})
    assert oa_name == "L27"
    assert "peer" in {c["gpu_topology"] for c in cfgs}
    assert "int8" in {c["kv"] for c in cfgs}
    assert {c["f12"] for c in cfgs} == {3}

    p = _sample_probe()
    fs_agents = build_factor_space(p, match_baseline(p, ROOT / "docs" / "community"), USE_CASES["agents"])
    names = [f.name for f in fs_agents]
    assert names.index("max_running") < 13 and names.index("kv_pool") < 13 and names.index("prompt_cache") < 13

    bcfg = config_to_basalt_config(
        {"kv": "int8", "max_context": 262144, "spec": 8, "drafter": "dflash2", "suffix_draft": 3, "prompt_cache": 6, "adapt_every": 4, "adapt_swaps": 96},
        "/tmp/m.basalt",
        p,
    )
    assert bcfg["models"][0]["spec"] == 8 and bcfg["models"][0]["drafter"] == "dflash2"
    assert bcfg["models"][0]["suffix-draft"] == 3 and bcfg["models"][0]["prompt-cache"] == 6
    assert bcfg["engine"]["adapt-every"] == 4 and bcfg["engine"]["adapt-swaps"] == 96


def test_confounder_aware_oob_spares_innocent_levels():
    factors = [Factor("gpu_topology", ["single", "split"]), Factor("kv", ["fp16", "int8"])]
    trials = [
        {"status": "ERROR", "config": {"gpu_topology": "split", "kv": "fp16"}},
        {"status": "ERROR", "config": {"gpu_topology": "split", "kv": "fp16"}},
        {"status": "ERROR", "config": {"gpu_topology": "split", "kv": "int8"}},
        {"status": "OK", "tg_tps": 300.0, "config": {"gpu_topology": "single", "kv": "int8"}},
    ]
    oob = detect_out_of_bounds(factors, trials)
    assert oob.get("gpu_topology") == ["split"]
    assert "kv" not in oob


def test_server_flags_config_roundtrip_and_validation():
    p = _sample_probe()
    p.supported_flags.extend([
        "--fit-max-tokens", "--vision", "--media-cache", "--reasoning-budget-tokens", "--answer-room",
        "--conversation-cache-mib", "--conversation-cache-min-tokens", "--conversation-cache-eviction",
        "--draft-experts", "--route-tail-skip", "--resident-budget-gib",
    ])
    cfg = {
        "gpu_topology": "single",
        "kv": "int8",
        "max_context": 32768,
        "max_running": 4,
        "kv_pool": "on",
        "fit_max_tokens": True,
        "vision": "dynamic",
        "media_cache": True,
        "reasoning_budget_tokens": 4096,
        "answer_room": "auto",
        "conversation_cache_mib": 13312,
        "conversation_cache_min_tokens": 8192,
        "conversation_cache_eviction": "value",
        "draft_experts": 64,
        "route_tail_skip": 6,
        "resident_budget_gib": 12,
        "adapt_every": 4,
    }
    flags = config_to_server_flags(cfg, p)
    for flag in ("--fit-max-tokens", "--media-cache", "--vision", "--reasoning-budget-tokens", "--answer-room", "--draft-experts", "--route-tail-skip", "--resident-budget-gib", "--kv-pool"):
        assert flag in flags
    assert flags[flags.index("--vision") + 1] == "dynamic"
    assert flags[flags.index("--answer-room") + 1] == "auto"
    assert flags[flags.index("--kv-pool") + 1] == "on"
    assert flags[flags.index("--route-tail-skip") + 1] == "6"
    assert flags[flags.index("--resident-budget-gib") + 1] == "12"

    bcfg = config_to_basalt_config(cfg, "/tmp/fake.basalt", p)
    entry = bcfg["models"][0]
    assert entry["kv-pool"] is True and entry["fit-max-tokens"] is True
    assert entry["vision"] == "dynamic" and entry["media-cache"] is True
    assert entry["reasoning-budget-tokens"] == 4096 and entry["answer-room"] == "auto"
    assert entry["conversation-cache-mib"] == 13312 and entry["conversation-cache-min-tokens"] == 8192
    assert entry["conversation-cache-eviction"] == "value"
    assert entry["draft-experts"] == 64 and entry["route-tail-skip"] == 6
    assert bcfg["engine"]["resident-budget-gib"] == 12 and bcfg["engine"]["adapt-every"] == 4

    assert "--kv-pool" not in config_to_engine_flags({"kv_pool": False}, p)
    assert "--kv-pool" not in config_to_engine_flags({"kv_pool": "off"}, p)
    flags_true = config_to_engine_flags({"kv_pool": True}, p)
    assert flags_true[flags_true.index("--kv-pool") + 1] == "on"
    assert config_to_basalt_config({"kv_pool": True}, "/tmp/fake.basalt", p)["models"][0]["kv-pool"] is True
    assert "adapt-every" not in config_to_basalt_config({"adapt_every": 1}, "/tmp/fake.basalt", p).get("engine", {})

    parsed = _parse_kv_pairs(["one=true", "two=false", "three=yes", "vals=1,2.5"])
    assert parsed["one"] == [True] and parsed["two"] == [False]
    assert parsed["three"] == ["yes"] and parsed["vals"] == [1, 2.5]
    b = match_baseline(p, ROOT / "docs" / "community")
    with pytest.raises(ValueError):
        build_factor_space(p, b, USE_CASES["single"], factor_overrides={"not_a_factor": [1]})
    with pytest.raises(ValueError):
        build_factor_space(p, b, USE_CASES["single"], pins={"spec": 99})
    pinned_pool = build_factor_space(p, b, USE_CASES["agents"], pins={"kv_pool": True})
    assert next(f for f in pinned_pool if f.name == "kv_pool").levels == ["on"]


def test_instant_config_fit_fallback_and_failure():
    p = _sample_probe()
    b = match_baseline(p, ROOT / "docs" / "community")
    base = recommend_instant_config(p, b, USE_CASES["single"])
    base_kv = base["kv"]

    class FakeFit:
        def __init__(self, ok_fn):
            self.ok_fn = ok_fn

        def check(self, cfg):
            ok = self.ok_fn(cfg)
            return type("V", (), {"ok": ok, "verdict": "fits" if ok else "no", "why": "" if ok else "too large"})()

    fit = FakeFit(lambda c: c["kv"] == base_kv and int(c["max_context"]) <= 16384)
    out = recommend_instant_config(p, b, USE_CASES["single"], fit_cache=fit)
    assert out["max_context"] == 16384 and out["kv"] == base_kv

    with pytest.raises(RuntimeError):
        recommend_instant_config(p, b, USE_CASES["single"], fit_cache=FakeFit(lambda c: False))


def test_plan_anchor_and_json_stdout(monkeypatch, capsys, tmp_path):
    p = _sample_probe()
    b = match_baseline(p, ROOT / "docs" / "community")
    factors_mc = build_factor_space(p, b, USE_CASES["max-context"], min_kv="any")
    inst_mc = recommend_instant_config(p, b, USE_CASES["max-context"], min_kv="any")
    anchor_mc = _build_anchor(factors_mc, {"spec": 6}, b, inst_mc, p, USE_CASES["max-context"], 0)
    assert anchor_mc["spec"] == 6 and anchor_mc["kv"] == "int8" and anchor_mc["max_context"] == 262144
    assert set(anchor_mc).issubset({f.name for f in factors_mc})

    monkeypatch.setattr("tools.optimize.cli.probe_system", lambda *a, **k: p)
    model = tmp_path / "m.basalt"
    model.write_text("")
    rc = main([str(model), "--plan-only", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out.lstrip().startswith("{")
    doc = json.loads(captured.out)
    assert doc["mode"] == "plan-only" and "anchor" in doc
    factors = build_factor_space(p, b, USE_CASES["single"])
    inst = recommend_instant_config(p, b, USE_CASES["single"])
    assert doc["anchor"] == _build_anchor(factors, {}, b, inst, p, USE_CASES["single"], 0)

    rc_bad = main([str(model), "--plan-only", "--json", "--factor", "bogus=1,2"])
    assert rc_bad == 2
    captured_bad = capsys.readouterr()
    assert captured_bad.out == "" and "unknown factor" in captured_bad.err


def test_oa_mapped_orthogonality_and_compatible_selection():
    factors = [Factor("kv", ["fp16", "int8"]), Factor("max_context", [16384, 65536, 262144])]
    oa_name, cfgs = select_orthogonal_array(factors)
    assert oa_name == "L4" and len(cfgs) == 4
    assert verify_mapped_orthogonality(factors, cfgs)
    assert len({c["kv"] for c in cfgs}) == 2 and len({c["max_context"] for c in cfgs}) == 2

    factors3 = [Factor("a", [1, 2, 3]), Factor("b", [10, 20, 30]), Factor("c", ["x", "y", "z"])]
    oa3, cfgs3 = select_orthogonal_array(factors3)
    assert oa3 == "L9" and len(cfgs3) == 9 and verify_mapped_orthogonality(factors3, cfgs3)

    factors_div = [Factor("a", [1, 2, 3, 4]), Factor("b", [1, 2, 3, 4])]
    oa_div, cfgs_div = select_orthogonal_array(factors_div, max_levels=3)
    assert len(cfgs_div) == 9 and verify_mapped_orthogonality(factors_div, cfgs_div)
    assert all(len({c["a"] for c in cfgs_div}) == 3 for _ in [0])

    bad_cfgs = [
        {"a": 1, "b": "x"}, {"a": 1, "b": "x"},
        {"a": 2, "b": "y"}, {"a": 2, "b": "y"},
    ]
    assert not verify_mapped_orthogonality([Factor("a", [1, 2]), Factor("b", ["x", "y"])], bad_cfgs)


def test_ceiling_margin_and_no_shrink_on_timeout(monkeypatch):
    p = _sample_probe()
    p.pack.context_length = 262144
    p.gpu_plan["largest_context"] = {"int8": {"starts": 262144, "fits": 131072}}

    calls = []

    def fake_bench(bench_bin, model_path, cfg, probe, uc, **kw):
        calls.append(cfg["max_context"])
        if cfg["max_context"] > 131072:
            return {"status": "OOM", "tg_tps": 0.0}
        return {"status": "OK", "tg_tps": 200.0}

    monkeypatch.setattr("tools.optimize.drivers.run_bench_trial", fake_bench)
    res = probe_context_ceiling(
        "bin/basalt-bench", "/tmp/m.basalt", {"kv": "int8", "max_context": 65536}, p, USE_CASES["max-context"]
    )
    assert calls[0] == 262144
    assert 65536 < res["ceiling_ctx"] <= 131072
    expected_rec = max(65536, (int(res["ceiling_ctx"] * 0.95) // 1024) * 1024)
    assert res["recommended_ctx"] == expected_rec
    assert res["recommended_ctx"] < res["ceiling_ctx"]
    assert res["config"]["max_context"] == res["recommended_ctx"]

    def timeout_bench(bench_bin, model_path, cfg, probe, uc, **kw):
        return {"status": "TIMEOUT", "tg_tps": 0.0}

    monkeypatch.setattr("tools.optimize.drivers.run_bench_trial", timeout_bench)
    res2 = probe_context_ceiling(
        "bin/basalt-bench", "/tmp/m.basalt", {"kv": "int8", "max_context": 65536}, p, USE_CASES["max-context"]
    )
    assert res2["ceiling_ctx"] == 65536 and res2["recommended_ctx"] == 65536
    assert res2["config"]["max_context"] == 65536


def test_bench_pp_depth_and_oserror(monkeypatch):
    p = _sample_probe()

    def fake_run(cmd, capture_output=True, text=True, timeout=None):
        payload = {"results": [
            {"test": "pp16384", "engine_tok_s": 9000, "prompt_tokens": 16384, "wall_s": 2.0},
            {"test": "pp16384", "engine_tok_s": 11000, "prompt_tokens": 16384, "wall_s": 1.6},
            {"test": "pp65536", "engine_tok_s": 5000, "prompt_tokens": 65536, "wall_s": 13.5},
            {"test": "tg conv", "repetition": 1, "tokens": 256, "decode_ms": 1000},
        ]}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")

    monkeypatch.setattr("tools.optimize.drivers.subprocess.run", fake_run)
    res = run_bench_trial(
        "bin/basalt-bench", "/tmp/m.basalt", {"kv": "int8", "max_context": 131072}, p, USE_CASES["max-context"]
    )
    assert res["status"] == "OK"
    assert res["pp_tps"] == 10000.0
    assert res["pp_by_depth"] == {"16384": 10000.0, "65536": 5000.0}

    def fake_run_no_16k(cmd, capture_output=True, text=True, timeout=None):
        payload = {"results": [
            {"test": "pp65536", "engine_tok_s": 5000, "prompt_tokens": 65536, "wall_s": 13.5},
            {"test": "tg conv", "repetition": 1, "tokens": 256, "decode_ms": 1000},
        ]}
        return subprocess.CompletedProcess(cmd, 0, json.dumps(payload), "")

    monkeypatch.setattr("tools.optimize.drivers.subprocess.run", fake_run_no_16k)
    res_no = run_bench_trial(
        "bin/basalt-bench", "/tmp/m.basalt", {"kv": "int8", "max_context": 131072}, p, USE_CASES["max-context"]
    )
    assert res_no["pp_tps"] == 5000.0 and res_no["pp_by_depth"] == {"65536": 5000.0}

    def fake_run_error(cmd, capture_output=True, text=True, timeout=None):
        raise OSError("missing binary")

    monkeypatch.setattr("tools.optimize.drivers.subprocess.run", fake_run_error)
    res_err = run_bench_trial(
        "bin/basalt-bench", "/tmp/m.basalt", {"kv": "int8", "max_context": 131072}, p, USE_CASES["max-context"]
    )
    assert res_err["status"] == "ERROR" and "missing binary" in res_err["error"]


def test_nvidia_smi_visibility_and_hardware_name_matching():
    hw = HardwareInfo(gpus=[
        GpuInfo(index=0, name="NVIDIA GeForce RTX 5090", arch="12.0", vram_mib=32607, smi_index=1),
    ])
    csv = (
        "0, NVIDIA GeForce RTX 5060 Ti, 16303, 15000, 4, 8, 180.00, 620.1\n"
        "1, NVIDIA GeForce RTX 5090, 32607, 30000, 5, 16, 575.00, 620.1\n"
    )
    parse_nvidia_smi_csv(csv, hw)
    assert len(hw.gpus) == 1
    assert hw.gpus[0].free_vram_mib == 30000 and hw.gpus[0].power_limit_w == 575.0
    assert hw.gpus[0].pcie == "5.0 x16"

    hw2 = HardwareInfo(gpus=[
        GpuInfo(index=0, name="RTX 5090", arch="12.0", vram_mib=32607),
        GpuInfo(index=1, name="RTX 5060 Ti", arch="12.0", vram_mib=8151),
    ])
    out = (
        "GPU RTX 5060 Ti  PCIe 4.0 x4  host-to-device 6.8 GB/s\n"
        "GPU RTX 5090  PCIe 5.0 x16  host-to-device 26.0 GB/s\n"
    )
    _parse_hardware_output(out, hw2)
    assert hw2.gpus[0].pcie == "5.0 x16" and hw2.gpus[0].h2d_gbps == 26.0
    assert hw2.gpus[1].pcie == "4.0 x4" and hw2.gpus[1].h2d_gbps == 6.8


def test_baseline_topology_filter_and_no_fallback(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    base = {
        "model": "Qwen4-35B-A3B", "quant": "NVFP4", "kv": "int8",
        "decode_tps": 120, "prefill_16k_tps": 1200,
        "ram_gib": 128, "ram_gbps": 60, "os": "Linux",
    }
    peer_row = {**base, "gpus": [
        {"name": "RTX 5090", "vram_gib": 32}, {"name": "RTX 5060 Ti", "vram_gib": 16},
    ], "engine_args": "--gpu 0,1 --gpu-mode peer"}
    single_row = {**base, "decode_tps": 90, "gpus": [{"name": "RTX 5090", "vram_gib": 32}], "engine_args": "--gpu 0"}
    (runs / "peer.json").write_text(json.dumps(peer_row))
    (runs / "single.json").write_text(json.dumps(single_row))

    p = _sample_probe()
    summary = match_baseline(p, tmp_path)
    assert summary.top_matches and all(m.gpu_mode == "peer" for m in summary.top_matches)

    p.gpu_plan["memory"]["verdict"] = "fits"
    summary_fit = match_baseline(p, tmp_path)
    assert summary_fit.top_matches and all(m.gpu_mode == "single" for m in summary_fit.top_matches)

    summary_none = match_baseline(p, tmp_path, gpu_mode_filter="split")
    assert summary_none.top_matches == [] and summary_none.expected_decode_tps == 0.0


def test_fitcache_pool_footprint():
    p = _sample_probe()
    fc = FitCache("bin/basalt", "/tmp/fake.basalt", p)
    cfg_on = {"gpu_topology": "pool", "kv": "int8", "max_context": 32768, "max_running": 8, "kv_pool": "on"}
    flags = config_to_server_flags(cfg_on, p)
    assert flags[flags.index("--gpu-mode") + 1] == "pool"
    assert flags[flags.index("--kv-pool") + 1] == "on"
    footprint = fc.footprint_flags_for(cfg_on, p)
    assert "--kv-pool" in footprint and "on" in footprint
    assert "--gpu-mode" not in footprint and "pool" not in footprint
    cfg_full = dict(cfg_on, kv_pool="full")
    assert fc.cache_key(cfg_on) != fc.cache_key(cfg_full)
    assert fc.cache_key(cfg_on) != fc.cache_key(dict(cfg_on, max_running=4))


def test_fitcache_pool_plans_each_card_and_rejects_engine_failures(tmp_path):
    p = _sample_probe()
    log = tmp_path / "args.log"
    ok_engine = tmp_path / "ok-engine"
    ok_engine.write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$@" >> "{log}"\n'
        'echo \'{"memory": {"verdict": "fits", "cards": [{"free": 2048, "used": 1024}]}}\'\n'
    )
    ok_engine.chmod(0o755)
    fc = FitCache(str(ok_engine), "/tmp/m.basalt", p)
    cfg = {"gpu_topology": "pool", "kv": "int8", "max_context": 32768, "max_running": 8, "kv_pool": "on"}
    verdict = fc.check(cfg)
    assert verdict.ok and verdict.verdict == "fits"
    lines = log.read_text().splitlines()
    assert lines.count("--gpu-plan") == 2
    assert "--gpu-mode" not in lines
    gpu_vals = [lines[i + 1] for i, tok in enumerate(lines) if tok == "--gpu"]
    assert gpu_vals == ["0", "1"]

    fail_engine = tmp_path / "fail-engine"
    fail_engine.write_text("#!/bin/sh\necho 'fatal: cannot load model' >&2\nexit 1\n")
    fail_engine.chmod(0o755)
    failed = FitCache(str(fail_engine), "/tmp/m.basalt", p).check({"kv": "int8", "max_context": 32768})
    assert not failed.ok and "cannot load model" in failed.why

    err_engine = tmp_path / "err-engine"
    err_engine.write_text('#!/bin/sh\necho \'{"error": "gpu-mode pool: expected peer, split or tensor"}\'\n')
    err_engine.chmod(0o755)
    errored = FitCache(str(err_engine), "/tmp/m.basalt", p).check({"kv": "int8", "max_context": 32768})
    assert not errored.ok and "gpu-mode pool" in errored.why


def test_instant_config_pin_validation_and_application(monkeypatch, tmp_path):
    p = _sample_probe()
    monkeypatch.setattr("tools.optimize.cli.probe_system", lambda *a, **k: p)
    model = tmp_path / "m.basalt"
    model.write_text("")
    engine = tmp_path / "engine"
    engine.write_text(
        '#!/bin/sh\n'
        'if [ "$1" = "config" ]; then exit 0; fi\n'
        'echo \'{"memory": {"verdict": "fits", "cards": []}}\'\n'
    )
    engine.chmod(0o755)
    out = tmp_path / "out.json"
    rc = main([str(model), "--instant-config", str(out), "--pin", "kv=fp16", "--engine-bin", str(engine)])
    assert rc == 0
    assert json.loads(out.read_text())["models"][0]["kv"] == "fp16"

    out_bad = tmp_path / "bad.json"
    rc_bad = main([str(model), "--instant-config", str(out_bad), "--pin", "bogus=1", "--no-fit-prune", "--engine-bin", str(engine)])
    assert rc_bad == 2 and not out_bad.exists()


def test_anchor_ignores_out_of_grid_baseline_values():
    p = _sample_probe()
    b = match_baseline(p, ROOT / "docs" / "community")
    b.anchor_config["kv"] = "nvfp4"
    factors = build_factor_space(p, b, USE_CASES["single"], min_kv="int8")
    inst = recommend_instant_config(p, b, USE_CASES["single"], min_kv="int8")
    anchor = _build_anchor(factors, {}, b, inst, p, USE_CASES["single"], 0)
    kv_levels = next(f for f in factors if f.name == "kv").levels
    assert anchor["kv"] in kv_levels


def test_nvidia_smi_hidden_cards_and_misassignment_guard(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    csv = (
        "0, NVIDIA GeForce RTX 5060 Ti, 16303, 15000, 4, 8, 180.00, 620.1\n"
        "1, NVIDIA GeForce RTX 5090, 32607, 30000, 5, 16, 575.00, 620.1\n"
    )
    hw = HardwareInfo(gpus=[GpuInfo(index=0, name="RTX 5090", arch="12.0", vram_mib=32607, smi_index=-1)])
    parse_nvidia_smi_csv(csv, hw)
    assert hw.gpus[0].free_vram_mib == 0 and hw.gpus[0].power_limit_w == 0.0

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    hw2 = HardwareInfo(gpus=[GpuInfo(index=0, name="RTX 5090", arch="12.0", vram_mib=32607, smi_index=-1)])
    parse_nvidia_smi_csv(csv, hw2)
    assert hw2.gpus[0].free_vram_mib == 30000 and hw2.gpus[0].power_limit_w == 575.0

    hw3 = HardwareInfo()
    parse_nvidia_smi_csv(csv, hw3)
    assert len(hw3.gpus) == 1
    assert hw3.gpus[0].name == "NVIDIA GeForce RTX 5090"
    assert hw3.gpus[0].index == 0 and hw3.gpus[0].smi_index == 1
    assert hw3.gpus[0].free_vram_mib == 30000
