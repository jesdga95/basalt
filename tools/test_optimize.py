"""Tests for tools/optimize and bin/basalt-optimize."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

from tools.optimize.baselines import match_baseline
from tools.optimize.cli import discover_models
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
    verify_orthogonality,
)
from tools.optimize.drivers import probe_context_ceiling, validate_measurements
from tools.optimize.factors import (
    USE_CASES,
    Factor,
    FitCache,
    build_factor_space,
    config_to_basalt_config,
    config_to_engine_flags,
    recommend_instant_config,
)
from tools.optimize.probe import (
    GpuInfo,
    HardwareInfo,
    PackInfo,
    ProbeResult,
    _detect_quant,
    _kv_by_suffix,
    _lookup_models_json_max_context,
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
    if not launcher.is_file():
        return
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        d = Path(td).resolve()
        (d / "m.basalt").write_text("")
        out = d / "argv.txt"
        stub = d / "py"
        stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{out}"\n')
        stub.chmod(0o755)
        r = subprocess.run([str(launcher), "m.basalt", "--python", str(stub), "--run"], cwd=d, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        argv = out.read_text().splitlines()
        assert argv[:2] == ["-m", "tools.optimize"]
        assert "--engine-bin" in argv and "--bench-bin" in argv
        assert str(d / "m.basalt") in argv

        r2 = subprocess.run([str(launcher), "--models", "m.basalt", "--python", str(stub), "--run"], cwd=d, capture_output=True, text=True)
        assert r2.returncode == 0, r2.stderr
        argv2 = out.read_text().splitlines()
        assert "--model" in argv2 and str(d / "m.basalt") in argv2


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
    dense_meta = {"tensors": {"w": {"type": "NVFP4_PLANES", "bytes": 1000}, "emb": {"type": "BF16", "bytes": 5000}}}
    assert _detect_quant(FakeMF(["gguf"]), dense_meta, Path("m.basalt")) == "NVFP4"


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


def test_discover_models_instant_config_and_nvidia_smi():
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
