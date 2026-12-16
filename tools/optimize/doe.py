"""Design of Experiments (Morris screening, Taguchi orthogonal arrays, refinement, Pareto)."""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from .factors import Factor

# Verified Taguchi orthogonal arrays (0-indexed level integers).
# L4(2^3), L8(2^7), L9(3^4), L12(2^11), L16(4^5), L25(5^6), L27(3^13)
def _l4() -> np.ndarray:
    return np.array([[0, 0, 0], [0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=int)


def _l8() -> np.ndarray:
    rows = []
    for a in range(2):
        for b in range(2):
            for c in range(2):
                rows.append([a, b, a ^ b, c, a ^ c, b ^ c, a ^ b ^ c])
    return np.array(rows, dtype=int)


def _l9() -> np.ndarray:
    rows = []
    for a in range(3):
        for b in range(3):
            rows.append([a, b, (a + b) % 3, (a + 2 * b) % 3])
    return np.array(rows, dtype=int)


def _l12() -> np.ndarray:
    # Paley construction for Hadamard H12 (11 columns of 2 levels)
    row0 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    base = [1, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1]
    rows = [row0]
    for s in range(11):
        rows.append([base[(j - s) % 11] for j in range(11)])
    return np.array(rows, dtype=int)


def _l16_4() -> np.ndarray:
    # GF(4) construction: 5 columns of 4 levels
    add = [[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]]
    mul = [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]]
    rows = []
    for a in range(4):
        for b in range(4):
            rows.append([a, b, add[a][b], add[a][mul[2][b]], add[a][mul[3][b]]])
    return np.array(rows, dtype=int)


def _l25() -> np.ndarray:
    rows = []
    for a in range(5):
        for b in range(5):
            rows.append([a, b, (a + b) % 5, (a + 2 * b) % 5, (a + 3 * b) % 5, (a + 4 * b) % 5])
    return np.array(rows, dtype=int)


def _l27() -> np.ndarray:
    rows = []
    for a in range(3):
        for b in range(3):
            for c in range(3):
                rows.append([
                    a, b, c,
                    (a + b) % 3, (a + 2 * b) % 3,
                    (a + c) % 3, (a + 2 * c) % 3,
                    (b + c) % 3, (b + 2 * c) % 3,
                    (a + b + c) % 3, (a + b + 2 * c) % 3,
                    (a + 2 * b + c) % 3, (a + 2 * b + 2 * c) % 3,
                ])
    return np.array(rows, dtype=int)


ARRAYS: dict[str, tuple[tuple[int, ...], Callable[[], np.ndarray]]] = {
    "L4": ((2, 3), _l4),
    "L8": ((2, 7), _l8),
    "L9": ((3, 4), _l9),
    "L12": ((2, 11), _l12),
    "L16": ((4, 5), _l16_4),
    "L25": ((5, 6), _l25),
    "L27": ((3, 13), _l27),
}


def verify_orthogonality(arr: np.ndarray) -> bool:
    """Check equal level frequency per column and equal pair counts for every column pair."""
    n_rows, n_cols = arr.shape
    for c in range(n_cols):
        vals, counts = np.unique(arr[:, c], return_counts=True)
        if len(set(counts.tolist())) != 1:
            return False
    for c1 in range(n_cols):
        for c2 in range(c1 + 1, n_cols):
            k1 = len(np.unique(arr[:, c1]))
            k2 = len(np.unique(arr[:, c2]))
            pairs = list(zip(arr[:, c1].tolist(), arr[:, c2].tolist()))
            expected = n_rows // (k1 * k2)
            if len(pairs) != expected * k1 * k2:
                return False
            counts: dict[tuple[int, int], int] = {}
            for p in pairs:
                counts[p] = counts.get(p, 0) + 1
            if len(counts) != k1 * k2 or any(v != expected for v in counts.values()):
                return False
    return True


def verify_mapped_orthogonality(factors: list[Factor], configs: list[dict[str, Any]]) -> bool:
    """Check equal level counts and equal pair counts on the mapped configs, not only the raw array."""
    if not configs:
        return True
    varying: list[Factor] = []
    for f in factors:
        vals = {str(c.get(f.name)) for c in configs if f.name in c}
        if len(vals) > 1:
            varying.append(f)
    n_rows = len(configs)
    for f in varying:
        counts: dict[str, int] = {}
        for c in configs:
            key = str(c.get(f.name))
            counts[key] = counts.get(key, 0) + 1
        if len(set(counts.values())) != 1:
            return False
    for i, f1 in enumerate(varying):
        for f2 in varying[i + 1:]:
            k1 = len({str(c.get(f1.name)) for c in configs})
            k2 = len({str(c.get(f2.name)) for c in configs})
            if n_rows % (k1 * k2) != 0:
                return False
            expected = n_rows // (k1 * k2)
            pairs: dict[tuple[str, str], int] = {}
            for c in configs:
                key = (str(c.get(f1.name)), str(c.get(f2.name)))
                pairs[key] = pairs.get(key, 0) + 1
            if len(pairs) != k1 * k2 or any(v != expected for v in pairs.values()):
                return False
    return True


def select_orthogonal_array(
    factors: list[Factor],
    max_levels: int | None = None,
    defaults: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Select the smallest compatible orthogonal array and map to unique configs."""
    active = [f for f in factors if len(f.levels) > 1]
    pinned = {f.name: f.levels[0] for f in factors if len(f.levels) == 1}
    if not active:
        return "SINGLE", [pinned]

    if max_levels is not None:
        max_levels = max(2, max_levels)
    targets = [min(len(f.levels), max_levels) if max_levels is not None else len(f.levels) for f in active]
    min_target = min(targets)
    n_f = len(active)

    compatible: list[tuple[str, int, int, np.ndarray]] = []
    for name, ((col_levels, max_cols), builder) in ARRAYS.items():
        if col_levels <= min_target:
            compatible.append((name, col_levels, max_cols, builder()))
    if not compatible:
        raise ValueError(f"no orthogonal array supports {min_target}-level factors")

    covering = [x for x in compatible if x[2] >= n_f]
    if covering:
        best_col_levels = max(x[1] for x in covering)
        pool = [x for x in covering if x[1] == best_col_levels]
        pool.sort(key=lambda x: (x[3].shape[0], x[0]))
    else:
        best_max_cols = max(x[2] for x in compatible)
        pool = [x for x in compatible if x[2] == best_max_cols]
        best_col_levels = max(x[1] for x in pool)
        pool = [x for x in pool if x[1] == best_col_levels]
        pool.sort(key=lambda x: (x[3].shape[0], x[0]))
    oa_name, _, _, mat = pool[0]

    defs = defaults or {}
    n_cols = mat.shape[1]
    swept = active[:n_cols]
    overflow = active[n_cols:]
    for f in overflow:
        pinned[f.name] = defs[f.name] if f.name in defs and defs[f.name] in f.levels else f.levels[0]

    # Pick levels: center-outward around known default for categoricals (so peer/int8 aren't dropped),
    # endpoint-preserving spread for wide numeric ladders (e.g. max_context).
    col_maps: list[list[Any]] = []
    for c, f in enumerate(swept):
        col_k = int(mat[:, c].max()) + 1
        lvls = f.levels
        if len(lvls) < col_k:
            raise ValueError(f"orthogonal array column has {col_k} levels but factor {f.name} has {len(lvls)}")
        if len(lvls) > col_k:
            is_numeric_ladder = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in lvls)
            if not is_numeric_ladder:
                center = lvls.index(defs[f.name]) if f.name in defs and defs[f.name] in lvls else min(1, len(lvls) - 1)
                picked_idx = [center]
                step = 1
                while len(picked_idx) < col_k:
                    if center - step >= 0 and len(picked_idx) < col_k:
                        picked_idx.append(center - step)
                    if center + step < len(lvls) and len(picked_idx) < col_k:
                        picked_idx.append(center + step)
                    step += 1
                picked_idx.sort()
                col_maps.append([lvls[i] for i in picked_idx])
            else:
                idxs = [round(j * (len(lvls) - 1) / (col_k - 1)) for j in range(col_k)]
                col_maps.append([lvls[i] for i in idxs])
        else:
            col_maps.append(list(lvls))

    configs: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in range(mat.shape[0]):
        cfg = dict(pinned)
        for c, f in enumerate(swept):
            cfg[f.name] = col_maps[c][int(mat[r, c])]
        sig = str(sorted(cfg.items()))
        if sig not in seen:
            seen.add(sig)
            configs.append(cfg)
    if not verify_mapped_orthogonality(factors, configs):
        raise ValueError(f"{oa_name} does not give an orthogonal design for these factors")
    return oa_name, configs


@dataclass
class MainEffect:
    factor: str
    level_means: dict[str, float]
    delta: float
    best_level: Any


def taguchi_main_effects(
    factors: list[Factor],
    trials: list[dict[str, Any]],
    metric_key: str = "tg_tps",
    ridge_alpha: float = 1e-3,
) -> tuple[list[MainEffect], dict[str, Any]]:
    ok_trials = [t for t in trials if t.get("status") == "OK" and float(t.get(metric_key, 0) or 0) > 0]
    effects: list[MainEffect] = []
    predicted: dict[str, Any] = {}

    active = [f for f in factors if len(f.levels) > 1]
    for f in factors:
        if len(f.levels) == 1:
            predicted[f.name] = f.levels[0]

    # Fit ridge-regularized additive model on one-hot factor indicators to avoid survivorship bias
    # when FitCache/OOM prunes infeasible rows.
    adjusted: dict[tuple[str, str], float] = {}
    if len(ok_trials) >= 3 and active:
        col_map: list[tuple[str, str]] = []
        col_idx: dict[tuple[str, str], int] = {}
        for f in active:
            for lvl in f.levels:
                key = (f.name, str(lvl))
                col_idx[key] = len(col_map)
                col_map.append(key)
        n_rows = len(ok_trials)
        n_cols = 1 + len(col_map)
        X = np.zeros((n_rows, n_cols), dtype=float)
        y = np.zeros(n_rows, dtype=float)
        X[:, 0] = 1.0
        for r, t in enumerate(ok_trials):
            y[r] = float(t[metric_key])
            cfg = t.get("config") or {}
            for f in active:
                if f.name in cfg:
                    idx = col_idx.get((f.name, str(cfg[f.name])))
                    if idx is not None:
                        X[r, 1 + idx] = 1.0
        xtx = X.T @ X
        reg = np.eye(n_cols, dtype=float) * ridge_alpha
        reg[0, 0] = 0.0
        try:
            beta = np.linalg.solve(xtx + reg, X.T @ y)
        except np.linalg.LinAlgError:
            beta = np.linalg.lstsq(X, y, rcond=None)[0]
        base = float(np.mean(y))
        for f in active:
            obs_coefs = []
            for lvl in f.levels:
                idx = col_idx[(f.name, str(lvl))]
                if np.any(X[:, 1 + idx] > 0):
                    obs_coefs.append(float(beta[1 + idx]))
            c_mean = (sum(obs_coefs) / len(obs_coefs)) if obs_coefs else 0.0
            for lvl in f.levels:
                idx = col_idx[(f.name, str(lvl))]
                if np.any(X[:, 1 + idx] > 0):
                    adjusted[(f.name, str(lvl))] = base + (float(beta[1 + idx]) - c_mean)

    for f in active:
        by_lvl: dict[str, list[float]] = {}
        raw_by_str: dict[str, Any] = {}
        for lvl in f.levels:
            by_lvl[str(lvl)] = []
            raw_by_str[str(lvl)] = lvl
        for t in ok_trials:
            cfg = t.get("config") or {}
            if f.name in cfg:
                k = str(cfg[f.name])
                if k in by_lvl:
                    by_lvl[k].append(float(t[metric_key]))
        means = {
            k: (round(adjusted[(f.name, k)], 3) if (f.name, k) in adjusted else (sum(vs) / len(vs) if vs else 0.0))
            for k, vs in by_lvl.items()
        }
        nonzero = [v for v in means.values() if v > 0]
        delta = (max(nonzero) - min(nonzero)) if len(nonzero) >= 2 else 0.0
        best_k = max(means.items(), key=lambda kv: kv[1])[0]
        best_val = raw_by_str[best_k] if means[best_k] > 0 else f.levels[0]
        predicted[f.name] = best_val
        effects.append(MainEffect(factor=f.name, level_means=means, delta=round(delta, 3), best_level=best_val))

    effects.sort(key=lambda e: -e.delta)
    return effects, predicted


def generate_morris_design(
    factors: list[Factor],
    trajectories: int = 4,
    seed: int = 42,
) -> tuple[list[list[dict[str, Any]]], list[dict[str, Any]]]:
    """Generate r OAT trajectories over discrete factor levels."""
    rng = random.Random(seed)
    active = [f for f in factors if len(f.levels) > 1]
    pinned = {f.name: f.levels[0] for f in factors if len(f.levels) == 1}
    if not active:
        return [[pinned]], [pinned]

    traj_list: list[list[dict[str, Any]]] = []
    unique: list[dict[str, Any]] = []
    seen: set[str] = set()

    for _ in range(trajectories):
        cur = dict(pinned)
        for f in active:
            cur[f.name] = rng.choice(f.levels)
        t_points = [dict(cur)]
        order = list(active)
        rng.shuffle(order)
        for f in order:
            choices = [lv for lv in f.levels if lv != cur[f.name]]
            cur = dict(cur)
            cur[f.name] = rng.choice(choices)
            t_points.append(dict(cur))
        traj_list.append(t_points)
        for pt in t_points:
            sig = str(sorted(pt.items()))
            if sig not in seen:
                seen.add(sig)
                unique.append(pt)
    return traj_list, unique


@dataclass
class MorrisEffect:
    factor: str
    mu_star: float
    mu: float
    sigma: float
    n_effects: int = 0


def analyze_morris(
    factors: list[Factor],
    trajectories: list[list[dict[str, Any]]],
    results_by_sig: dict[str, dict[str, Any]],
    metric_key: str = "tg_tps",
) -> list[MorrisEffect]:
    active = [f for f in factors if len(f.levels) > 1]
    ee_map: dict[str, list[float]] = {f.name: [] for f in active}

    for traj in trajectories:
        for i in range(len(traj) - 1):
            c0, c1 = traj[i], traj[i + 1]
            changed = [f.name for f in active if c0.get(f.name) != c1.get(f.name)]
            if len(changed) != 1:
                continue
            fname = changed[0]
            r0 = results_by_sig.get(str(sorted(c0.items())))
            r1 = results_by_sig.get(str(sorted(c1.items())))
            if not r0 or not r1 or r0.get("status") != "OK" or r1.get("status") != "OK":
                continue
            y0 = float(r0.get(metric_key, 0) or 0)
            y1 = float(r1.get(metric_key, 0) or 0)
            ee_map[fname].append(y1 - y0)

    out: list[MorrisEffect] = []
    for f in active:
        ees = ee_map[f.name]
        if not ees:
            out.append(MorrisEffect(factor=f.name, mu_star=0.0, mu=0.0, sigma=0.0, n_effects=0))
            continue
        arr = np.array(ees, dtype=float)
        out.append(
            MorrisEffect(
                factor=f.name,
                mu_star=round(float(np.mean(np.abs(arr))), 3),
                mu=round(float(np.mean(arr)), 3),
                sigma=round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 3),
                n_effects=len(ees),
            )
        )
    out.sort(key=lambda e: -e.mu_star)
    return out


def detect_out_of_bounds(factors: list[Factor], trials: list[dict[str, Any]]) -> dict[str, list[Any]]:
    """Mark a level OOB if >=2 trials touched it and 100% failed, unless another failing level explains all of them."""
    fail_statuses = {"OOM", "ERROR", "SIGNAL", "SKIP_PRED"}
    cands: dict[tuple[str, Any], list[dict[str, Any]]] = {}
    for f in factors:
        if len(f.levels) <= 1:
            continue
        for lvl in f.levels:
            touched = [t for t in trials if (t.get("config") or {}).get(f.name) == lvl]
            if len(touched) >= 2 and all(t.get("status") in fail_statuses for t in touched):
                cands[(f.name, lvl)] = touched

    oob: dict[str, list[Any]] = {}
    for f in factors:
        if len(f.levels) <= 1:
            continue
        bad_levels: list[Any] = []
        for lvl in f.levels:
            touched = cands.get((f.name, lvl))
            if not touched:
                continue
            explained_by_other = any(
                of != f.name
                and len(ot) > len(touched)
                and all((t.get("config") or {}).get(of) == ol for t in touched)
                for (of, ol), ot in cands.items()
            )
            if not explained_by_other:
                bad_levels.append(lvl)
        if 0 < len(bad_levels) < len(f.levels):
            oob[f.name] = bad_levels
    return oob


def narrow_factors(
    factors: list[Factor],
    effects: list[MainEffect],
    oob: dict[str, list[Any]],
) -> list[Factor]:
    """Drop OOB levels and narrow wide factors around top-2 levels."""
    eff_map = {e.factor: e for e in effects}
    narrowed: list[Factor] = []
    for f in factors:
        bad = set(str(x) for x in oob.get(f.name, []))
        kept = [lv for lv in f.levels if str(lv) not in bad]
        if not kept:
            kept = list(f.levels)
        eff = eff_map.get(f.name)
        if eff and len(kept) >= 4:
            ranked = sorted(kept, key=lambda lv: eff.level_means.get(str(lv), 0.0), reverse=True)
            kept = ranked[:3]
        narrowed.append(Factor(f.name, kept, f.footprint_relevant, f.description, f.lossy))
    return narrowed


def pareto_frontier(
    trials: list[dict[str, Any]],
    x_key: str = "context",
    y_key: str = "tg_tps",
) -> list[dict[str, Any]]:
    ok = [t for t in trials if t.get("status") == "OK" and float(t.get(y_key, 0) or 0) > 0]
    ok.sort(key=lambda t: (-float(t.get(x_key, 0) or 0), -float(t.get(y_key, 0) or 0)))
    frontier: list[dict[str, Any]] = []
    best_y = -math.inf
    for t in ok:
        y = float(t.get(y_key, 0) or 0)
        if y > best_y:
            frontier.append(t)
            best_y = y
    frontier.sort(key=lambda t: float(t.get(x_key, 0) or 0))
    return frontier


def meets_targets(
    trial: dict[str, Any],
    *,
    target_tps: float = 0.0,
    target_pp_tps: float = 0.0,
    target_ctx: int = 0,
    min_stream_tps: float = 0.0,
) -> bool:
    if trial.get("status") != "OK":
        return False
    if target_tps > 0 and float(trial.get("tg_tps", 0) or 0) < target_tps:
        return False
    if target_pp_tps > 0 and float(trial.get("pp_tps", 0) or 0) < target_pp_tps:
        return False
    if target_ctx > 0 and int(trial.get("context", 0) or 0) < target_ctx:
        return False
    if min_stream_tps > 0 and float(trial.get("min_stream_tps", trial.get("tg_tps", 0)) or 0) < min_stream_tps:
        return False
    return True
