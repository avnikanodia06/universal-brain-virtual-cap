"""Across-subject inference utilities (Wilcoxon signed-rank, paired t, bootstrap CI, Holm-Bonferroni)."""
from __future__ import annotations

import numpy as np
from scipy.stats import ttest_rel, wilcoxon


def summarize_across_subjects(
    vals: dict[str, float],
    ref_vals: dict[str, float] | None = None,
    n_boot: int = 5000,
    seed: int = 42,
) -> dict:
    """Summarize per-subject scores treating the human subject as the unit of inference."""
    subs = sorted(vals.keys())
    a = np.array([vals[s] for s in subs], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boots = [float(np.mean(rng.choice(a, size=len(a), replace=True))) for _ in range(n_boot)]
    out = {
        "n_subjects": len(a),
        "mean": round(float(np.mean(a)), 4),
        "sd": round(float(np.std(a, ddof=1)), 4),
        "subj_ci95": [round(float(np.percentile(boots, 2.5)), 4), round(float(np.percentile(boots, 97.5)), 4)],
        "per_sub": {s: round(float(vals[s]), 4) for s in subs},
    }
    if ref_vals is not None:
        b = np.array([ref_vals[s] for s in subs], dtype=np.float64)
        diff = a - b
        _, w_p = wilcoxon(diff, alternative="two-sided") if np.any(diff != 0) else (0.0, 1.0)
        _, t_p = ttest_rel(a, b)
        out["vs_ref"] = {
            "mean_delta": round(float(np.mean(diff)), 4),
            "n_improved": f"{int(np.sum(diff > 0))}/{len(diff)}",
            "wilcoxon_p": float(f"{w_p:.6g}"),
            "paired_t_p": float(f"{t_p:.6g}"),
        }
    return out


def holm_bonferroni(pvals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error correction."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * pvals[idx])
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(f"{x:.6g}") for x in adj]


def above_chance_margin(score: float, ceiling: float, chance: float = 0.5) -> float:
    """Share of above-chance ceiling recovered: (score - chance) / (ceiling - chance)."""
    denom = ceiling - chance
    if denom <= 0:
        return float("nan")
    return (score - chance) / denom
