"""Small-sample statistics for forge validation (no SciPy dependency).

Unit of analysis = one independently trained policy (training seed). Evaluation episodes are averaged
inside a seed before anything here sees them, so n is the number of training seeds per arm.

* Welch's t-test (unequal variances) with a t-based 95% CI of the mean difference (treatment - baseline).
* Mann-Whitney U (exact permutation p for small n, normal approximation with tie correction otherwise)
  as a rank-based robustness check.
* Holm-Bonferroni step-down correction across the baseline arms.
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Sequence

MIN_SEEDS_FOR_CLAIM = 5
ALPHA = 0.05


# ---- Student t distribution -------------------------------------------------------------------------------------

def _betacf(a: float, b: float, x: float) -> float:
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    front = math.exp(ln_front)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, df: float) -> float:
    if math.isinf(t):
        return 1.0 if t > 0 else 0.0
    x = df / (df + t * t)
    tail = 0.5 * _betainc(df / 2.0, 0.5, x)  # P(T > |t|)
    return 1.0 - tail if t > 0 else tail


def t_two_sided_p(t: float, df: float) -> float:
    if math.isinf(t):
        return 0.0
    return min(1.0, _betainc(df / 2.0, 0.5, df / (df + t * t)))


def t_ppf(q: float, df: float) -> float:
    """Quantile of the t distribution (bisection on the CDF; ample precision for CIs)."""
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---- Descriptives -----------------------------------------------------------------------------------------------

def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs)


def _var(xs: Sequence[float]) -> float:
    m = _mean(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def t_interval(values: Sequence[float], level: float = 0.95) -> Optional[Dict]:
    """t-based CI of a mean over independent training seeds (None when n < 2)."""
    n = len(values)
    if n < 2:
        return None
    m, se = _mean(values), math.sqrt(_var(values) / n)
    crit = t_ppf(0.5 + level / 2.0, n - 1)
    return {"lower": m - crit * se, "upper": m + crit * se, "level": level,
            "method": "t_interval", "unit": "independent_training_seed", "df": n - 1}


# ---- Welch t-test ------------------------------------------------------------------------------------------------

def welch(treatment: Sequence[float], baseline: Sequence[float], level: float = 0.95) -> Dict:
    """Welch t-test of (treatment - baseline). Returns estimate, t-CI, t, df and two-sided p."""
    nt, nb = len(treatment), len(baseline)
    if nt < 2 or nb < 2:
        return {"estimate": None, "confidence_interval": None, "t": None, "df": None, "p_value": None}
    diff = _mean(treatment) - _mean(baseline)
    vt, vb = _var(treatment) / nt, _var(baseline) / nb
    se2 = vt + vb
    if se2 <= 0.0:  # identical constants in both arms: no variability to test against
        same = abs(diff) < 1e-12
        ci = {"lower": diff, "upper": diff, "level": level, "method": "welch_t_interval",
              "unit": "independent_training_seed", "df": None}
        return {"estimate": diff, "confidence_interval": ci, "t": 0.0 if same else math.copysign(math.inf, diff),
                "df": None, "p_value": 1.0 if same else 0.0}
    se = math.sqrt(se2)
    df = se2 ** 2 / ((vt ** 2) / (nt - 1) + (vb ** 2) / (nb - 1))
    t = diff / se
    crit = t_ppf(0.5 + level / 2.0, df)
    ci = {"lower": diff - crit * se, "upper": diff + crit * se, "level": level,
          "method": "welch_t_interval", "unit": "independent_training_seed", "df": df}
    return {"estimate": diff, "confidence_interval": ci, "t": t, "df": df, "p_value": t_two_sided_p(t, df)}


# ---- Mann-Whitney U ---------------------------------------------------------------------------------------------

def _ranks(values: Sequence[float]) -> List[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def mann_whitney(treatment: Sequence[float], baseline: Sequence[float]) -> Dict:
    """Two-sided Mann-Whitney U. Exact (permutation) p when C(n1+n2, n1) <= 20k, else normal approximation."""
    n1, n2 = len(treatment), len(baseline)
    if n1 < 1 or n2 < 1:
        return {"u": None, "p_value": None, "method": None}
    pooled = list(treatment) + list(baseline)
    ranks = _ranks(pooled)
    u1 = sum(ranks[:n1]) - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    if math.comb(n1 + n2, n1) <= 20000:
        extreme = total = 0
        dev = abs(u1 - mu)
        for combo in itertools.combinations(range(n1 + n2), n1):
            u = sum(ranks[i] for i in combo) - n1 * (n1 + 1) / 2.0
            total += 1
            if abs(u - mu) >= dev - 1e-9:
                extreme += 1
        return {"u": u1, "p_value": extreme / total, "method": "exact_permutation"}
    n = n1 + n2
    counts: Dict[float, int] = {}
    for v in pooled:
        counts[v] = counts.get(v, 0) + 1
    tie = sum(c ** 3 - c for c in counts.values())
    sigma = math.sqrt(n1 * n2 / 12.0 * ((n + 1) - tie / (n * (n - 1)))) if n > 1 else 0.0
    if sigma == 0.0:
        return {"u": u1, "p_value": 1.0, "method": "normal_approximation"}
    z = (abs(u1 - mu) - 0.5) / sigma
    p = math.erfc(max(z, 0.0) / math.sqrt(2.0))
    return {"u": u1, "p_value": min(1.0, p), "method": "normal_approximation"}


# ---- Multiple comparisons ---------------------------------------------------------------------------------------

def holm_adjust(p_values: Dict[str, Optional[float]]) -> Dict[str, Optional[float]]:
    """Holm step-down adjusted p-values (monotone). Arms with no p-value stay None and are not counted."""
    items = sorted(((k, v) for k, v in p_values.items() if v is not None), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, Optional[float]] = {k: None for k in p_values}
    running = 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# ---- Arm comparison ---------------------------------------------------------------------------------------------

def compare_arm(treatment: Sequence[float], baseline: Sequence[float]) -> Dict:
    """Welch + Mann-Whitney for one baseline arm (raw difference treatment - baseline)."""
    w = welch(treatment, baseline)
    mw = mann_whitney(treatment, baseline)
    return {**w, "mann_whitney_u": mw["u"], "mann_whitney_p": mw["p_value"], "mann_whitney_method": mw["method"],
            "n_treatment": len(treatment), "n_baseline": len(baseline)}


def favorable(estimate: Optional[float], direction: str) -> bool:
    if estimate is None:
        return False
    return estimate < 0 if direction == "minimize" else estimate > 0


# ---- Treatment vs baseline arms ---------------------------------------------------------------------------------

def _scores(summary: Dict) -> List[float]:
    return [float(x["estimate"]) for x in (summary.get("per_training_seed") or []) if x.get("estimate") is not None]


def build_comparison(treatment: Dict, arms: Dict[str, Dict], direction: str = "maximize",
                     skipped: Optional[List[Dict]] = None) -> Dict:
    """Compare the treatment's per-seed fitness with every baseline arm.

    ``arms``: {arm_name: {"summary": <condition summary>, "fair": bool, "label": str}}. Fair arms gate ``claim_ready``;
    the untargeted ``default`` arm (fair=False) is reported as a reference only.

    The top-level keys (estimate, confidence_interval, paired_training_seeds, claim_ready, reason, comparable) describe
    the PRIMARY arm (the strongest comparable fair arm; the reference arm only when no fair arm could be compared),
    so older consumers keep working. Per-arm detail lives in ``arms``.
    """
    t_scores = _scores(treatment)
    entries: Dict[str, Dict] = {}
    for name, a in arms.items():
        b_scores = _scores(a["summary"])
        base = {"arm": name, "label": a.get("label", name), "fair": bool(a.get("fair")),
                "reference_only": not a.get("fair")}
        if not (treatment.get("comparable") and a["summary"].get("comparable")) or len(t_scores) < 2 or len(b_scores) < 2:
            entries[name] = {**base, "comparable": False, "estimate": None, "confidence_interval": None,
                             "p_value": None, "n_treatment": len(t_scores), "n_baseline": len(b_scores),
                             "baseline_estimate": a["summary"].get("estimate"),
                             "reason": "Needs complete evaluations on >= 2 training seeds in both arms."}
        else:
            entries[name] = {**base, "comparable": True, **compare_arm(t_scores, b_scores),
                             "baseline_estimate": _mean(b_scores), "treatment_estimate": _mean(t_scores)}
    comparable = [k for k, e in entries.items() if e["comparable"]]
    adj = holm_adjust({k: entries[k]["p_value"] for k in comparable})
    adj_mw = holm_adjust({k: entries[k]["mann_whitney_p"] for k in comparable})
    for k in comparable:
        e = entries[k]
        e["p_adjusted"], e["mann_whitney_p_adjusted"] = adj[k], adj_mw[k]
        fav = favorable(e["estimate"], direction)
        e["beats"] = bool(fav and adj[k] is not None and adj[k] < ALPHA)
        e["worse"] = bool(e["estimate"] is not None and not fav and e["estimate"] != 0 and adj[k] is not None and adj[k] < ALPHA)
        e["rank_test_agrees"] = bool(fav and adj_mw[k] is not None and adj_mw[k] < ALPHA)

    fair_ok = [k for k in comparable if entries[k]["fair"]]
    if fair_ok:  # strongest fair baseline = the one with the best mean in the goal direction
        primary = (min if direction == "minimize" else max)(fair_ok, key=lambda k: entries[k]["baseline_estimate"])
    elif comparable:
        primary = comparable[0]
    else:
        primary = next(iter(entries), None)

    required = {"fitness_direct"} | {k for k, e in entries.items() if e["fair"]}
    blockers: List[str] = []
    if treatment.get("failed_training_seeds") or treatment.get("missing_training_seeds") or treatment.get("incomplete_training_seeds"):
        blockers.append("some treatment training seeds failed, are missing or incomplete")
    if len(t_scores) < MIN_SEEDS_FOR_CLAIM:
        blockers.append(f"only {len(t_scores)} treatment training seeds (need >= {MIN_SEEDS_FOR_CLAIM})")
    for k in sorted(required):
        e = entries.get(k)
        if e is None:
            blockers.append(f"fair baseline arm '{k}' was not run")
            continue
        a_sum = arms[k]["summary"]
        if a_sum.get("failed_training_seeds") or a_sum.get("missing_training_seeds") or a_sum.get("incomplete_training_seeds"):
            blockers.append(f"some '{k}' training seeds failed, are missing or incomplete")
        if not e["comparable"]:
            blockers.append(f"'{k}' arm could not be compared")
        elif e["n_baseline"] < MIN_SEEDS_FOR_CLAIM:
            blockers.append(f"only {e['n_baseline']} '{k}' training seeds (need >= {MIN_SEEDS_FOR_CLAIM})")
        elif not e["beats"]:
            blockers.append(f"treatment does not beat '{k}' after Holm correction"
                            f" (adjusted p={e['p_adjusted']:.3f}, difference {e['estimate']:+.3g})")
    claim_ready = not blockers
    prim = entries.get(primary) if primary else None
    top = {
        "comparable": bool(prim and prim["comparable"]),
        "estimate": prim["estimate"] if prim else None,
        "confidence_interval": prim["confidence_interval"] if prim else None,
        "paired_training_seeds": len(t_scores),
        "claim_ready": claim_ready,
        "method": "welch_t + mann_whitney_u, Holm-corrected across baseline arms; unit = training seed",
        "primary_arm": primary,
        "primary_is_reference": bool(prim and not prim["fair"]),
        "arms": entries,
        "claim_blockers": blockers,
        "skipped_arms": list(skipped or []),
        "reason": ("Welch t-test of per-training-seed fitness (treatment minus baseline); 95% CI is t-based."
                   if prim and prim["comparable"] else
                   "Comparison requires complete evaluations on the same planned training seeds in both arms."),
    }
    return top
