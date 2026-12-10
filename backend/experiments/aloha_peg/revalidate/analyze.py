"""Peg re-validation stats: winner vs each arm, Welch t (as the forge does), on fresh seeds alone and on all 10."""
import json
from pathlib import Path
from scipy import stats
HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "runs" / "aloha_peg" / "revalidate"
arms = json.loads((HERE / "arms.json").read_text())["arms"]
vals = {}
for arm, a in arms.items():
    new = []
    for d in sorted((OUT / arm).glob("s*")):
        r = d / "result.json"
        if r.exists():
            new.append((json.loads(r.read_text()).get("fitness") or {}).get("mean"))
    vals[arm] = {"old": [v for v in a["old"].values()], "new": [v for v in new if v is not None]}
for arm, v in vals.items():
    print(f"{arm:15s} forge seeds {v['old']}  fresh seeds {v['new']}")
for scope in ("new", "all"):
    w = vals["reach_socket"]["new"] + (vals["reach_socket"]["old"] if scope == "all" else [])
    for arm in ("fitness_direct", "default"):
        b = vals[arm]["new"] + (vals[arm]["old"] if scope == "all" else [])
        if len(w) > 1 and len(b) > 1:
            t, p = stats.ttest_ind(w, b, equal_var=False)
            u = stats.mannwhitneyu(w, b, alternative="two-sided")
            print(f"[{scope}] winner {sum(w)/len(w):.3f} (n={len(w)}) vs {arm} {sum(b)/len(b):.3f} (n={len(b)}): "
                  f"Welch p={p:.4f}, Mann-Whitney p={u.pvalue:.4f}")
print("(2 comparisons per scope: Holm-adjust by doubling the smaller p if needed)")
