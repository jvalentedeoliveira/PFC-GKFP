"""Fuzzy-set measures of Section 5.5: PFC-R (and PFC-R without merging) against the two-phase GKFP design and SFC.

Per-data-set means over the 10 runs; Wilcoxon signed-rank tests over the 30 data sets.
python compare_sets.py SEMANTIC_PFCR_CSV SEMANTIC_BASELINES_CSV OUT_JSON
"""
import sys
import json
import pandas as pd
from scipy import stats


def main(sem_pfcr, sem_ho3, out):
    t = pd.read_csv(sem_pfcr)
    s = pd.read_csv(sem_ho3)
    p = t[t.method == "PFCR"].groupby("dataset")[["sim", "coverage", "sets", "out"]].mean()
    nm = t[t.method == "PFCR-nomerge"].groupby("dataset")[["sim", "coverage", "sets", "out"]].mean()
    tp = t[t.method == "PFCR"]
    K = dict(pfcr={c: float(p[c].mean()) for c in p}, nomerge={c: float(nm[c].mean()) for c in nm},
             share_with_out_set=float((tp.out > 0).mean()),
             merge_p=dict(sets=float(stats.wilcoxon(p.sets, nm.sets).pvalue), sim=float(stats.wilcoxon(p.sim, nm.sim).pvalue)))
    for m in ("PFC", "SFC"):
        q = s[s.method == m].groupby("dataset")[["sim", "coverage"]].mean().loc[p.index]
        K[m] = dict(sim=float(q.sim.mean()), coverage=float(q.coverage.mean()),
                    p_sim=float(stats.wilcoxon(p.sim, q.sim).pvalue), p_cov=float(stats.wilcoxon(p.coverage, q.coverage).pvalue))
    K["p_sim_max"] = max(K["PFC"]["p_sim"], K["SFC"]["p_sim"])
    K["p_cov_max"] = max(K["PFC"]["p_cov"], K["SFC"]["p_cov"])
    json.dump(K, open(out, "w"), indent=1)
    return K


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:4]), indent=1))
