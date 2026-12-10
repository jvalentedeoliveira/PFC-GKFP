"""Choose the interpretability example of Sec. 5.5 by the criteria stated in the paper.

Among the data sets whose attributes have documented names and units, and the runs in which the PFC was at least
as accurate as the mean of the six compared methods and had at most 12 conditions, take the rule base with the
largest coverage minus mean maximum similarity of its membership functions (interp_cv/semantic.csv).

python select_example.py RESULTS_CV_DIR SEMANTIC_CSV
"""
import sys
import numpy as np
import pandas as pd
import analyze as A
from interpret_cv import NAMED

SIX = ["PFC", "SFC", "Chi", "KNN", "SVM", "DT"]


def main(resdir, semantic_csv):
    R = A.load_all(resdir)
    sem = pd.read_csv(semantic_csv)
    rows = []
    for name in NAMED:
        for r, run in enumerate(R[name]["runs"]):
            accs = [run["sel"][m]["test"]["acc"] for m in SIX]
            t = run["sel"]["PFC"]["test"]
            rows.append(dict(dataset=name, run=r, pfc=accs[0], mean6=np.mean(accs), cond=t["n_cond"], rules=t["n_rules"]))
    cand = pd.DataFrame(rows).merge(sem[sem.method == "PFC"][["dataset", "run", "coverage", "sim"]], on=["dataset", "run"])
    ok = cand[(cand.pfc >= cand.mean6) & (cand.cond <= 12)].copy()
    ok["score"] = ok.coverage - ok.sim
    ok = ok.sort_values("score", ascending=False)
    print(f"{len(cand)} candidate rule bases, {len(ok)} eligible")
    print(ok.head(5).round(3).to_string(index=False))
    best = ok.iloc[0]
    print(f"selected: {best.dataset}, run index {int(best.run)} (run {int(best.run) + 1})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
