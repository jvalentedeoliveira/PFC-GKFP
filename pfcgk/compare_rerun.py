"""Compare a rerun of PFC-R (rerun_pfcr.py output) with the stored results, and build a results folder in which the
PFC-R entries are those of the rerun and everything else is stored, so that make_tables.py can recompute the
paper's tables and statistics from the rerun.

python compare_rerun.py STORED_DIR RERUN_DIR MERGED_OUT_DIR
then: python make_tables.py MERGED_OUT_DIR ../results/figs REPORT_OUT_DIR
"""
import os
import sys
import json
import pickle
import numpy as np
import run_experiment as E


def main(stored, rerun, out):
    os.makedirs(out, exist_ok=True)
    tot = dict(rows=0, rows_same=0, sel=0, sel_same=0, test_same=0)
    per = {}
    acc_s, acc_r = [], []
    for name in E.NAMES:
        S = pickle.load(open(os.path.join(stored, name + ".pkl"), "rb"))
        R = pickle.load(open(os.path.join(rerun, name + ".pkl"), "rb"))
        d = dict(rows=0, rows_same=0, sel=0, sel_same=0, test_same=0)
        for rs, rr in zip(S["runs"], R["runs"]):
            assert rs["run"] == rr["run"] and tuple(rs["n"]) == tuple(rr["n"])
            vs = {c: a for c, a in rs["val"] if c[0] == "PFCR"}
            vr = {c: a for c, a in rr["val"] if c[0] == "PFCR"}
            d["rows"] += len(vs)
            d["rows_same"] += sum(1 for c, a in vs.items() if c in vr and vr[c] == a)
            for v in ("PFCR", "PFCR-nomerge", "PFCR-noft", "PFCR-rho0", "PFCR-GK", "PFCR-fisher"):
                d["sel"] += 1
                d["sel_same"] += tuple(rs["sel"][v]["cfg"]) == tuple(rr["sel"][v]["cfg"])
                d["test_same"] += rs["sel"][v]["test"]["acc"] == rr["sel"][v]["test"]["acc"]
            # merged: rerun PFC-R entries (all PFCR* except the all-data ablation, which was not rerun)
            for k, v in rr["sel"].items():
                if k == "PFCR" or k.startswith(("PFCR-", "PFCR@")):
                    rs["sel"][k] = v
            rs["val"] = [(c, a) for c, a in rs["val"] if c[0] != "PFCR"] + [(c, a) for c, a in rr["val"] if c[0] == "PFCR"]
        acc_s.append(np.mean([r["sel"]["PFCR"]["test"]["acc"] for r in pickle.load(open(os.path.join(stored, name + ".pkl"), "rb"))["runs"]]))
        acc_r.append(np.mean([r["sel"]["PFCR"]["test"]["acc"] for r in R["runs"]]))
        pickle.dump(S, open(os.path.join(out, name + ".pkl"), "wb"))
        per[name] = d
        for k in tot:
            tot[k] += d[k]
    res = dict(total=tot, share_rows=tot["rows_same"] / tot["rows"], share_sel=tot["sel_same"] / tot["sel"],
               share_test=tot["test_same"] / tot["sel"], mean_acc_stored=float(np.mean(acc_s)),
               mean_acc_rerun=float(np.mean(acc_r)),
               datasets_same_mean_acc=int(sum(abs(a - b) < 1e-12 for a, b in zip(acc_s, acc_r))),
               datasets_with_changed_selection=sorted(n for n, d in per.items() if d["sel_same"] < d["sel"]),
               per_dataset=per)
    json.dump(res, open(os.path.join(out, "comparison.json"), "w"), indent=1)
    return res


if __name__ == "__main__":
    r = main(*sys.argv[1:4])
    print(json.dumps({k: v for k, v in r.items() if k != "per_dataset"}, indent=1))
