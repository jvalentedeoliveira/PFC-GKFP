"""Add the all-data initialization ablation (run_pfcr_all.py) to the PFC-R results (run_pfcr.py + safeguard).

python merge_all_init.py PFCR_DIR PFCR_ALL_DIR OUT_DIR
"""
import os
import sys
import pickle


def main(pdir, adir, out):
    os.makedirs(out, exist_ok=True)
    for f in sorted(os.listdir(pdir)):
        if not f.endswith(".pkl"):
            continue
        res = pickle.load(open(os.path.join(pdir, f), "rb"))
        alt = pickle.load(open(os.path.join(adir, f), "rb"))
        for run, ra in zip(res["runs"], alt["runs"]):
            assert run["run"] == ra["run"]
            run["sel"].update(ra["sel"])
            run["val_all_init"] = ra["val"]
        res["protocol"] += "; + all-data initialization ablation"
        pickle.dump(res, open(os.path.join(out, f), "wb"))


if __name__ == "__main__":
    main(*sys.argv[1:4])
