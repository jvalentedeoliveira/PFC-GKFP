"""Add the penalty levels rho in {0.01, 0.005} to the PFC-R grid, and to the all-data initialization ablation, without
refitting the configurations already scored.

Every fit is deterministic and its seed does not depend on rho, so the configurations already in the results are
unchanged by construction. For each split this script
  1. fits and scores on the validation set every fine-tuned configuration with a new rho (with and without merging):
     class-wise PFC-R ("cls"), or with init="all" for the ablation ("all");
  2. rebuilds the rows of that design in the order of the new grid, RHOS = (0.02, 0.01, 0.005, 0), so that the tie rule
     of run_pfcr.py (first configuration in grid order: the larger penalty) applies to the new grid;
  3. reselects every variant and re-evaluates (test as fitted, and refit) only the selected configurations that
     changed; every other selected model is unchanged by construction (checked: same configuration and validation
     score for every variant that does not change).

python patch_rho.py cls OLD_DIR NEW_DIR [data sets]     # PFC-R and its in-grid ablation variants
python patch_rho.py all OLD_DIR NEW_DIR [data sets]     # the all-data initialization ablation (run_pfcr_all.py)
"""
import os
import sys
import pickle
import warnings
from multiprocessing import Pool
import numpy as np
import data
import protocol as Pr
import run_pfcr as RP
import run_pfcr_all as RA

warnings.filterwarnings("ignore")
NEW_RHOS = (0.02, 0.01, 0.005, 0.0)
ADD = (0.01, 0.005)


def _expand(bases, tag):
    """Configurations of the new grid in order, each with merge = 0 then 1, keyed as in the results."""
    out = []
    for b in bases:
        if b[0] != tag:
            continue
        for mg in (0, 1):
            out.append(b[:6] + (mg, b[6]))
    return out


def patch_dataset(what, name, old_dir, new_dir):
    path = os.path.join(new_dir, name + ".pkl")
    if os.path.exists(path):
        return name, None
    RP.RHOS = NEW_RHOS
    res = pickle.load(open(os.path.join(old_dir, name + ".pkl"), "rb"))
    di = RP.NAMES.index(name)
    X, y, _, _ = data.load(name)
    C = int(y.max()) + 1
    D = X.shape[1]
    small = lambda c: c[1] <= 5 or c[1] == D and D <= 5
    if what == "cls":
        V = RP.variants(D, C)
        order = _expand(RP.pfcr_configs(D), "PFCR")
        key, tag = "val", "PFCR"
    else:
        V = {"PFCR-all": lambda c: c[0] == "PFCRA" and small(c) and c[6] == 1,
             "PFCR-all-nomerge": lambda c: c[0] == "PFCRA" and small(c) and c[6] == 0}
        order = _expand(RA.configs(D), "PFCRA")
        key, tag = "val_all_init", "PFCRA"
    log = dict(new_fits=0, safeguarded=0, changed_sel=0, reeval=0)
    part = os.path.join(new_dir, "partial", name + ".part.pkl")
    os.makedirs(os.path.dirname(part), exist_ok=True)
    done = pickle.load(open(part, "rb")) if os.path.exists(part) else {}
    for run in res["runs"]:
        r = run["run"]
        if r in done:
            run.update(done[r])
            continue
        tr, va, te = Pr.stratified_split(y, 1000 * di + r)
        fitrv = np.sort(np.concatenate([tr, va]))
        old_rows = list(run[key])
        score = dict(old_rows)
        assert all(c[4] not in ADD for c in score if c[0] == tag), (name, r, "new rho already present")
        sg, cache_x = [], {}
        for c in order:
            _, d, Gc, lam, rho, ft, mg, sel = c
            if rho not in ADD or ft != 1 or mg != 0:
                continue
            if (sel, d) not in cache_x:
                RP.E.SELECTOR = sel
                cache_x[(sel, d)] = RP.E.prep(X, y, tr, va, d)
                RP.E.SELECTOR = "fisher"
            Xtr, Xva, _, _ = cache_x[(sel, d)]
            try:
                if what == "cls":
                    ms = RP._fit_variants(Xtr, y[tr], C, Gc, lam, rho, 1, RP.pfcr_seed(di, r, Gc, 0))
                else:
                    ms = RA.fit_variants_all(Xtr, y[tr], C, Gc, lam, rho, RP.pfcr_seed(di, r, Gc, 0))
            except Exception:
                continue          # as in run_pfcr.score_pfcr: a configuration whose fit fails is not scored
            log["new_fits"] += 1
            if ms[0].safeguarded:
                log["safeguarded"] += 1
                sg.append((tag, d, Gc, lam, rho, 1, sel))
            for m2, mdl in ms.items():
                score[c[:6] + (m2, sel)] = float(np.mean(mdl.predict(Xva) == y[va]))
        # rows: everything that is not of this design keeps its place, then this design's rows in the new grid order
        first = next(i for i, (c, _) in enumerate(old_rows) if c[0] == tag)
        assert all(c[0] == tag for c, _ in old_rows[first:]), (name, r, "rows of the design are not contiguous")
        rows = old_rows[:first] + [(c, score[c]) for c in order if c in score]
        assert len(rows) == len(old_rows) + sum(1 for c in score if c[0] == tag and c[4] in ADD)
        old_sel = run["sel"]
        new_sel, cache = dict(old_sel), {}
        for vname, pred in V.items():
            cand = [(c, a) for c, a in rows if pred(c)]
            if not cand:
                continue
            best = max(range(len(cand)), key=lambda i: (cand[i][1], -i))
            cfg, vacc = cand[best]
            o = old_sel.get(vname)
            if o is not None and o["cfg"] == cfg:
                assert abs(o["val_acc"] - vacc) < 1e-12, (name, r, vname)
                continue
            assert cfg[0] == tag, (name, r, vname, "a variant of another design changed")
            log["changed_sel"] += 1
            if cfg not in cache:
                if what == "cls":
                    cache[cfg] = (RP.evaluate(di, X, y, C, tr, te, r, cfg, 0), RP.evaluate(di, X, y, C, fitrv, te, r, cfg, 1))
                else:
                    cache[cfg] = (RA.evaluate(di, X, y, C, tr, te, r, cfg, 0), RA.evaluate(di, X, y, C, fitrv, te, r, cfg, 1))
                log["reeval"] += 1
            new_sel[vname] = dict(cfg=cfg, val_acc=vacc, cv_acc=vacc, test=cache[cfg][0], refit=cache[cfg][1])
        upd = {"sel": new_sel, key: rows}
        if what == "cls":
            upd["safeguarded_val"] = list(run.get("safeguarded_val", [])) + sg
        else:
            upd["safeguarded_val_all"] = sg
        run.update(upd)
        done[r] = upd
        with open(part + ".tmp", "wb") as f:
            pickle.dump(done, f)
        os.replace(part + ".tmp", part)
        print(f"[{what} {name}] run {r} new={log['new_fits']} changed={log['changed_sel']}", flush=True)
    res["protocol"] += f"; rho grid {NEW_RHOS} ({what})"
    with open(path + ".tmp", "wb") as f:
        pickle.dump(res, f)
    os.replace(path + ".tmp", path)
    return name, log


def _w(args):
    return patch_dataset(*args)


def main(what, old_dir, new_dir, names=None, nproc=2):
    os.makedirs(new_dir, exist_ok=True)
    names = names or [f[:-4] for f in sorted(os.listdir(old_dir)) if f.endswith(".pkl")]
    cost = {}
    for n in names:
        Xn, yn, _, _ = data.load(n)
        cost[n] = len(yn) * (yn.max() + 1) * (1 + Xn.shape[1] / 10)
    names = sorted(names, key=lambda n: -cost[n])
    with Pool(nproc) as p:
        for nm, log in p.imap_unordered(_w, [(what, n, old_dir, new_dir) for n in names]):
            print("PATCHED", what, nm, log, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:] or None)
