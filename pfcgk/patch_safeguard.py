"""Apply the PFC-R safeguard (pfcr.py: refit with rho = 0 when the penalized fit assigns every training example to
the same class, e.g. because the sparsity penalty removed every condition) to the results of run_pfcr.py without
refitting the configurations it cannot change.

Every fit is deterministic (fixed seeds), and the safeguard can change a fitted model only when the configuration has
rho > 0 and joint fine-tuning (configurations with rho = 0 or without fine-tuning are fitted exactly as before). For
each split, this script therefore
  1. refits, with the safeguard, every fine-tuned PFC-R configuration with rho > 0 and rescores it on the validation
     set (all other configurations are unchanged by construction);
  2. reselects every variant on the updated validation scores, with the same rule and grid order as run_pfcr.py;
  3. re-evaluates, with the safeguard, the test model (phase 0) and the refitted model (phase 1) of every selected
     PFC-R configuration that changed or has rho > 0; every other selected model is unchanged by construction.
verify(): full reruns of run_pfcr.run_dataset with the safeguard must give the same selections and test results.

python patch_safeguard.py OLD_DIR NEW_DIR [data sets]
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

ALL = True      # refit every fine-tuned configuration with rho > 0 (exact for any safeguard criterion)

warnings.filterwarnings("ignore")


def patch_dataset(name, old_dir, new_dir):
    path = os.path.join(new_dir, name + ".pkl")
    if os.path.exists(path):
        return name, None
    res = pickle.load(open(os.path.join(old_dir, name + ".pkl"), "rb"))
    di = RP.NAMES.index(name)
    X, y, _, _ = data.load(name)
    C = int(y.max()) + 1
    D = X.shape[1]
    V = RP.variants(D, C)
    log = dict(refit_val=0, safeguarded_val=0, changed_sel=0, reeval=0)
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
        shares = [float(np.mean(y[va] == c)) for c in range(C)]
        rows = list(run["val"])
        idx = {c: i for i, (c, _) in enumerate(rows)}
        bases = {}
        for c, a in rows:
            if c[0] == "PFCR" and c[4] > 0 and c[5] == 1 and (ALL or any(abs(a - s) < 1e-12 for s in shares)):
                bases.setdefault(c[1:6] + (c[7],), []).append(c)
        sg = []
        for (d, Gc, lam, rho, ft, sel), _ in bases.items():
            RP.E.SELECTOR = sel
            Xtr, Xva, _, _ = RP.E.prep(X, y, tr, va, d)
            RP.E.SELECTOR = "fisher"
            try:
                ms = RP._fit_variants(Xtr, y[tr], C, Gc, lam, rho, ft, RP.pfcr_seed(di, r, Gc, 0))
            except Exception:
                continue          # as in run_pfcr.score_pfcr: a configuration whose fit fails is not scored
            log["refit_val"] += 1
            if ms[0].safeguarded:
                log["safeguarded_val"] += 1
                sg.append(("PFCR", d, Gc, lam, rho, ft, sel))
            for mg, mdl in ms.items():
                c = ("PFCR", d, Gc, lam, rho, ft, mg, sel)
                if c in idx:
                    a_new = float(np.mean(mdl.predict(Xva) == y[va]))
                    if not ms[0].safeguarded:
                        assert abs(a_new - rows[idx[c]][1]) < 1e-12, (name, r, c)   # unchanged model, same score
                    rows[idx[c]] = (c, a_new)
        old_sel = run["sel"]
        new_sel, cache = {}, {}
        for vname, pred in V.items():
            cand = [(c, a) for c, a in rows if pred(c)]
            if not cand:
                continue
            best = max(range(len(cand)), key=lambda i: (cand[i][1], -i))
            cfg, vacc = cand[best]
            o = old_sel.get(vname)
            redo = cfg[0] == "PFCR" and (o is None or o["cfg"] != cfg or (cfg[4] > 0 and cfg[5] == 1))
            if not redo:
                assert o["cfg"] == cfg and abs(o["val_acc"] - vacc) < 1e-12, (name, r, vname)
                new_sel[vname] = o
                continue
            if o is None or o["cfg"] != cfg:
                log["changed_sel"] += 1
            if cfg not in cache:
                cache[cfg] = (RP.evaluate(di, X, y, C, tr, te, r, cfg, 0), RP.evaluate(di, X, y, C, fitrv, te, r, cfg, 1))
                log["reeval"] += 1
            new_sel[vname] = dict(cfg=cfg, val_acc=vacc, cv_acc=vacc, test=cache[cfg][0], refit=cache[cfg][1])
        for v, s in old_sel.items():
            if v.startswith("old:"):
                new_sel[v] = s
        run["sel"], run["val"], run["safeguarded_val"] = new_sel, rows, sg
        done[r] = dict(sel=new_sel, val=rows, safeguarded_val=sg)
        with open(part + ".tmp", "wb") as f:
            pickle.dump(done, f)
        os.replace(part + ".tmp", part)
    res["protocol"] = "hold-out, PFC-R with safeguard"
    with open(path + ".tmp", "wb") as f:
        pickle.dump(res, f)
    os.replace(path + ".tmp", path)
    return name, log


def _w(args):
    return patch_dataset(*args)


def main(old_dir, new_dir, names=None, nproc=2):
    os.makedirs(new_dir, exist_ok=True)
    names = names or [f[:-4] for f in sorted(os.listdir(old_dir)) if f.endswith(".pkl")]
    import data as _d
    names = sorted(names, key=lambda n: -len(_d.load(n)[1]) * (_d.load(n)[1].max() + 1))
    with Pool(nproc) as p:
        for nm, log in p.imap_unordered(_w, [(n, old_dir, new_dir) for n in names]):
            print("PATCHED", nm, log, flush=True)


def _strip(d):
    return {k: v for k, v in d.items() if k != "safeguarded"}


def verify(patched_dir, full_dir):
    """Compare patched results with full reruns (same selections, validation scores and test/refit metrics)."""
    bad = []
    for f in sorted(os.listdir(full_dir)):
        if not f.endswith(".pkl"):
            continue
        A = pickle.load(open(os.path.join(patched_dir, f), "rb"))
        B = pickle.load(open(os.path.join(full_dir, f), "rb"))
        for ra, rb in zip(A["runs"], B["runs"]):
            va, vb = dict(ra["val"]), dict(rb["val"])
            if va.keys() != vb.keys() or any(abs(va[k] - vb[k]) > 1e-12 for k in va):
                bad.append((f, ra["run"], "val"))
            for v in rb["sel"]:
                sa, sb = ra["sel"][v], rb["sel"][v]
                if sa["cfg"] != sb["cfg"] or abs(sa["val_acc"] - sb["val_acc"]) > 1e-12:
                    bad.append((f, ra["run"], v, "cfg"))
                    continue
                for ph in ("test", "refit"):
                    ta, tb = _strip(sa[ph]), _strip(sb[ph])
                    for k in tb:
                        if k in ("laplace",):
                            continue
                        x, z = ta.get(k), tb[k]
                        if isinstance(z, float) and (x is None or abs(x - z) > 1e-9):
                            bad.append((f, ra["run"], v, ph, k)); break
                        if not isinstance(z, float) and x != z:
                            bad.append((f, ra["run"], v, ph, k)); break
    return bad


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or None)
