"""Transparency measures and the worked example for the refined PFC (run_pfcr.py results).

- reproduce(name, run, cfg): rebuild the tested PFC-R model (fitted on the training set with the phase-0 seed);
- semantic_all(R): for every data set and run, the tested PFC-R and its no-merging variant: number of rules,
  conditions and distinct fuzzy sets per used attribute, coverage of the training range by the distinct sets
  (membership >= 0.5) and maximum Jaccard similarity of two distinct sets of the same attribute;
- example(...): rule table and membership-function figure of one rule base.

python interpret_pfcr.py RESULTS_DIR OUT_DIR semantic
python interpret_pfcr.py RESULTS_DIR OUT_DIR shape
python interpret_pfcr.py RESULTS_DIR OUT_DIR select
python interpret_pfcr.py RESULTS_DIR OUT_DIR example DATASET RUN
"""
import os
import sys
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import data
import protocol as Pr
import run_experiment as E
import run_pfcr as RP

warnings.filterwarnings("ignore")
NAMED = ["Wine", "Diabetes", "WDBC", "CTG", "Blood", "Haberman", "Liver", "Ecoli"]
SIX = ["PFCR", "SFC", "Chi", "KNN", "SVM", "DT"]


def reproduce(name, run, cfg):
    di = E.NAMES.index(name)
    X, y, names, _ = data.load(name)
    C = int(y.max()) + 1
    tr, va, te = Pr.stratified_split(y, 1000 * di + run)
    _, d, Gc, lam, rho, ft, mg, sel = cfg
    E.SELECTOR = sel
    Xf, Xte, feats, st = E.prep(X, y, tr, te, d)
    E.SELECTOR = "fisher"
    m = RP._fit_variants(Xf, y[tr], C, Gc, lam, rho, ft, RP.pfcr_seed(di, run, Gc, 0))[mg]
    return dict(model=m, X=X, y=y, names=names, fit=tr, te=te, feats=feats, st=st, Xf=Xf, Xte=Xte, C=C)


def distinct_sets(m, k):
    act = np.flatnonzero(m.M[:, k] > 0)
    out = {}
    for j in act:
        out.setdefault((round(m.c[j, k], 12), round(m.s[j, k], 12)), []).append(j)
    return [(c, np.exp(s), js) for (c, s), js in out.items()]


def semantic(m, Xf, ngrid=400):
    """Coverage and maximum similarity over the attributes that the rule base uses."""
    cov, sim, nsets, out = [], [], [], []
    for k in range(Xf.shape[1]):
        S = distinct_sets(m, k)
        if not S:
            continue
        lo, hi = Xf[:, k].min(), Xf[:, k].max()
        out += [float(c < lo or c > hi) for c, _, _ in S]
        g = np.linspace(lo, hi, ngrid)
        Mf = np.array([np.exp(-0.5 * ((g - c) / w) ** 2) for c, w, _ in S])
        cov.append(float(np.mean(Mf.max(0) >= 0.5)))
        s = 0.0
        for i in range(len(Mf)):
            for j in range(i + 1, len(Mf)):
                s = max(s, np.minimum(Mf[i], Mf[j]).sum() / np.maximum(Mf[i], Mf[j]).sum())
        sim.append(float(s))
        nsets.append(len(S))
    return (float(np.mean(cov)) if cov else np.nan, float(np.mean(sim)) if sim else np.nan,
            float(np.mean(nsets)) if nsets else 0.0, len(nsets), float(np.mean(out)) if out else np.nan)


def nesting(m, Xf, ngrid=400, min_peak=0.0):
    """Largest degree to which one distinct fuzzy set of an attribute lies inside another one of the same attribute:
    max over attributes and pairs of sum(min(A, B)) / sum(A) on the attribute's training range, A being the set with the
    smaller area there (1 = A entirely inside B). Jaccard similarity does not detect this: a narrow set inside a wide
    one has a small Jaccard similarity."""
    best = 0.0
    for k in range(Xf.shape[1]):
        S = distinct_sets(m, k)
        if len(S) < 2:
            continue
        g = np.linspace(Xf[:, k].min(), Xf[:, k].max(), ngrid)
        Mf = np.array([np.exp(-0.5 * ((g - c) / w) ** 2) for c, w, _ in S])
        Mf = Mf[Mf.max(1) >= min_peak]                  # optionally only sets visible in the training range
        area = Mf.sum(1)
        for i in range(len(Mf)):
            for j in range(i + 1, len(Mf)):
                a_, b_ = (i, j) if area[i] <= area[j] else (j, i)
                best = max(best, float(np.minimum(Mf[a_], Mf[b_]).sum() / max(area[a_], 1e-12)))
    return best


def semantic_all(R):
    rows = []
    for name, res in R.items():
        for run in res["runs"]:
            for v in ("PFCR", "PFCR-nomerge"):
                cfg = run["sel"][v]["cfg"]
                rp = reproduce(name, run["run"], cfg)
                m = rp["model"]
                acc = float(np.mean(m.predict(rp["Xte"]) == rp["y"][rp["te"]]))
                assert abs(acc - run["sel"][v]["test"]["acc"]) < 1e-9, (name, run["run"], v)
                c, s, ns, nused, nout = semantic(m, rp["Xf"])
                nr, nc = m.complexity()
                rows.append(dict(dataset=name, run=run["run"], method=v, d=cfg[1], used=nused, rules=nr, cond=nc,
                                 sets=ns, coverage=c, sim=s, out=nout, acc=acc))
        print(name, flush=True)
    return pd.DataFrame(rows)


def set_shape(m, Xf):
    """Nesting (see nesting()) and the smallest peak membership, over the training range, of the distinct fuzzy sets."""
    peaks = []
    for k in range(Xf.shape[1]):
        g = np.linspace(Xf[:, k].min(), Xf[:, k].max(), 400)
        peaks += [float(np.exp(-0.5 * ((g - c) / w) ** 2).max()) for c, w, _ in distinct_sets(m, k)]
    return nesting(m, Xf), (min(peaks) if peaks else np.nan)


def shape_all(R, names=None):
    """Nesting and smallest peak membership of the tested PFC-R of every data set and run."""
    rows = []
    for name in (names or sorted(R)):
        for r, run in enumerate(R[name]["runs"]):
            rp = reproduce(name, r, run["sel"]["PFCR"]["cfg"])
            m, Xf = rp["model"], rp["Xf"]
            nest, peak = set_shape(m, Xf)
            vis = [sum(np.exp(-0.5 * ((np.linspace(Xf[:, k].min(), Xf[:, k].max(), 400) - c) / w) ** 2).max() >= 0.5
                       for c, w, _ in distinct_sets(m, k)) for k in range(Xf.shape[1])]
            rows.append(dict(dataset=name, run=r, nest=nest, min_peak=peak, nest_vis=nesting(m, Xf, min_peak=0.5),
                             multi=any(len(distinct_sets(m, k)) >= 2 for k in range(Xf.shape[1])),
                             multi_vis=any(v >= 2 for v in vis)))
    return pd.DataFrame(rows)


def select(R, sem, shape):
    """The rule base shown in full: among the data sets with documented attribute names (NAMED) and the runs in which
    PFC-R has at most 12 conditions, every distinct fuzzy set reaches membership 0.5 within the training range and at
    least one attribute has two or more distinct sets, the one whose fuzzy sets nest least (ties: larger coverage)."""
    rows = []
    for name in NAMED:
        for r, run in enumerate(R[name]["runs"]):
            accs = [run["sel"][m]["test"]["acc"] for m in SIX]
            t = run["sel"]["PFCR"]["test"]
            rows.append(dict(dataset=name, run=r, pfcr=accs[0], mean6=np.mean(accs), cond=t["n_cond"], rules=t["n_rules"]))
    cand = (pd.DataFrame(rows).merge(sem[sem.method == "PFCR"][["dataset", "run", "coverage", "sim", "sets"]],
                                     on=["dataset", "run"]).merge(shape, on=["dataset", "run"]))
    ok = cand[(cand.cond <= 12) & (cand.min_peak >= 0.5) & cand.multi].copy()
    return cand, ok.sort_values(["nest", "coverage"], ascending=[True, False])


def example(R, out, name, run_id, one_row=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import figures as Fg
    os.makedirs(out, exist_ok=True)
    run = R[name]["runs"][run_id]
    cfg = run["sel"]["PFCR"]["cfg"]
    rp = reproduce(name, run_id, cfg)
    m, st, feats = rp["model"], rp["st"], rp["feats"]
    th = np.exp(m.Q - m.Q.max(1, keepdims=True)); th /= th.sum(1, keepdims=True)
    test_acc = float(np.mean(m.predict(rp["Xte"]) == rp["y"][rp["te"]]))
    assert abs(test_acc - run["sel"]["PFCR"]["test"]["acc"]) < 1e-12
    used = [k for k in range(len(feats)) if (m.M[:, k] > 0).any()]
    names = [str(rp["names"][feats[k]]) for k in used]
    cls_names = data.CLASS_NAMES.get(name, [f"$c_{i+1}$" for i in range(rp["C"])])
    C = rp["C"]
    mu_o = st.mu[None] + st.sd[None] * m.c
    sd_o = st.sd[None] * np.exp(m.s)
    Xfit_o = rp["X"][rp["fit"]][:, feats]
    lo, hi = Xfit_o.min(0), Xfit_o.max(0)
    post_tr = m.rule_posteriors(rp["Xf"]).mean(0)
    order = sorted(range(m.n_rules), key=lambda j: (int(np.argmax(th[j])), -post_tr[j]))
    # linguistic labels: the distinct sets of each attribute, ordered by centre
    # a set centred below (above) the training range decreases (increases) monotonically over the data: "low" ("high");
    # a set centred inside the range is read "about c"
    labs = {}
    for k in used:
        lo_s, hi_s = rp["Xf"][:, k].min(), rp["Xf"][:, k].max()
        for c, w, js in distinct_sets(m, k):
            for j in js:
                labs[(j, k)] = "low" if c < lo_s else ("high" if c > hi_s else "about")

    def nd(k):
        span = hi[k] - lo[k]
        return 0 if span >= 100 else (1 if span >= 10 else (2 if span >= 1 else 3))

    info = dict(dataset=name, run=run_id, cfg=[str(c) for c in cfg], features=[str(rp["names"][f]) for f in feats],
                used=names, classes=cls_names, test_acc=test_acc, val_acc=run["sel"]["PFCR"]["val_acc"],
                mean6=float(np.mean([run["sel"][v]["test"]["acc"] for v in SIX])),
                accs={v: run["sel"][v]["test"]["acc"] for v in SIX + ["old:PFC"]},
                nll={v: run["sel"][v]["test"]["nll"] for v in SIX + ["old:PFC"]},
                n_fit=len(rp["fit"]), n_test=len(rp["te"]), rules=[])
    for r, j in enumerate(order):
        conds = []
        for k in used:
            if m.M[j, k] > 0:
                conds.append(dict(attr=names[used.index(k)], label=labs[(j, k)], centre=float(mu_o[j, k]),
                                  width=float(sd_o[j, k])))
        info["rules"].append(dict(rule=r + 1, idx=int(j), conds=conds, p=th[j].round(3).tolist(),
                                  weight=float(post_tr[j])))
    c, s, ns, nu, nout = semantic(m, rp["Xf"])
    info.update(coverage=c, sim=s, sets=ns, n_used=nu, out=nout, n_cond=int(m.M.sum()))
    te, Xte, yte = rp["te"], rp["Xte"], rp["y"][rp["te"]]
    proba = m.predict_proba(Xte); pred = proba.argmax(1); post = m.rule_posteriors(Xte)
    cases = []
    for want in ("correct", "wrong"):
        idx = np.flatnonzero((pred == yte) if want == "correct" else (pred != yte))
        if len(idx) == 0:
            continue
        i = idx[0]
        cases.append(dict(kind=want, x=rp["X"][te[i]][feats].tolist(), y=int(yte[i]), pred=int(pred[i]),
                          proba=proba[i].round(3).tolist(),
                          rules=[dict(rule=order.index(j) + 1, post=round(float(post[i, j]), 3)) for j in order]))
    info["cases"] = cases
    json.dump(info, open(os.path.join(out, f"example_{name}.json"), "w"), indent=1)
    # ---- rule table ----
    L = ["\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{2.4pt}",
         "\\caption{CAPTION}", "\\label{tab:example}",
         "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{c" + "c" * len(used) + "c" * C + "c}", "\\hline",
         "Rule & " + " & ".join(names) + " & " + " & ".join(cls_names) + " & $\\bar{\\pi}$ \\\\", "\\hline"]
    for rr in info["rules"]:
        cells = []
        for k in used:
            cd = [c for c in rr["conds"] if c["attr"] == names[used.index(k)]]
            cells.append("--" if not cd else f"{cd[0]['label']} {cd[0]['centre']:.{nd(k)}f} ({cd[0]['width']:.{nd(k)}f})")
        L.append(f"$r^{{({rr['rule']})}}$ & " + " & ".join(cells) + " & " + " & ".join(f"{p:.2f}" for p in rr["p"]) +
                 f" & {rr['weight']:.2f} \\\\")
    L += ["\\hline", "\\end{tabular}}", "\\end{table}"]
    open(os.path.join(out, f"tab_example_{name}.tex"), "w").write("\n".join(L) + "\n")
    # ---- figure: the distinct fuzzy sets of every used attribute ----
    nu = len(used)
    if nu >= 5 or one_row:                              # one row across the page
        ncol, nrow, W, H = nu, 1, 7.2, 2.0
    else:
        ncol = min(nu, 2) if nu in (2, 4) else min(nu, 3)
        nrow, W = int(np.ceil(nu / ncol)), 3.5
        H = 1.55 * nrow + 0.35
    fig, axes = plt.subplots(nrow, ncol, figsize=(W, H), sharey=True, squeeze=False)
    axes = axes.ravel()
    yfit = rp["y"][rp["fit"]]
    for a in axes[nu:]:
        a.set_visible(False)
    for i, k in enumerate(used):
        ax = axes[i]
        g = np.linspace(lo[k] - 0.05 * (hi[k] - lo[k]), hi[k] + 0.05 * (hi[k] - lo[k]), 400)
        placed = []
        for c0, w0, js in sorted(distinct_sets(m, k), key=lambda t: t[0]):
            co, wo = st.mu[k] + st.sd[k] * c0, st.sd[k] * w0
            cl = {int(np.argmax(th[j])) for j in js}
            col = Fg.SERIES[cl.pop()] if len(cl) == 1 else "#5a5a5a"
            ax.plot(g, np.exp(-0.5 * ((g - co) / wo) ** 2), color=col, lw=1.2)
            xt = min(max(co, g[0] + 0.04 * (g[-1] - g[0])), g[-1] - 0.04 * (g[-1] - g[0]))
            lev = sum(abs(xt - x0) < 0.12 * (g[-1] - g[0]) for x0 in placed)
            placed.append(xt)
            ax.text(xt, 1.04 + 0.14 * lev, ",".join(str(order.index(j) + 1) for j in sorted(js, key=order.index)),
                    ha="center", va="bottom", fontsize=7, color=Fg.INK)
        for c in range(C):
            xs = Xfit_o[yfit == c, k]
            ax.plot(xs, np.full(len(xs), -0.07 - 0.06 * c), "|", color=Fg.SERIES[c], ms=3, mew=0.6)
        ax.set_xlabel(names[i], fontsize=8)
        ax.set_ylim(-0.1 - 0.06 * C, 1.45)
        ax.set_yticks([0, 0.5, 1])
        ax.tick_params(labelsize=7)
        ax.grid(color=Fg.GRID, lw=0.3)
    for a in axes[0::ncol]:
        a.set_ylabel("membership", fontsize=8)
    handles = [plt.Line2D([], [], color=Fg.SERIES[c], lw=1.0, label=cls_names[c]) for c in range(C)]
    fig.legend(handles=handles, loc="upper center", ncol=C, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(pad=0.2, w_pad=0.4, h_pad=0.6, rect=(0, 0, 1, 1 - 0.3 / H))
    fig.savefig(os.path.join(out, f"fig_example_{name}.pdf"), dpi=400, bbox_inches="tight", pad_inches=0.02)
    return info, fig


if __name__ == "__main__":
    import analyze as A
    resdir, out, what = sys.argv[1:4]
    os.makedirs(out, exist_ok=True)
    R = A.load_all(resdir)
    if what == "semantic":
        semantic_all(R).to_csv(os.path.join(out, "semantic.csv"), index=False)
    elif what == "shape":                               # nesting and peak membership of every tested PFC-R
        shape_all(R).to_csv(os.path.join(out, "shape.csv"), index=False)
    elif what == "select":                              # the rule base shown in Table 5 and Fig. 3
        cand, ok = select(R, pd.read_csv(os.path.join(out, "semantic.csv")), pd.read_csv(os.path.join(out, "shape.csv")))
        ok.to_csv(os.path.join(out, "example_candidates.csv"), index=False)
        print(len(ok), "of", len(cand), "rule bases qualify"); print(ok.head(10).to_string(index=False))
    else:
        info, _ = example(R, out, sys.argv[4], int(sys.argv[5]))
        print(json.dumps(info, indent=1))
