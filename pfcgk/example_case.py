"""Worked interpretability example for one data set / run of the CV experiment.

python example_case.py RESULTS_CV_DIR OUT_DIR DATASET RUN
"""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interpret as I
import interpret_cv as IC
import interpret_ho as IH
import gkfp
gkfp.N_START = int(os.environ.get("N_START", "5"))   # must match the run that produced the results
REPRO = IH.reproduce if os.environ.get("PROTOCOL", "holdout") == "holdout" else IC.reproduce
import figures as Fg
import data
import matplotlib.pyplot as plt

resdir, out, name, run_id = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
os.makedirs(out, exist_ok=True)
R = pickle.load(open(os.path.join(resdir, name + ".pkl"), "rb"))
run = R["runs"][run_id]
cfg = run["sel"]["PFC"]["cfg"]
rp = REPRO(name, run_id, cfg)
m, st, feats = rp["model"], rp["st"], rp["feats"]
names = [str(rp["names"][f]) for f in feats]
cls_names = data.CLASS_NAMES.get(name, [f"$c_{i+1}$" for i in range(rp["C"])])
act = np.flatnonzero(m.active)
mu_o = st.mu[None] + st.sd[None] * m.v
sd_o = st.sd[None] * np.sqrt(m.var)
P = m.P
test_acc = float(np.mean(m.predict(rp["Xte"]) == rp["y"][rp["te"]]))
assert abs(test_acc - run["sel"]["PFC"]["test"]["acc"]) < 1e-12
order = sorted(act, key=lambda j: (np.argmax(P[j]), mu_o[j, 0]))
Xfit_o = rp["X"][rp["fit"]][:, feats]
lo, hi = Xfit_o.min(0), Xfit_o.max(0)


def label(k, c):
    t = (c - lo[k]) / (hi[k] - lo[k])
    return "low" if t < 1 / 3 else ("medium" if t < 2 / 3 else "high")


def nd(k):
    span = hi[k] - lo[k]
    return 0 if span >= 100 else (1 if span >= 10 else (2 if span >= 1 else 3))


info = dict(dataset=name, run=run_id, cfg=[str(c) for c in cfg], features=names, classes=cls_names,
            test_acc=test_acc, cv_acc=run["sel"]["PFC"]["cv_acc"], n_fit=len(rp["fit"]), n_test=len(rp["te"]), rules=[])
for r, j in enumerate(order):
    info["rules"].append(dict(rule=r + 1, idx=int(j), centre=mu_o[j].tolist(), width=sd_o[j].tolist(),
                              labels=[label(k, mu_o[j, k]) for k in range(len(feats))],
                              p=P[j].round(3).tolist(), support=float(m.card[j] / len(rp["fit"]))))
cv, sm, smax = I.semantic(m.v[act], m.var[act], rp["Xf"])
info["coverage"], info["sim_mean"], info["sim_max"] = cv, sm, smax

te = rp["te"]; Xte = rp["Xte"]; yte = rp["y"][te]
proba = m.predict_proba(Xte); pred = proba.argmax(1); post = m.rule_posteriors(Xte)
cases = []
for want in ("correct", "wrong"):
    idx = np.flatnonzero((pred == yte) if want == "correct" else (pred != yte))
    if len(idx) == 0:
        continue
    i = idx[0]
    cases.append(dict(kind=want, x=rp["X"][te[i]][feats].tolist(), y=int(yte[i]), pred=int(pred[i]),
                      proba=proba[i].round(3).tolist(),
                      rules=[dict(rule=order.index(j) + 1, post=float(post[i, j])) for j in order]))
info["cases"] = cases
json.dump(info, open(os.path.join(out, f"example_{name}.json"), "w"), indent=1)

# ---- rule table ----
C = rp["C"]
L = ["\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{2.4pt}",
     "\\caption{CAPTION}", "\\label{tab:example}",
     "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{c" + "c" * len(names) + "c" * C + "c}", "\\hline",
     "Rule & " + " & ".join(names) + " & " + " & ".join(cls_names) + " & $p(\\mathcal{R})$ \\\\", "\\hline"]
for rr in info["rules"]:
    cells = [f"{c:.{nd(k)}f} ({w:.{nd(k)}f}) {lab[0].upper()}" for k, (c, w, lab) in enumerate(zip(rr["centre"], rr["width"], rr["labels"]))]
    L.append(f"$r^{{({rr['rule']})}}$ & " + " & ".join(cells) + " & " + " & ".join(f"{p:.2f}" for p in rr["p"]) +
             f" & {rr['support']:.2f} \\\\")
L += ["\\hline", "\\end{tabular}}", "\\end{table}"]
open(os.path.join(out, f"tab_example_{name}.tex"), "w").write("\n".join(L) + "\n")

# ---- figure ----
dfig = len(names)
if dfig == 4:                       # one column: 2 x 2 panels
    fig, axes = plt.subplots(2, 2, figsize=(3.5, 3.1), sharey=True)
    axes = axes.ravel()
else:
    fig, axes = plt.subplots(1, dfig, figsize=(3.5 if dfig <= 3 else 7.2, 2.1), sharey=True)
axes = np.atleast_1d(axes)
yfit = rp["y"][rp["fit"]]
for k, ax in enumerate(axes):
    g = np.linspace(lo[k] - 0.05 * (hi[k] - lo[k]), hi[k] + 0.05 * (hi[k] - lo[k]), 400)
    span = g[-1] - g[0]
    placed = []
    for rr in sorted(info["rules"], key=lambda r: r["centre"][k]):
        c = int(np.argmax(rr["p"]))
        mu, s = rr["centre"][k], rr["width"][k]
        ax.plot(g, np.exp(-0.5 * (g - mu) ** 2 / s ** 2), color=Fg.SERIES[c], lw=1.2)
        lev = 0
        while any(abs(mu - x) < 0.07 * span and l == lev for x, l in placed):
            lev += 1
        placed.append((mu, lev))
        ax.text(mu, 1.03 + 0.13 * lev, str(rr["rule"]), ha="center", va="bottom", fontsize=7, color=Fg.INK)
    for c in range(C):
        xs = Xfit_o[yfit == c, k]
        ax.plot(xs, np.full(len(xs), -0.06 - 0.05 * c), "|", color=Fg.SERIES[c], ms=3, mew=0.6)
    ax.set_xlabel(names[k].replace(" ", "\n", 1) if max(map(len, names)) > 14 else names[k], fontsize=8)
    ax.set_ylim(-0.08 - 0.05 * C, 1.6)
    ax.set_yticks([0, 0.5, 1])
    ax.tick_params(labelsize=7)
    ax.grid(color=Fg.GRID, lw=0.3)
for a in (axes[0::2] if dfig == 4 else axes[:1]):
    a.set_ylabel("membership", fontsize=8)
handles = [plt.Line2D([], [], color=Fg.SERIES[c], lw=1.0, label=cls_names[c]) for c in range(C)]
fig.legend(handles=handles, loc="upper center", ncol=C, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.03))
fig.tight_layout(pad=0.2, w_pad=0.4, h_pad=0.6, rect=(0, 0, 1, 0.93 if dfig == 4 else 0.88))
FIG = fig
fig.savefig(os.path.join(out, f"fig_example_{name}.pdf"), dpi=400)
print(json.dumps(info, indent=1))
