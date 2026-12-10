"""Worked interpretability example: PFC selected for Wine in run 0 (fixed in advance).

python example_wine.py RESULTS_DIR OUT_DIR
"""
import os, sys, json, pickle
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interpret as I
import figures as Fg
import matplotlib.pyplot as plt

resdir, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
R = pickle.load(open(os.path.join(resdir, "Wine.pkl"), "rb"))
run = R["runs"][0]
cfg = run["sel"]["PFC"]["cfg"]
rp = I.reproduce("Wine", 0, cfg)
m, st, feats = rp["model"], rp["st"], rp["feats"]
names = [str(rp["names"][f]) for f in feats]
act = np.flatnonzero(m.active)
mu_o = st.mu[None] + st.sd[None] * m.v            # centres in original units
sd_o = st.sd[None] * np.sqrt(m.var)               # widths in original units
P = m.P
lw = m.logw - np.max(m.logw[act])
test_acc = float(np.mean(m.predict(rp["Xte"]) == rp["y"][rp["te"]]))
assert abs(test_acc - run["sel"]["PFC"]["test"]["acc"]) < 1e-12, "model not reproduced"

# order rules by majority class, then by first attribute
order = sorted(act, key=lambda j: (np.argmax(P[j]), mu_o[j, 0]))
info = dict(cfg=[str(c) for c in cfg], features=names, test_acc=test_acc,
            val_acc=run["sel"]["PFC"]["val_acc"], n_train=len(rp["tr"]), n_test=len(rp["te"]), rules=[])
lo, hi = rp["X"][rp["tr"]][:, feats].min(0), rp["X"][rp["tr"]][:, feats].max(0)


def label(k, c):
    t = (c - lo[k]) / (hi[k] - lo[k])
    return "low" if t < 1 / 3 else ("medium" if t < 2 / 3 else "high")


for r, j in enumerate(order):
    info["rules"].append(dict(rule=r + 1, idx=int(j), centre=mu_o[j].round(3).tolist(), width=sd_o[j].round(3).tolist(),
                              labels=[label(k, mu_o[j, k]) for k in range(len(feats))],
                              p=P[j].round(3).tolist(), support=float(m.card[j] / len(rp["tr"])),
                              w_rel=float(np.exp(lw[j]))))

# semantic properties of this rule base
cv, sm, smax = I.semantic(m.v[act], m.var[act], rp["Xtr"])
info["coverage"], info["sim_mean"], info["sim_max"] = cv, sm, smax

# explanation of two test cases fixed in advance: first correct and first wrong prediction
te = rp["te"]; Xte = rp["Xte"]; yte = rp["y"][te]
proba = m.predict_proba(Xte); pred = proba.argmax(1)
post = m.rule_posteriors(Xte)
cases = []
for want in ("correct", "wrong"):
    idx = np.flatnonzero((pred == yte) if want == "correct" else (pred != yte))
    if len(idx) == 0:
        continue
    i = idx[0]
    xo = rp["X"][te[i]][feats]
    a = np.exp(m.log_activation(Xte[i:i + 1]))[0]
    cases.append(dict(kind=want, x=xo.round(3).tolist(), y=int(yte[i]) + 1, pred=int(pred[i]) + 1,
                      proba=proba[i].round(3).tolist(),
                      rules=[dict(rule=order.index(j) + 1, a=float(a[j]), post=float(post[i, j]))
                             for j in order]))
info["cases"] = cases
json.dump(info, open(os.path.join(out, "wine_example.json"), "w"), indent=1)

# ---- LaTeX table of the rule base ----
cls = ["$c_1$", "$c_2$", "$c_3$"]
L = ["\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{2.4pt}",
     "\\caption{Rule base of the PFC selected for Wine in the first run (" + f"{len(order)} rules, $\\alpha$-cut ideal region, "
     f"$\\alpha={cfg[6]:g}$, $\\lambda={cfg[3]:g}$). Each antecedent is a Gaussian membership function, "
     "centre (width $\\sigma$) in original units; L/M/H: third of the training range "
     "that holds the centre (low, medium, high). $p(\\mathcal{R})$: share of training examples in the ideal region.}",
     "\\label{tab:wine}", "\\begin{tabular}{c" + "c" * len(names) + "ccc c}", "\\hline",
     "Rule & Flavanoids & OD280/OD315 & Proline & $c_1$ & $c_2$ & $c_3$ & $p(\\mathcal{R})$ \\\\", "\\hline"]
dec = [2, 2, 0]
for rr in info["rules"]:
    cells = [f"{c:.{dd}f} ({w:.{dd}f}) {lab[0].upper()}" for c, w, lab, dd in zip(rr["centre"], rr["width"], rr["labels"], dec)]
    L.append(f"$r^{{({rr['rule']})}}$ & " + " & ".join(cells) + " & " + " & ".join(f"{p:.2f}" for p in rr["p"]) +
             f" & {rr['support']:.2f} \\\\")
L += ["\\hline", "\\end{tabular}", "\\end{table}"]
open(os.path.join(out, "tab_wine.tex"), "w").write("\n".join(L) + "\n")

# ---- figure: membership functions per attribute ----
fig, axes = plt.subplots(1, len(names), figsize=(3.45, 1.55), sharey=True)
ytr = rp["y"][rp["tr"]]
Xtr_o = rp["X"][rp["tr"]][:, feats]
for k, ax in enumerate(axes):
    g = np.linspace(lo[k] - 0.05 * (hi[k] - lo[k]), hi[k] + 0.05 * (hi[k] - lo[k]), 400)
    span = g[-1] - g[0]
    placed = []
    for rr in sorted(info["rules"], key=lambda r: r["centre"][k]):
        c = int(np.argmax(rr["p"]))
        mu, s = rr["centre"][k], rr["width"][k]
        ax.plot(g, np.exp(-0.5 * (g - mu) ** 2 / s ** 2), color=Fg.SERIES[c], lw=1.0)
        lev = 0
        while any(abs(mu - x) < 0.07 * span and l == lev for x, l in placed):
            lev += 1
        placed.append((mu, lev))
        ax.text(mu, 1.03 + 0.13 * lev, str(rr["rule"]), ha="center", va="bottom", fontsize=5.2, color=Fg.INK)
    for c in range(3):
        xs = Xtr_o[ytr == c, k]
        ax.plot(xs, np.full(len(xs), -0.06 - 0.05 * c), "|", color=Fg.SERIES[c], ms=2.2, mew=0.5)
    ax.set_xlabel(names[k], fontsize=6)
    ax.set_ylim(-0.22, 1.6)
    ax.set_yticks([0, 0.5, 1])
    ax.tick_params(labelsize=5)
    ax.grid(color=Fg.GRID, lw=0.3)
axes[0].set_ylabel("membership", fontsize=6)
handles = [plt.Line2D([], [], color=Fg.SERIES[c], lw=1.0, label=f"majority class $c_{c+1}$") for c in range(3)]
fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=5.2, frameon=False, bbox_to_anchor=(0.5, 1.02))
fig.tight_layout(pad=0.2, w_pad=0.3, rect=(0, 0, 1, 0.9))
fig.savefig(os.path.join(out, "fig_wine.pdf"), dpi=300)
print(json.dumps(info, indent=1))
