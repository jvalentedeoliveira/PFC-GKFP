"""Recompute every number quoted in the manuscript text from the raw results and compare."""
import sys, os, json, re
import numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze as A
R = A.load_all('results/main')
tex = open('paper/GKFP_classific_revised.tex').read()
ok = bad = 0
def chk(label, value, text_value, tol):
    global ok, bad
    good = abs(value - text_value) <= tol
    ok += good; bad += (not good)
    print(("OK  " if good else "BAD ") + f"{label}: computed {value:.6g}, text {text_value}")
def present(s):
    global ok, bad
    if s in tex: ok += 1
    else: bad += 1; print("MISSING in tex:", s)
MAIN = ["PFC", "SFC", "Chi", "KNN", "SVM", "DT"]
m, _ = A.mean_table(R, MAIN + ["SVM@d=all"], "acc")
fr = A.friedman(m[MAIN])
chk("chi2", fr["chi2"], 24.07, .005); chk("FF", fr["FF"], 5.54, .005); chk("p", fr["p"], 1.1e-4, .05e-4); chk("CD", fr["CD"], 1.38, .005)
for k, v in dict(SVM=2.13, KNN=3.23, SFC=3.58, DT=3.85, PFC=4.00, Chi=4.20).items(): chk("rank " + k, fr["ranks"][k], v, .005)
W = {r["other"]: r for r in A.wilcoxon_vs(m, "PFC", [c for c in MAIN if c != "PFC"])}
chk("SVM diff", 100 * W["SVM"]["diff"], -3.1, .05); chk("SVM pHolm", W["SVM"]["p_holm"], 3e-4, .5e-4)
assert (W["SVM"]["wins"], W["SVM"]["losses"]) == (6, 24)
for k, d, p in [("KNN", -1.7, .12), ("SFC", -1.0, .24), ("DT", -1.1, .47), ("Chi", -0.1, .81)]:
    chk(k + " diff", 100 * W[k]["diff"], d, .05); chk(k + " pHolm", W[k]["p_holm"], p, .005)
chk("SVM all mean", m["SVM@d=all"].mean(), .841, .0005); chk("SVM all - PFC", 100 * (m["SVM@d=all"].mean() - m["PFC"].mean()), 6.3, .05)
mr, _ = A.mean_table(R, MAIN, "acc", "refit")
chk("refit PFC", mr["PFC"].mean(), .758, .0005); chk("refit loss", 100 * (m["PFC"].mean() - mr["PFC"].mean()), 2.0, .05)
chk("refit max pHolm", max(r["p_holm"] for r in A.wilcoxon_vs(mr, "PFC", MAIN[1:])), 0.0043, 0.0007)
ABL = ["PFC", "GKFP-conv", "GK-IR", "GK-conv", "GKx5-IR", "GKx5-conv", "GKFP-alpha", "GKFP-CI", "PFC-full", "PFC-full-conv"]
a, _ = A.mean_table(R, ABL, "acc")
chk("abl friedman p", A.friedman(a[ABL[:9]])["p"], .11, .005)
def pair(x, y):
    r = A.wilcoxon_vs(a, x, [y])[0]; return r
r = pair("PFC", "GK-IR"); print("   GKFP-IR vs GK-IR", r["wins"], r["ties"], r["losses"]); chk("p", r["p"], .61, .005)
r = pair("PFC", "GKx5-IR"); chk("diff GKx5", -100 * r["diff"], .5, .05); chk("p", r["p"], .27, .005); print("  ", r["wins"], r["ties"], r["losses"])
r = pair("GKFP-conv", "GKx5-conv"); chk("p", r["p"], .023, .0005); print("  ", r["wins"], r["ties"], r["losses"])
r = pair("PFC", "GKFP-conv"); chk("IR gain", 100 * r["diff"], .5, .05); print("  ", r["wins"], r["ties"], r["losses"])
r = pair("GK-IR", "GK-conv"); chk("p", r["p"], .35, .005); print("  ", r["wins"], r["ties"], r["losses"])
r = pair("GKFP-alpha", "GKFP-CI"); chk("p", r["p"], .25, .005); print("  ", r["wins"], r["ties"], r["losses"])
r = pair("PFC", "PFC-full"); print("   diag vs full", r["wins"], r["ties"], r["losses"])
Wa = {x["other"]: x for x in A.wilcoxon_vs(a, "PFC", ABL[1:9])}
chk("IR pHolm", Wa["GKFP-conv"]["p_holm"], .04, .005)
nll, _ = A.mean_table(R, ["PFC", "GK-conv", "PFC-full"], "nll")
chk("nll PFC", nll["PFC"].mean(), .536, .0005); chk("nll GK-conv", nll["GK-conv"].mean(), .509, .0005); chk("nll full", nll["PFC-full"].mean(), .573, .0005)
k2 = json.load(open('report/key_numbers2.json'))
w2 = {r["other"]: r for r in k2["calib8_wilcoxon"]["nll"]}
chk("nll vs GK-conv pHolm", w2["GK-conv"]["p_holm"], .012, .0005); chk("nll vs SVM pHolm", w2["SVM"]["p_holm"], 5e-4, .5e-4)
print("   nll wins vs KNN/DT/DT-d3/Chi:", [w2[x]["wins"] for x in ("KNN", "DT", "DT-d3", "Chi")], [round(w2[x]["p_holm"], 5) for x in ("KNN", "DT", "DT-d3", "Chi")])
for met in ("brier", "ece"):
    w = {r["other"]: r for r in k2["calib8_wilcoxon"][met]}; chk(met + " vs SFC pHolm", w["SFC"]["p_holm"], 6e-4, .5e-4)
print("   calib Friedman p:", [k2["calib8"][x]["friedman"]["p"] for x in ("brier", "nll", "ece")])
sel = [run["sel"]["PFC"]["cfg"] for res in R.values() for run in res["runs"]]
chk("lambda=0.05 share", np.mean([c[3] == 0.05 for c in sel]), .55, .005); chk("alpha share", np.mean([c[5] == "alpha" for c in sel]), .74, .005)
chk("mean d PFC", np.mean([c[1] for c in sel]), 3.3, .05)
k = json.load(open('report/key_numbers.json'))
chk("PFC d=3", k["trade_d"]["PFC"]["3"], .766, .0005); chk("PFC all", k["trade_d"]["PFC"]["all"], .719, .0005)
c = k["complexity"]
for v, rr, cc in [("PFC", 6.5, 22.7), ("Chi", 43.1, 183.3), ("DT", 20.9, 129.3), ("DT-d3", 5.7, 14.9)]:
    chk(v + " rules", c[v]["rules"], rr, .05); chk(v + " cond", c[v]["cond"], cc, .5)
for g, v in [("1C", .734), ("2C", .771), ("3C", .778)]:
    chk("G=" + g, A.mean_table(R, ["PFC@G=" + g], "acc")[0].iloc[:, 0].mean(), v, .0005)
d3 = A.mean_table(R, ["PFC", "DT-d3"], "acc")[0]; r = A.wilcoxon_vs(d3, "PFC", ["DT-d3"])[0]; chk("DT-d3 p", r["p"], .72, .005); print("  ", r["wins"], r["ties"], r["losses"])
st = pd.read_csv('interp/stability.csv'); cl = st[~st.method.str.startswith("GK-spread")]
p = cl.pivot(index="dataset", columns="method", values="ari")
chk("ARI GK", p["GK"].mean(), .77, .005); chk("ARI .25", p["GKFP(0.25)"].mean(), .81, .005); chk("ARI 1", p["GKFP(1.0)"].mean(), .86, .005)
chk("ARI p", stats.wilcoxon(p["GKFP(1.0)"], p["GK"], zero_method="zsplit").pvalue, .031, .0005)
chk("ARI .25 p", stats.wilcoxon(p["GKFP(0.25)"], p["GK"], zero_method="zsplit").pvalue, .31, .005)
lc = cl.pivot(index="dataset", columns="method", values="logcond")
chk("logcond GK", lc["GK"].mean(), 2.06, .005); chk("logcond .25", lc["GKFP(0.25)"].mean(), 1.83, .005)
chk("logcond p", stats.wilcoxon(lc["GKFP(0.25)"], lc["GK"], zero_method="zsplit").pvalue, .52, .005)
sp = st[st.method.str.startswith("GK-spread")].pivot(index="dataset", columns="method", values="spread")
chk("spread d3", sp["GK-spread-d3"].mean(), 1.00, .005); chk("spread all", sp["GK-spread-dall"].mean(), .56, .005)
chk("spread n<", (sp["GK-spread-dall"] < sp["GK-spread-d3"]).sum(), 23, 0)
se = pd.read_csv('interp/semantic.csv'); g = se.groupby("method")[["coverage", "sim"]].mean()
chk("coverage", g.loc["PFC", "coverage"], .71, .005); chk("sim PFC", g.loc["PFC", "sim"], .76, .005)
chk("sim GK", g.loc["GK-conv", "sim"], .69, .005); chk("sim SFC", g.loc["SFC", "sim"], .61, .005)
for s in ["$\\chi^2_F=24.07$", "6.5 rules and 22.7 conditions", "0.734, 0.771 and 0.778", "(17/0/13, $p=0.72$)",
          "0.536 against 0.509", "22/3/5, $p_{\\mathrm{Holm}}=0.04$", "8/3/19, $p=0.023$", "13 wins, 2 ties, 15 losses",
          "18/1/11, $p=0.35$", "17/3/10, $p=0.25$", "in 74\\%", "in 55\\%", "6 wins and 24 losses", "0.81 ($\\lambda=0.25$, $p=0.31$)",
          "21 of 30 data sets, $p=0.031$", "15 of 30 data sets, $p=0.52$", "23 of the 26 data sets", "test accuracy 0.907"]:
    present(s)
print(f"\n{ok} checks OK, {bad} problems")
