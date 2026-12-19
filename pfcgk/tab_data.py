"""Table 1: data sets as used (two blocks of 15 rows)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data
df = data.describe_all()
src = {"UCI": "UCI", "UCI (Statlog)": "UCI", "KEEL": "KEEL", "PRTools": "PRT", "LKC": "LKC"}
mark = {"German": "$^a$", "CTG": "$^b$", "Australian": "$^c$"}
rows = []
for _, r in df.iterrows():
    n = f"{r.N}" if r.N == r.N_full else f"{r.N}$^*$"
    rows.append(f"{r.Dataset}{mark.get(r.Dataset,'')} & {n} & {r.D} & {r.C} & {src[r.Source]}")
half = (len(rows) + 1) // 2
L = ["\\begin{table}[t]", "\\centering", "\\scriptsize", "\\setlength{\\tabcolsep}{2.6pt}",
     "\\caption{Data sets as used: examples $N$, attributes $D$, classes $C$, source (PRT: PRTools). "
     "$^*$Stratified subset of 2000 examples (originals: CTG 2126, Magic 19020, Phoneme 5404, Segmentation 2310, Waveform 5000). "
     "$^a$Numerical attributes only. $^b$Target NSP. $^c$Statlog Australian credit.}",
     "\\label{names}", "\\resizebox{\\columnwidth}{!}{\\begin{tabular}{lrrrl|lrrrl}", "\\hline",
     "Data set & $N$ & $D$ & $C$ & Src. & Data set & $N$ & $D$ & $C$ & Src.\\\\", "\\hline"]
for i in range(half):
    right = rows[half + i] if half + i < len(rows) else "& & & &"
    L.append(rows[i] + " & " + right + " \\\\")
L += ["\\hline", "\\end{tabular}}", "\\end{table}"]
open(sys.argv[1], "w").write("\n".join(L) + "\n")
print("\n".join(L))
