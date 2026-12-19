import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pfcgk'))
import numpy as np, pandas as pd, gkfp as g
X=np.loadtxt('X.csv',delimiter=','); y=np.loadtxt('y.csv').astype(int); U0=np.loadtxt('U0.csv',delimiter=',')
for z in [0,1,5]:
    r=g.gkfp(X,6,m=2,zeta=z,U0=U0,gamma=1e-5)
    RV=pd.read_csv(f'R_V_{z}.csv').to_numpy(); RU=pd.read_csv(f'R_U_{z}.csv').to_numpy()
    beta=g.legacy_fuzeval(X,r['V'],r['M'])
    P=g.legacy_prelevant(beta,y,6,'alpha',0.41); pred=np.argmax(beta@P.T,1)+1
    P2=g.legacy_prelevant(beta,y,6,'ci',1.5); pred2=np.argmax(beta@P2.T,1)+1
    Rp=pd.read_csv(f'R_pred_{z}.csv').to_numpy()
    print(f"zeta={z} iter={r['iter']} obj={r['obj']:.10f} max|dV|={np.abs(RV-r['V']).max():.2e} max|dU|={np.abs(RU-r['U']).max():.2e} pred_alpha_equal={np.mean(Rp[:,0]==pred)} pred_ci_equal={np.mean(Rp[:,1]==pred2)}")
