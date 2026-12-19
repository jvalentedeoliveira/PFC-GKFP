import os, sys; sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'pfcgk'))
import numpy as np, data
X,y,_,_ = data.load('Wine'); X=(X-X.mean(0))/X.std(0,ddof=1)
np.savetxt('X.csv',X,delimiter=','); np.savetxt('y.csv',y+1,fmt='%d')
rng=np.random.default_rng(7); np.savetxt('U0.csv',rng.random((len(y),6)),delimiter=',')
