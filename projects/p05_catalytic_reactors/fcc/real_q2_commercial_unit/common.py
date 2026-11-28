import numpy as np, pandas as pd
import os
R=os.environ.get('CEP_FCC_DIR','./CEP-FCC-Benchmark/')  # clone https://github.com/Liangcao2018/CEP-FCC-Benchmark (MIT) and point here
def load():
    d=pd.read_csv(R+'data/fcc_masked_data.csv.zip'); m=pd.read_csv(R+'data/normalization_parameters.csv').set_index('Variable')
    cols=['Target']+[f'Feature_{i:02d}' for i in range(1,16)]
    return ((d[cols]-m.loc[cols,'Mean'].values)/m.loc[cols,'Std'].values).values.astype(np.float64)
W=10; N=103990; A=83192; B=93591   # sequences: target row = i+W ; train [0,A) val [A,B) test [B,N)
NAMES=['LCC','fossil feed','bio feed','out1','out2','fluff air','cat circ','O2','CO','riser T','preheat T','cooler steam','regen T','C/O','reactor T','conversion']
def r2(y,p): return 1-np.sum((y-p)**2)/np.sum((y-y.mean())**2)
def rmse(y,p): return float(np.sqrt(np.mean((y-p)**2)))
