from bcore import *; import sys, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge
from sklearn.gaussian_process import GaussianProcessRegressor as GP
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C, DotProduct
import lightgbm as lgb
X=feat(3)
def hist(s,K): h=SAMP[SAMP<=s]; return h[-K:] if K else h
def m_static(mk,K=0,sub=None):
    def f(s,rows):
        h=hist(s,K); c=sub if sub is not None else slice(None); m=mk().fit(X[h][:,c],Y[h]); return m.predict(X[rows][:,c])+(Y[s]-m.predict(X[[s]][:,c])[0])
    return f
def m_diff(mk,K=0,lags=(1,),blend=1.0):
    def f(s,rows):
        h=hist(s,K); dx=[];dy=[]
        for L in lags: dx.append(X[h[L:]]-X[h[:-L]]); dy.append(Y[h[L:]]-Y[h[:-L]])
        m=mk().fit(np.vstack(dx),np.concatenate(dy)); return Y[s]+blend*m.predict(X[rows]-X[s])
    return f
res={}
def go(name,f): r=run(f,VAL); res[name]=r; print(name.ljust(34),'rmse %.4f  hold %.4f  gain %5.1f%%  R2 %.3f'%(r['rmse'],r['hold'],r['gain'],r['r2']),flush=True)
go('hold (simple rule)',lambda s,rows:np.full(len(rows),Y[s]))
for K in (0,365,180,90,45):
    go(f'ridge static+offset K={K}',m_static(lambda:Ridge(1.0),K))
for K in (0,365,180,90):
    go(f'ridge diff lag1 K={K}',m_diff(lambda:Ridge(1.0),K))
go('ridge diff lags1-3 K=0',m_diff(lambda:Ridge(1.0),0,(1,2,3)))
go('ridge diff lags1-7 K=0',m_diff(lambda:Ridge(1.0),0,(1,2,3,5,7)))
mkL=lambda:lgb.LGBMRegressor(n_estimators=200,learning_rate=.03,num_leaves=7,min_child_samples=10,subsample=.8,subsample_freq=1,colsample_bytree=.7,verbose=-1,n_jobs=2)
go('lgb static+offset K=0',m_static(mkL,0))
go('lgb diff lags1-3 K=0',m_diff(mkL,0,(1,2,3)))
