from bcore import *; import warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge, HuberRegressor
from sklearn.gaussian_process import GaussianProcessRegressor as GP
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C, DotProduct
def hist(s,K): h=SAMP[SAMP<=s]; return h[-K:] if K else h
def phys(X):   # products that mimic flow x yield, on z-scores (model learns the offsets through the linear terms)
    ff,bf,conv,co,o2=X[:,0],X[:,1],X[:,14],X[:,12],X[:,6]
    return np.column_stack([X,ff*conv,bf*conv,ff*co,ff*bf,conv*co,ff*o2])
def m_diff(mk,X,K=0,lags=(1,),sub=None):
    def f(s,rows):
        h=hist(s,K); c=sub if sub is not None else slice(None)
        dx=np.vstack([X[h[L:]]-X[h[:-L]] for L in lags])[:,c]; dy=np.concatenate([Y[h[L:]]-Y[h[:-L]] for L in lags])
        return Y[s]+mk().fit(dx,dy).predict((X[rows]-X[s])[:,c])
    return f
def go(name,f):
    r=run(f,VAL); print(name.ljust(40),'rmse %.4f  gain %5.1f%%'%(r['rmse'],r['gain']),flush=True); return r['rmse']
mkR=lambda a=1.0:(lambda:Ridge(a))
for k in (1,2,3,6,10):
    X=feat(k); go(f'diff ridge smooth k={k}',m_diff(mkR(),X))
X=feat(2)
for a in (0.1,10,100): go(f'diff ridge alpha={a}',m_diff(mkR(a),X))
go('diff huber',m_diff(lambda:HuberRegressor(alpha=1e-3,max_iter=500),X))
P=phys(X); go('diff ridge + products',m_diff(mkR(),P)); go('diff ridge + products a=10',m_diff(mkR(10),P))
# backward selection on train-only folds (days inside train), then report val
TR=(W, A+W)
def trscore(f): 
    r=run(f,(int(A*.5),A+W)); return r['rmse']
keep=list(range(15)); best=trscore(m_diff(mkR(),X,sub=keep)); print('sel start (train 2nd half) %.4f'%best)
while len(keep)>4:
    sc=[(trscore(m_diff(mkR(),X,sub=[k for k in keep if k!=j])),j) for j in keep]; s,j=min(sc)
    if s>=best-0.0005: break
    best=s; keep.remove(j); print('  drop',NAMES[j+1],'%.4f'%s,flush=True)
print('KEEP',[NAMES[k+1] for k in keep]); np.save('keepB.npy',np.array(keep)); go('diff ridge selected',m_diff(mkR(),X,sub=keep))
# GP on differences
def mkGP(): return GP(C(1.0)*RBF(np.ones(len(keep))*3.0,(0.3,100))+DotProduct(1.0)+WhiteKernel(0.05),normalize_y=False,n_restarts_optimizer=0)
class GPd:
    def __init__(s): s.m=None
gpcache={}
def gp_f(s,rows,Kh=300,refit=7):
    h=hist(s,Kh); dx=(X[h[1:]]-X[h[:-1]])[:,keep]; dy=Y[h[1:]]-Y[h[:-1]]
    key=len(SAMP[SAMP<=s])//refit
    if key not in gpcache: gpcache.clear(); gpcache[key]=mkGP().fit(dx,dy).kernel_
    m=GP(gpcache[key],optimizer=None).fit(dx,dy); return Y[s]+m.predict((X[rows]-X[s])[:,keep])
go('diff GP (ARD RBF + linear), K=300',gp_f)
