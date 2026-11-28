from common import *; import lightgbm as lgb, time
from sklearn.linear_model import Ridge
Z=load(); y=Z[W:,0][:N]; F=Z[:,1:]
last=F[W-1:W-1+N]
FOLDS=[(int(N*a),int(N*(a+.1))) for a in (.3,.4,.5,.6,.7)]   # all inside train
mkR=lambda:Ridge(1.0)
mkL=lambda:lgb.LGBMRegressor(n_estimators=150,learning_rate=.05,num_leaves=15,min_child_samples=300,subsample=.7,subsample_freq=1,colsample_bytree=.8,verbose=-1,n_jobs=2)
def cv(X,mk): return float(np.mean([r2(y[a:b],mk().fit(X[:a],y[:a]).predict(X[a:b])) for a,b in FOLDS]))
def val(X,mk): return r2(y[A:B],mk().fit(X[:A],y[:A]).predict(X[A:B]))
for nm,mk in (('ridge',mkR),('lgb',mkL)):
    keep=list(range(15)); best=cv(last[:,keep],mk); print(nm,'all: cv %.3f val %.3f'%(best,val(last[:,keep],mk)))
    while len(keep)>3:
        sc=[(cv(last[:,[k for k in keep if k!=j]],mk),j) for j in keep]; s,j=max(sc)
        if s<=best+0.002: break
        best=s; keep.remove(j); print(nm,' drop',NAMES[j+1].ljust(13),'cv %.3f val %.3f'%(s,val(last[:,keep],mk)),flush=True)
    print(nm,'KEEP',[NAMES[k+1] for k in keep]); np.save(f'keep_{nm}.npy',np.array(keep))
