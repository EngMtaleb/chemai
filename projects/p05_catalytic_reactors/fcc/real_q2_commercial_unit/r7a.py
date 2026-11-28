from common import *; import lightgbm as lgb, warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge
from catboost import CatBoostRegressor
Z=load(); y=Z[W:,0][:N]; F=Z[:,1:]; last=F[W-1:W-1+N]; m3=np.stack([F[W-1-i:W-1-i+N] for i in range(3)]).mean(0)
kl=list(np.load('keep_lgb.npy')); kr=list(np.load('keep_ridge.npy'))
mkL=lambda seed=0:lgb.LGBMRegressor(n_estimators=150,learning_rate=.05,num_leaves=15,min_child_samples=300,subsample=.7,subsample_freq=1,colsample_bytree=.8,verbose=-1,n_jobs=2,random_state=seed)
P={}
P['lgb sel']=np.mean([mkL(s).fit(last[:A][:,kl],y[:A]).predict(last[A:B][:,kl]) for s in range(5)],0)
P['lgb sel mean3']=np.mean([mkL(s).fit(m3[:A][:,kl],y[:A]).predict(m3[A:B][:,kl]) for s in range(5)],0)
P['cat sel']=CatBoostRegressor(iterations=400,learning_rate=.05,depth=5,l2_leaf_reg=10,verbose=0,thread_count=2).fit(last[:A][:,kl],y[:A]).predict(last[A:B][:,kl])
P['ridge sel']=Ridge(1.0).fit(last[:A][:,kr],y[:A]).predict(last[A:B][:,kr])
P['lgb all']=mkL().fit(last[:A],y[:A]).predict(last[A:B])
for k,v in P.items(): print(k.ljust(24),'val R2 %.3f'%r2(y[A:B],v))
for ks in (['lgb sel','cat sel'],['lgb sel','cat sel','ridge sel'],['lgb sel mean3','cat sel']): print('+'.join(ks).ljust(34),'val R2 %.3f'%r2(y[A:B],np.mean([P[k] for k in ks],0)))
