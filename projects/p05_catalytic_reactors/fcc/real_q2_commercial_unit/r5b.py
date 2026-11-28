from bcore import *; import warnings,time; warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge
def hist(s,K=0): h=SAMP[SAMP<=s]; return h[-K:] if K else h
X=feat(3)
print('noise floor estimate (10-min diff std / sqrt2), val: %.4f'%(np.std(np.diff(Y[VAL[0]:VAL[1]]))/np.sqrt(2)))
def f(s,rows):
    h=hist(s); return Y[s]+Ridge(1.0).fit(X[h[1:]]-X[h[:-1]],Y[h[1:]]-Y[h[:-1]]).predict(X[rows]-X[s])
E=[[] for _ in range(6)]; H=[[] for _ in range(6)]; per=[]
for s in days(VAL):
    rows=np.arange(s+1,min(s+D,VAL[1])); 
    if len(rows)==0: continue
    p=f(s,rows); per.append((rmse(Y[rows],p),rmse(Y[rows],np.full(len(rows),Y[s]))))
    for i,t in enumerate(rows): E[(t-s)//24].append((Y[t]-p[i])**2); H[(t-s)//24].append((Y[t]-Y[s])**2)
print('rmse by 4-hour block: model',[round(float(np.sqrt(np.mean(e))),3) for e in E],'hold',[round(float(np.sqrt(np.mean(e))),3) for e in H])
per=np.array(per); print('days',len(per),'days model better than hold',int((per[:,0]<per[:,1]).sum()),'worst 5 day rmse',np.sort(per[:,0])[-5:].round(2))
# ceiling: same difference model but trained with dense labels (not allowed in our protocol; only to see the headroom)
tr=np.arange(200,A,7); 
import numpy.random as nr; rng=nr.default_rng(0); lag=rng.integers(1,D,len(tr)); ok=tr-lag>10
m=Ridge(1.0).fit(X[tr[ok]]-X[tr[ok]-lag[ok]],Y[tr[ok]]-Y[tr[ok]-lag[ok]])
r=run(lambda s,rows:Y[s]+m.predict(X[rows]-X[s]),VAL); print('CEILING dense-label diff ridge: rmse %.4f gain %.1f%%'%(r['rmse'],r['gain']))
import lightgbm as lgb
m2=lgb.LGBMRegressor(n_estimators=400,learning_rate=.03,num_leaves=15,min_child_samples=100,subsample=.7,subsample_freq=1,colsample_bytree=.7,verbose=-1).fit(np.hstack([X[tr[ok]]-X[tr[ok]-lag[ok]],X[tr[ok]-lag[ok]]]),Y[tr[ok]]-Y[tr[ok]-lag[ok]])
r=run(lambda s,rows:Y[s]+m2.predict(np.hstack([X[rows]-X[s],np.repeat(X[[s]],len(rows),0)])),VAL); print('CEILING dense-label diff lgb: rmse %.4f gain %.1f%%'%(r['rmse'],r['gain']))
