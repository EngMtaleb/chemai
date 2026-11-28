from bcore import *; import warnings; warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge, HuberRegressor
import lightgbm as lgb
def hist(s,K=0): h=SAMP[SAMP<=s]; return h[-K:] if K else h
X=feat(3); keep=list(np.load('keepB.npy'))
def e_hold(s,q): return np.full(len(q),Y[s])
def e_static(s,q): h=hist(s,45); m=Ridge(1.0).fit(X[h],Y[h]); return m.predict(X[q])+Y[s]-m.predict(X[[s]])[0]
def e_static_all(s,q): h=hist(s); m=Ridge(1.0).fit(X[h],Y[h]); return m.predict(X[q])+Y[s]-m.predict(X[[s]])[0]
def e_diff(s,q): h=hist(s); return Y[s]+Ridge(1.0).fit(X[h[1:]]-X[h[:-1]],Y[h[1:]]-Y[h[:-1]]).predict(X[q]-X[s])
def e_diffsel(s,q): h=hist(s); return Y[s]+Ridge(1.0).fit((X[h[1:]]-X[h[:-1]])[:,keep],Y[h[1:]]-Y[h[:-1]]).predict((X[q]-X[s])[:,keep])
def e_diffrec(s,q): h=hist(s,180); return Y[s]+Ridge(1.0).fit(X[h[1:]]-X[h[:-1]],Y[h[1:]]-Y[h[:-1]]).predict(X[q]-X[s])
def e_huber(s,q): h=hist(s); return Y[s]+HuberRegressor(alpha=1e-3,max_iter=300).fit(X[h[1:]]-X[h[:-1]],Y[h[1:]]-Y[h[:-1]]).predict(X[q]-X[s])
def e_lgb(s,q):
    h=hist(s); dx=np.vstack([X[h[L:]]-X[h[:-L]] for L in (1,2,3)]); dy=np.concatenate([Y[h[L:]]-Y[h[:-L]] for L in (1,2,3)])
    return Y[s]+lgb.LGBMRegressor(n_estimators=200,learning_rate=.03,num_leaves=7,min_child_samples=10,subsample=.8,subsample_freq=1,colsample_bytree=.7,verbose=-1,n_jobs=2).fit(dx,dy).predict(X[q]-X[s])
EXP=dict(hold=e_hold,static45=e_static,static=e_static_all,diff=e_diff,diffsel=e_diffsel,diff180=e_diffrec,huber=e_huber,lgb=e_lgb)
import pickle,os
def build(rng,tag,warm=120):
    fn=f'exp_{tag}.pkl'
    if os.path.exists(fn): return pickle.load(open(fn,'rb'))
    ds=[s for s in SAMP if rng[0]-warm*D<=s<rng[1]]; out={}
    for s in ds:
        q=np.arange(s+1,s+D+1); q=q[q<len(Y)]; out[s]={k:f(s,q) for k,f in EXP.items()}; out[s]['q']=q
    pickle.dump(out,open(fn,'wb')); return out
P=build(VAL,'val'); names=list(EXP)
def score(comb,rng=VAL):
    yy=[];pp=[];hh=[]
    for s in days(rng):
        q=P[s]['q']; m=(q<s+D)&(q<rng[1]); 
        if m.sum()==0: continue
        pp.append(comb(s)[m]); yy.append(Y[q[m]]); hh.append(np.full(m.sum(),Y[s]))
    y=np.concatenate(yy);p=np.concatenate(pp);h=np.concatenate(hh); return rmse(y,p),100*(1-rmse(y,p)/rmse(y,h))
for k in names: print(k.ljust(30),'rmse %.4f gain %.1f%%'%score(lambda s,k=k:P[s][k]))
for b in (0.8,0.9): print(f'diff shrink {b}'.ljust(30),'rmse %.4f gain %.1f%%'%score(lambda s:Y[s]+b*(P[s]['diff']-Y[s])))
avg=lambda ks:(lambda s:np.mean([P[s][k] for k in ks],0))
for ks in (['diff','static45'],['diff','huber','static45'],['diff','static45','lgb'],['diff','diffsel','huber','static45','static','lgb'],['diff','lgb']): print(('mean '+'+'.join(ks)).ljust(46),'rmse %.4f gain %.1f%%'%score(avg(ks)))
# online aggregation: weights from each expert's error at the previous samples (its 24h-ahead prediction against the sample that arrived)
def agg(eta,M,ks=names):
    def comb(s):
        prev=[d for d in sorted(P) if d<s][-M:]; 
        if len(prev)<5: return avg(ks)(s)
        L=np.array([np.mean([(P[d][k][-1]-Y[d+D])**2 for d in prev if len(P[d]['q'])==D]) for k in ks])
        w=np.exp(-eta*(L-L.min())/ (L.min()+1e-9)); w/=w.sum(); return sum(wi*P[s][k] for wi,k in zip(w,ks))
    return comb
for eta in (0.5,1,2,5):
    for M in (14,30,60): print(f'online weights eta={eta} M={M}'.ljust(34),'rmse %.4f gain %.1f%%'%score(agg(eta,M)))
