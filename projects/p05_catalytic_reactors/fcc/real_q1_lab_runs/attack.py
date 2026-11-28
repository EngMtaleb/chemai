import pandas as pd, numpy as np, json, warnings; warnings.filterwarnings('ignore')
from sklearn.gaussian_process import GaussianProcessRegressor as GP
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as C, DotProduct
from sklearn.ensemble import GradientBoostingRegressor
r=pd.read_csv('runs.csv'); r=r[~r.feed.isin([20,21])].reset_index(drop=True)
r['z']=np.log(r.conv/(100-r.conv)); r['lc']=np.log(r.cto); inv=lambda z:100/(1+np.exp(-z))
F=['kw','feedN','ma','lc']; mu=r[F].mean(); sd=r[F].std(); Z=lambda q:((q[F]-mu)/sd).values
class Lin:
    def fit(s,X,y): s.b=np.linalg.lstsq(np.column_stack([np.ones(len(X)),X]),y,rcond=None)[0]; return s
    def predict(s,X): return np.column_stack([np.ones(len(X)),X])@s.b
MK={'linear':Lin,'gaussian process':lambda:GP(C(1.0)*RBF(np.ones(4)*2)+DotProduct()+WhiteKernel(0.01),normalize_y=True),'boosting':lambda:GradientBoostingRegressor(n_estimators=200,max_depth=2,learning_rate=.05,subsample=.8,random_state=0)}
def run(prior='linear',share='learnt',seed=0):
    rng=np.random.default_rng(seed); E={1:[],2:[],3:[]}; percat={}
    for c in sorted(r.cat.unique()):
        tr=r[r.cat!=c]; m=MK[prior]().fit(Z(tr),tr.z)
        offs=[];within=[]
        for c2 in tr.cat.unique():
            t2=tr[tr.cat!=c2]; m2=(Lin() if prior!='linear' else Lin()).fit(Z(t2),t2.z)
            for _,q in tr[tr.cat==c2].groupby('feed'):
                e=q.z.values-m2.predict(Z(q)); offs.append(e.mean()); within+=list(e-e.mean())
        tau2=max(1e-6,np.var(offs)-np.var(within)/5.5); s2=np.var(within)
        for f in r[r.cat==c].feed.unique():
            q=r[(r.cat==c)&(r.feed==f)].sort_values('cto').reset_index(drop=True)
            if not len(tr[tr.feed==f]): continue
            pr=m.predict(Z(q))
            for k in (1,2,3):
                lam={'learnt':tau2/(tau2+s2/k),'full':1.0,'none':0.0}[share]
                for _ in range(20):
                    sh=np.sort(rng.choice(len(q),k,replace=False)); hid=np.setdiff1d(np.arange(len(q)),sh)
                    e=list(q.conv.values[hid]-inv(pr[hid]+lam*(q.z.values[sh]-pr[sh]).mean())); E[k]+=e; percat.setdefault((c,k),[]).extend(e)
    return {k:float(np.abs(v).mean()) for k,v in E.items()},{k:float(np.abs(v).mean()) for k,v in percat.items()}
out={}
for name,(p,s) in {'ours (linear prior, learnt share)':('linear','learnt'),'full correction (share = 1)':('linear','full'),'gaussian process prior, learnt share':('gaussian process','learnt'),'boosting prior, learnt share':('boosting','learnt')}.items():
    e,pc=run(p,s); out[name]=e; print('%-40s'%name,{k:round(v,2) for k,v in e.items()})
    if name.startswith('ours'): ours_pc=pc
# seeds stability of ours, and per catalyst against the simple rule
ss=[run('linear','learnt',s)[0] for s in range(1,6)]; print('ours over 5 other random draws, 1 run:',[round(x[1],2) for x in ss])
# simple rule per catalyst (same definition as fewshot.py)
rng=np.random.default_rng(0); sr={}
for c in sorted(r.cat.unique()):
    tr=r[r.cat!=c]
    for f in r[r.cat==c].feed.unique():
        q=r[(r.cat==c)&(r.feed==f)].sort_values('cto').reset_index(drop=True); olds=list(tr[tr.feed==f].cat.unique())
        if not olds: continue
        for k in (1,2,3):
            for _ in range(60):
                sh=np.sort(rng.choice(len(q),k,replace=False)); hid=np.setdiff1d(np.arange(len(q)),sh); o=olds[rng.integers(len(olds))]; qo=r[(r.cat==o)&(r.feed==f)].sort_values('cto'); oc=np.interp(q.cto,qo.cto,qo.conv)
                sr.setdefault((c,k),[]).extend(list(q.conv.values[hid]-(oc[hid]+(q.conv.values[sh]-oc[sh]).mean())))
for k in (1,2,3):
    cats=[c for (c,kk) in ours_pc if kk==k]; w=sum(ours_pc[(c,k)]<np.abs(sr[(c,k)]).mean() for c in cats); print(f'{k} run(s): ours better than the simple rule for {w} of {len(cats)} catalysts')
out['cats']={k:[int(sum(ours_pc[(c,k)]<np.abs(sr[(c,k)]).mean() for c in [c for (c,kk) in ours_pc if kk==k])),len([c for (c,kk) in ours_pc if kk==k])] for k in (1,2,3)}
json.dump(out,open('attack.json','w'),indent=1,default=float)
# real example for the deck: feed 16, three catalysts
ex={int(c):[[round(a,2),round(b,1)] for a,b in zip(q.cto,q.conv)] for c,q in r[r.feed==16].sort_values('cto').groupby('cat')}; print(ex); print(r[(r.feed==16)&(r.cat==7)].iloc[2].to_dict())
