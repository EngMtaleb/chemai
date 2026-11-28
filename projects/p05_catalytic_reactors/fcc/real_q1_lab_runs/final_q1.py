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
rng=np.random.default_rng(0)
M=['simple rule','new runs only','properties only','ours']; E={k:{m:[] for m in M} for k in (1,2,3)}; PC={}; chosen=[]; shares={1:[],2:[],3:[]}
for c in sorted(r.cat.unique()):
    tr=r[r.cat!=c]; inner={}
    for p in MK:                       # inside the training catalysts only: which prior, and how much to trust a run
        offs=[];within=[];ab=[]
        for c2 in tr.cat.unique():
            t2=tr[tr.cat!=c2]; m2=MK[p]().fit(Z(t2),t2.z)
            for _,q in tr[tr.cat==c2].groupby('feed'):
                e=q.z.values-m2.predict(Z(q)); offs.append(e.mean()); within+=list(e-e.mean()); ab+=list(np.abs(q.conv.values-inv(m2.predict(Z(q)))))
        inner[p]=(np.mean(ab),max(1e-6,np.var(offs)-np.var(within)/5.5),np.var(within))
    p=min(inner,key=lambda k:inner[k][0]); chosen.append(p); _,tau2,s2=inner[p]; m=MK[p]().fit(Z(tr),tr.z)
    for f in r[r.cat==c].feed.unique():
        q=r[(r.cat==c)&(r.feed==f)].sort_values('cto').reset_index(drop=True); olds=list(tr[tr.feed==f].cat.unique())
        if not olds: continue
        pr=m.predict(Z(q))
        for k in (1,2,3):
            lam=tau2/(tau2+s2/k); shares[k].append(lam)
            for _ in range(40):
                sh=np.sort(rng.choice(len(q),k,replace=False)); hid=np.setdiff1d(np.arange(len(q)),sh); y=q.conv.values[hid]
                o=olds[rng.integers(len(olds))]; qo=r[(r.cat==o)&(r.feed==f)].sort_values('cto'); oc=np.interp(q.cto,qo.cto,qo.conv)
                e={'simple rule':y-(oc[hid]+(q.conv.values[sh]-oc[sh]).mean()),'new runs only':y-inv((q.z.values[sh]-q.lc.values[sh]).mean()+q.lc.values[hid]),'properties only':y-inv(pr[hid]),'ours':y-inv(pr[hid]+lam*(q.z.values[sh]-pr[sh]).mean())}
                for mm in M: E[k][mm]+=list(e[mm]); PC.setdefault((c,k,mm),[]).extend(list(e[mm]))
out={'mae':{k:{m:round(float(np.abs(v).mean()),3) for m,v in E[k].items()} for k in E},'share':{k:round(float(np.mean(v)),2) for k,v in shares.items()},'chosen':pd.Series(chosen).value_counts().to_dict(),'n_cases':{k:len(E[k]['ours']) for k in E}}
out['cats_better']={k:[int(sum(np.abs(PC[(c,k,'ours')]).mean()<np.abs(PC[(c,k,'simple rule')]).mean() for c in {a for (a,kk,_) in PC if kk==k})),len({a for (a,kk,_) in PC if kk==k})] for k in (1,2,3)}
out['gain_vs_simple_pct']={k:round(100*(1-out['mae'][k]['ours']/out['mae'][k]['simple rule']),1) for k in (1,2,3)}
json.dump(out,open('final_q1.json','w'),indent=1); print(json.dumps(out,indent=1))
