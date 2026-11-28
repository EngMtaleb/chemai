import pandas as pd, numpy as np, itertools, json
r=pd.read_csv('runs.csv'); r=r[~r.feed.isin([20,21])].reset_index(drop=True)
r['z']=np.log(r.conv/(100-r.conv)); r['lc']=np.log(r.cto)
inv=lambda z:100/(1+np.exp(-z))
X=lambda q:np.column_stack([np.ones(len(q)),q.kw,q.feedN,q.ma,q.lc])
print('runs',len(r),'pairs',r.groupby(['feed','cat']).ngroups,'catalysts',r.cat.nunique())
rng=np.random.default_rng(0); res={k:{m:[] for m in ('simple rule: old catalyst + shift','new runs only (kinetic line)','properties only (no test run)','ours: properties + learnt share of the runs')} for k in (1,2,3)}; lam_log={1:[],2:[],3:[]}
pairs=list(r.groupby(['feed','cat']).groups)
for c in sorted(r.cat.unique()):
    tr=r[r.cat!=c]; b=np.linalg.lstsq(X(tr),tr.z,rcond=None)[0]
    # variance pieces from the training catalysts (nested: each pair's residual with a model fitted without its catalyst)
    offs=[];within=[]
    for c2 in tr.cat.unique():
        t2=tr[tr.cat!=c2]; b2=np.linalg.lstsq(X(t2),t2.z,rcond=None)[0]
        for (f,_),q in tr[tr.cat==c2].groupby(['feed','cat']):
            e=q.z.values-X(q)@b2; offs.append(e.mean()); within+=list(e-e.mean())
    tau2=max(1e-6,np.var(offs)-np.var(within)/5.5); s2=np.var(within)
    for f in r[r.cat==c].feed.unique():
        q=r[(r.cat==c)&(r.feed==f)].sort_values('cto').reset_index(drop=True)
        olds=[o for o in tr[tr.feed==f].cat.unique()]
        if not olds: continue
        prior=X(q)@b
        for k in (1,2,3):
            lam=tau2/(tau2+s2/k); lam_log[k].append(lam)
            for _ in range(20):
                sh=np.sort(rng.choice(len(q),k,replace=False)); hid=np.setdiff1d(np.arange(len(q)),sh)
                # simple rule (in conversion units): old catalyst's curve at the same C/O + mean shift at the shown runs
                o=olds[rng.integers(len(olds))]; qo=r[(r.cat==o)&(r.feed==f)].sort_values('cto'); oc=np.interp(q.cto,qo.cto,qo.conv)
                p=oc[hid]+(q.conv.values[sh]-oc[sh]).mean(); res[k]['simple rule: old catalyst + shift']+=list(q.conv.values[hid]-p)
                # new runs only: z = a + 1*ln(C/O) (second-order kinetics), a from the shown runs
                a=(q.z.values[sh]-q.lc.values[sh]).mean(); res[k]['new runs only (kinetic line)']+=list(q.conv.values[hid]-inv(a+q.lc.values[hid]))
                res[k]['properties only (no test run)']+=list(q.conv.values[hid]-inv(prior[hid]))
                off=lam*(q.z.values[sh]-prior[sh]).mean(); res[k]['ours: properties + learnt share of the runs']+=list(q.conv.values[hid]-inv(prior[hid]+off))
out={}
for k in res:
    print(f'--- {k} test run(s) shown; share of the correction used: {np.mean(lam_log[k]):.2f}')
    for m,v in res[k].items(): v=np.array(v); out[f'{k}|{m}']=float(np.abs(v).mean()); print('   %-46s MAE %.2f  (n=%d)'%(m,np.abs(v).mean(),len(v)))
json.dump(out,open('fewshot.json','w'),indent=1)
