from bcore import *; import warnings,time; warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge
def hist(s,K=0): h=SAMP[SAMP<=s]; return h[-K:] if K else h
c=np.cumsum(np.vstack([np.zeros((1,15)),F]),0)
def win(a,b):   # mean of rows t-b..t-a (a>=1)
    X=np.full_like(F,np.nan); t=np.arange(b,len(F)); X[b:]=(c[t-a+1]-c[t-b])/(b-a+1); return X
def go(name,f):
    r=run(f,VAL); print(name.ljust(46),'rmse %.4f  gain %5.1f%%'%(r['rmse'],r['gain']),flush=True); return r
def m_diff(X,a=1.0,wfun=None):
    def f(s,rows):
        h=hist(s); dx=X[h[1:]]-X[h[:-1]]; dy=Y[h[1:]]-Y[h[:-1]]
        w=None if wfun is None else wfun(s,h)
        return Y[s]+Ridge(a).fit(dx,dy,sample_weight=w).predict(X[rows]-X[s])
    return f
X3=win(1,3)
SETS={'1-3':[(1,3)],'1-3,4-9':[(1,3),(4,9)],'1-3,4-9,10-30':[(1,3),(4,9),(10,30)],'1-2,3-6,7-18,19-60':[(1,2),(3,6),(7,18),(19,60)],'1-6,7-36,37-144':[(1,6),(7,36),(37,144)]}
XS={k:np.hstack([win(a,b) for a,b in v]) for k,v in SETS.items()}
for k,X in XS.items():
    for a in (1,10,30): go(f'diff ridge lags {k} a={a}',m_diff(X,a))
# recency weights and regime-local weights
Xm=XS['1-3,4-9,10-30']
for hl in (60,120,240): go(f'recency half-life {hl}d',m_diff(Xm,10,lambda s,h,hl=hl:0.5**((len(h)-1-np.arange(1,len(h)))/hl)))
for tau in (2,3,5): go(f'regime-local tau={tau}',m_diff(Xm,10,lambda s,h,tau=tau:np.exp(-np.sum((X3[h[1:]]-X3[s])**2,1)/(2*15*tau**2/9))+1e-3))
# error against hours since the sample
r=[];f=m_diff(Xm,10)
E=[[] for _ in range(6)]; H=[[] for _ in range(6)]
for s in days(VAL):
    rows=np.arange(s+1,min(s+D,VAL[1])); p=f(s,rows)
    for i,t in enumerate(rows): E[(t-s)//24].append((Y[t]-p[i])**2); H[(t-s)//24].append((Y[t]-Y[s])**2)
print('rmse by 4-hour block since sample: model',[round(float(np.sqrt(np.mean(e))),3) for e in E],'hold',[round(float(np.sqrt(np.mean(e))),3) for e in H])
