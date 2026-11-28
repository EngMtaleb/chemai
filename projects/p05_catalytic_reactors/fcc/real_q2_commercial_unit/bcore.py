from common import *
Z=load(); Y=Z[:,0]; F=Z[:,1:]
D=144
def feat(k=3):            # causal features for target row t: mean of rows t-k..t-1
    c=np.cumsum(np.vstack([np.zeros((1,15)),F]),0); X=np.full_like(F,np.nan); X[k:]=(c[k:-1]-c[:-k-1])/k; return X
SAMP=np.arange(D,len(Y),D)                # rows where the "laboratory" value is revealed
VAL=(A+W,B+W); TEST=(B+W,N+W)
def days(rng): return [s for s in SAMP if rng[0]<=s and s+D<=rng[1]+D and s<rng[1]]
def run(pred_day,rng,verbose=False):
    """pred_day(s, rows)->predictions for rows (s<rows<s+D); may use Y only at SAMP rows <= s"""
    yy=[];pp=[];hh=[]
    for s in days(rng):
        rows=np.arange(s+1,min(s+D,rng[1])); 
        if len(rows)==0: continue
        pp.append(pred_day(s,rows)); yy.append(Y[rows]); hh.append(np.full(len(rows),Y[s]))
    y=np.concatenate(yy);p=np.concatenate(pp);h=np.concatenate(hh)
    return dict(rmse=rmse(y,p),hold=rmse(y,h),gain=100*(1-rmse(y,p)/rmse(y,h)),r2=r2(y,p),r2hold=r2(y,h),n=len(y))
