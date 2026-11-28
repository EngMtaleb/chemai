from bcore import *; import lightgbm as lgb, warnings, json; warnings.filterwarnings('ignore')
from sklearn.linear_model import Ridge
out={}
# ---- setting A (authors'): train only, test once
y=Z[W:,0][:N]; last=F[W-1:W-1+N]; kl=list(np.load('keep_lgb.npy'))
mkL=lambda seed:lgb.LGBMRegressor(n_estimators=150,learning_rate=.05,num_leaves=15,min_child_samples=300,subsample=.7,subsample_freq=1,colsample_bytree=.8,verbose=-1,n_jobs=2,random_state=seed)
p=np.mean([mkL(s).fit(last[:A][:,kl],y[:A]).predict(last[B:][:,kl]) for s in range(5)],0)
out['A_test_R2']=r2(y[B:],p); out['A_test_NRMSE']=rmse(y[B:],p)/np.std(y[B:]); out['A_n']=len(p)
# ---- setting B: one revealed sample a day
X=feat(3)
def mk(samp):
    hist=lambda s:samp[samp<=s]
    def hold(s,q): return np.full(len(q),Y[s])
    def static(s,q): h=hist(s); m=Ridge(1.0).fit(X[h],Y[h]); return m.predict(X[q])+Y[s]-m.predict(X[[s]])[0]
    def diff(s,q): h=hist(s); return Y[s]+Ridge(1.0).fit(X[h[1:]]-X[h[:-1]],Y[h[1:]]-Y[h[:-1]]).predict(X[q]-X[s])
    return hold,static,diff
def runB(off):
    samp=np.arange(D+off,len(Y),D); fs=mk(samp); yy=[];pp=[[],[],[]];per=[]
    for s in samp[(samp>=TEST[0])&(samp<TEST[1])]:
        q=np.arange(s+1,min(s+D,TEST[1])); 
        if len(q)==0: continue
        yy.append(Y[q]); ps=[f(s,q) for f in fs]; [pp[i].append(ps[i]) for i in range(3)]; per.append([rmse(Y[q],x) for x in ps])
    yv=np.concatenate(yy); P=[np.concatenate(x) for x in pp]; per=np.array(per)
    return dict(n=len(yv),days=len(per),hold=rmse(yv,P[0]),static=rmse(yv,P[1]),diff=rmse(yv,P[2]),r2_hold=r2(yv,P[0]),r2_static=r2(yv,P[1]),r2_diff=r2(yv,P[2]),days_diff_better=int((per[:,2]<per[:,0]).sum()),worst_day_diff=float(per[:,2].max()),worst_day_hold=float(per[:,0].max())),(yv,P)
out['B_main'],(yv,P)=runB(0)
out['B_offsets']={o:{k:v for k,v in runB(o)[0].items() if k in('hold','static','diff')} for o in (24,48,72,96,120)}
np.savez('final_B_test.npz',y=yv,hold=P[0],static=P[1],diff=P[2])
json.dump(out,open('final.json','w'),indent=1,default=float); print(json.dumps(out,indent=1,default=float))
