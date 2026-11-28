from common import *; import lightgbm as lgb
from sklearn.linear_model import Ridge
Z=load(); y=Z[W:,0][:N]; F=Z[:,1:]
last=F[W-1:W-1+N]; mean10=np.stack([F[i:i+N] for i in range(W)]).mean(0)
print('target by block mean (10 blocks):',[round(y[i*N//10:(i+1)*N//10].mean(),2) for i in range(10)])
for j in range(15): print(NAMES[j+1].ljust(13),[round(last[i*N//10:(i+1)*N//10,j].mean(),2) for i in range(10)], 'corr tr %.2f val %.2f'%(np.corrcoef(last[:A,j],y[:A])[0,1],np.corrcoef(last[A:B,j],y[A:B])[0,1]))
def ev(name,Xa,mk):
    m=mk().fit(Xa[:A],y[:A]); print(name.ljust(28),'train %.3f val %.3f'%(r2(y[:A],m.predict(Xa[:A])),r2(y[A:B],m.predict(Xa[A:B]))))
ev('ridge last',last,lambda:Ridge(1.0)); ev('ridge mean10',mean10,lambda:Ridge(1.0))
ev('lgb last',last,lambda:lgb.LGBMRegressor(n_estimators=300,learning_rate=.03,num_leaves=15,min_child_samples=200,subsample=.7,subsample_freq=1,colsample_bytree=.7,verbose=-1))
# single features and leave-one-out for ridge
for j in range(15):
    m=Ridge(1.0).fit(np.delete(last,j,1)[:A],y[:A]); print(' drop',NAMES[j+1].ljust(13),'val %.3f'%r2(y[A:B],m.predict(np.delete(last,j,1)[A:B])))
