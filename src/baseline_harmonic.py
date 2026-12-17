import numpy as np, pandas as pd, sys
d=pd.read_excel(sys.argv[1],sheet_name="Hour"); y=d["EST"].astype(float).values
T2,T3,P=1832,2064,24
F={"M2":0.0805114,"S2":0.0833333,"N2":0.0789992,"K1":0.0417807,"O1":0.0387307,"Q1":0.0372185,
   "M4":0.1610228,"MS4":0.1638447,"MK3":0.1222921,"MSf":0.0028219,"2N2":0.0774871,"S1":0.0416667}
def X(tt,names): 
    cols=[np.ones_like(tt)]
    for n in names: w=2*np.pi*F[n]*tt; cols+= [np.cos(w),np.sin(w)]
    return np.stack(cols,1)
tt=np.arange(len(y),dtype=float)
def rmse(a,b): return np.sqrt(np.mean((a-b)**2))
starts=np.arange(T2,T3-P+1); Y=np.stack([y[s:s+P] for s in starts])
for names in [["M2","S2","N2","K1","O1","Q1"],["M2","S2","N2","K1","O1","Q1","M4","MS4","MK3","MSf"],list(F)]:
    b,*_=np.linalg.lstsq(X(tt[:T2],names),y[:T2],rcond=None); h=X(tt,names)@b
    H=np.stack([h[s:s+P] for s in starts])
    print(len(names),"const: insample RMSE %.4f  test RMSE %.4f MAE %.4f"%(rmse(h[:T2],y[:T2]),rmse(Y,H),np.mean(abs(Y-H))))
    amp={n:np.hypot(b[1+2*i],b[2+2*i]) for i,n in enumerate(names)}
print({k:round(v,3) for k,v in amp.items()})
