"""Diagnóstico gratis de "tibieza": ¿el agente elige bien pero reparte probabilidad de más?
Compara, en train, agregar probabilidades vs. el voto más probable de cada agente (argmax) y el afilado
global o solo entre las dos grandes (LLA y PU). python scripts/diagnostico_tibieza.py"""
import sys; sys.path.insert(0,'scripts')
import numpy as np, pandas as pd
import diagnostico_identidades as D
ag, censo, s25, v25, s23, train, seccion = D.armar()
tr=pd.Index(train); w=v25.loc[tr]; real=s25.loc[tr,D.C25]
T_real = D.transiciones_ecologicas(s23.loc[tr, D.C23], s25.loc[tr, D.C25], v25.loc[tr])
for nombre, arch in D.CORRIDAS.items():
    A=D.respuestas(arch, ag); A=A[A.circuito.isin(tr)]
    for modo in ["prob","argmax"]:
        P=A[D.C25].copy()
        if modo=="argmax":
            P=pd.get_dummies(P.idxmax(axis=1)).reindex(columns=D.C25,fill_value=0).astype(float)
        s=P.mul(A["peso"],axis=0).groupby(A["circuito"]).sum(); s=s.div(s.sum(axis=1),axis=0).loc[tr]
        mae=np.average((s-real).abs().mean(axis=1)*100,weights=w)
        T=P.assign(v=A.voto_previo,p=A.peso).groupby("v").apply(lambda g: pd.Series(np.average(g[D.C25],weights=g.p,axis=0),index=D.C25))
        tot=(s.mul(w,axis=0).sum()/w.sum()*100).round(1).to_dict()
        print(f"{nombre:13s} {modo:6s} MAE train {mae:.2f} | HNP->PU {T.loc['HNP','PU']:.2f} JxC->LLA {T.loc['JxC','LLA']:.2f} LLA->LLA {T.loc['LLA','LLA']:.2f} | tot {tot}")
print("real tot", (real.mul(w,axis=0).sum()/w.sum()*100).round(1).to_dict())
print("--- afilado global y afilado solo entre LLA/PU (masa de chicos intacta) ---")
for nombre, arch in D.CORRIDAS.items():
    A=D.respuestas(arch, ag); A=A[A.circuito.isin(tr)]
    for g in [1,1.5,2,3,5,8]:
        res=[]
        for modo in ["global","grandes"]:
            P=A[D.C25].clip(lower=1e-6)
            if modo=="global":
                Q=P**g; Q=Q.div(Q.sum(axis=1),axis=0)
            else:
                big=P[["LLA","PU"]]; m=big.sum(axis=1); bg=big**g; bg=bg.div(bg.sum(axis=1),axis=0).mul(m,axis=0)
                Q=P.copy(); Q[["LLA","PU"]]=bg
            s=Q.mul(A["peso"],axis=0).groupby(A["circuito"]).sum(); s=s.div(s.sum(axis=1),axis=0).loc[tr]
            res.append(np.average((s-real).abs().mean(axis=1)*100,weights=w))
        print(f"{nombre:13s} g={g:<4} global {res[0]:.2f}  grandes {res[1]:.2f}")
