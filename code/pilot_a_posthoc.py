# POST-HOC (not in PILOT_A_PLAN): per-type breakdown of the Q4 policies, and a type-level variant
import sys, json, numpy as np
sys.path.insert(0,'code')
import pilot_a as PA, k19_eval as E19
rows,P,M,IMG=PA.load()
items=sorted({i for i,_ in rows}); V=["clean"]+PA.DAM+list(PA.NEWV.values())
full=[i for i in items if all((i,v) in rows for v in V)]
keys=[(i,v) for i in full for v in V]; g=[i for i,_ in keys]; f=PA.gfolds(g)
y=np.array([rows[k]["wrong"] for k in keys],int)
XM=np.stack([M[rows[k]["key"]] for k in keys])
s1=E19._num([rows[k]["s1_tf"] for k in keys]); ve=E19._num([rows[k]["ve"] for k in keys]); q=E19._num([rows[k]["q"] for k in keys])
pl=PA.oof(XM,y,g,f); Z=np.column_stack([pl,E19.impute(s1,s1),E19.impute(ve,ve),np.where(np.isfinite(q),q,0.5)])
S_all=PA.oof_stack(Z,y,f); S={k:S_all[n] for n,k in enumerate(keys)}
def run(skip_types,t):
    res={c:[0,0,0] for c in ["clean"]+PA.DAM}
    for i in full:
        k=(i,"clean")
        if S[k]<=t: res["clean"][0]+= not rows[k]["wrong"]; res["clean"][1]+=rows[k]["wrong"]
        for c in PA.DAM:
            k=(i,c); kn=(i,PA.NEWV[c])
            if c in skip_types:
                if S[k]<=t: res[c][0]+= not rows[k]["wrong"]; res[c][1]+=rows[k]["wrong"]
                continue
            res[c][2]+=1
            if S[kn]<=t: res[c][0]+= not rows[kn]["wrong"]; res[c][1]+=rows[kn]["wrong"]
    n=len(full); tot=[sum(v[j] for v in res.values()) for j in range(3)]
    return {"per_type_right":{c:round(100*v[0]/n,1) for c,v in res.items()},"per_type_wrong":{c:round(100*v[1]/n,1) for c,v in res.items()},
            "right":100*tot[0]/(4*n),"wrong":100*tot[1]/(4*n),"requests":100*tot[2]/(4*n),"wa":100*tot[1]/max(tot[0]+tot[1],1)}
grid=np.quantile(S_all,np.linspace(0.01,1,100))
out={}
for name,skip in [("always",[]),("dark_answered_from_first",["lowlight"]),("dark+cover_first",["lowlight","occlude"])]:
    ok=[run(skip,t) for t in grid]; ok=[o for o in ok if o["wa"]<=17]; b=max(ok,key=lambda o:o["right"]); out[name]=b
# also same-t comparison: at always's t
print(json.dumps(out,indent=1))
# plain per type on TRAIN
for c in ["clean"]+PA.DAM+list(PA.NEWV.values()):
    print(c, 'plain right', round(100*np.mean([not rows[(i,c)]["wrong"] for i in full]),1))
