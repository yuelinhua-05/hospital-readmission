from common import *; import json
X,y,g=load_train()
base=evaluate(make_fp(),X,y,g); ba,bp=per_fold(base['oof'],X,y,g)
out={}
for c in X.columns:
    res=evaluate(make_fp(drop=[c]),X,y,g); a,p=per_fold(res['oof'],X,y,g); d=a-ba
    out[c]=dict(dauc=float(d.mean()),dpr=float((p-bp).mean()),wins_when_dropped=int((d>0).sum()))
    print(c, round(d.mean(),4), int((d>0).sum()), flush=True)
    json.dump(out,open('exp4_ablation.json','w'),indent=1)
