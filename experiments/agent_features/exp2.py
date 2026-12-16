from common import *; import fe, json
from infold import TargetEncoder, RareGrouper, chain
X,y,g=load_train(); r=raw_aligned()
base=evaluate(make_fp(),X,y,g); ba,bp=per_fold(base['oof'],X,y,g)
out={}
def go(name, Xn, notes='', **kw):
    res=run(name,Xn,y,g,notes,**kw); a,p=per_fold(res['oof'],Xn,y,g)
    d=a-ba; dp=p-bp
    print(f'   dAUC {d.mean():+.4f} (folds {np.round(d,4)})  dPR {dp.mean():+.4f} wins {int((d>0).sum())}/5', flush=True)
    out[name]=dict(auc=res['auc'],pr=res['pr_auc'],dauc=float(d.mean()),dpr=float(dp.mean()),wins=int((d>0).sum()))
D3=fe.diag_codes3(r); cols=list(D3.columns)
go('diag3d_native_rare50', X.join(D3), '3-digit diag_1/2/3 as native categories, rare(<50 in fold)->Rare', infold=chain(RareGrouper(cols,50)))
go('diag3d_te', X.join(D3), '3-digit diag_1/2/3 in-fold smoothed target encoding (m=50, inner GroupKFold OOF)', infold=chain(TargetEncoder(cols,g,m=50)))
go('specialty_te', X, 'medical_specialty in-fold TE added (category kept)', infold=chain(TargetEncoder(['medical_specialty'],g,m=50,keep=True)))
X2=X.copy(); X2['disp_x_adm_src']=r['discharge_disposition_id'].astype(str)+'_'+r['admission_source_id'].astype(str)
go('disp_x_src_te', X2, 'discharge x admission_source combo, in-fold TE', infold=chain(TargetEncoder(['disp_x_adm_src'],g,m=50)))
json.dump(out,open('exp2.json','w'),indent=1)
