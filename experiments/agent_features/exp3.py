from common import *; import fe, json
X,y,g=load_train(); r=raw_aligned()
base=evaluate(make_fp(),X,y,g); ba,bp=per_fold(base['oof'],X,y,g)
out={}
def go(name, Xn, notes='', log=True, **kw):
    if log: res=run(name,Xn,y,g,notes,**kw)
    else: res=evaluate(make_fp(**kw),Xn,y,g)
    a,p=per_fold(res['oof'],Xn,y,g); d=a-ba; dp=p-bp
    print(f'{name}: AUC {res["auc"]:.4f} PR {res["pr_auc"]:.4f} dAUC {d.mean():+.4f} (folds {np.round(d,4)})  dPR {dp.mean():+.4f} wins {int((d>0).sum())}/5', flush=True)
    out[name]=dict(auc=res['auc'],pr=res['pr_auc'],dauc=float(d.mean()),dpr=float(dp.mean()),wins=int((d>0).sum()))
    json.dump(out,open('exp3.json','w'),indent=1)
H=fe.history(r,X); HE=fe.history_extra(r,X); M=fe.med_patterns(r); C=fe.comorbidity_flags(r); U=fe.utilisation(r,X)
HA=H.join(HE.drop(columns=['log_eid']))
go('hist_all_plus_extra', X.join(HA), 'history + extra prior-encounter features (incl eid gap)')
go('hist_noeid_plus_extra', X.join(HA.drop(columns=['eid_gap_prev'])), 'history + extra, no eid gap')
go('hist_all_plus_logeid', X.join(H).join(HE[['log_eid']]), 'history + log(encounter_id) calendar proxy')
go('hist_all_meds_comorb', X.join(H).join(M).join(C), 'history + med patterns + comorbidity flags')
# leave-one-out within hist_all
for c in H.columns:
    go(f'hist_all_minus_{c}', X.join(H.drop(columns=c)), log=False)
