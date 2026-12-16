from common import *; import fe, json
X,y,g=load_train(); r=raw_aligned()
base=evaluate(make_fp(),X,y,g); ba,bp=per_fold(base['oof'],X,y,g)
out={}
def go(name, Xn, notes='', **kw):
    res=run(name,Xn,y,g,notes,**kw); a,p=per_fold(res['oof'],Xn,y,g)
    d=a-ba; dp=p-bp
    print(f'   dAUC {d.mean():+.4f} (folds {np.round(d,4)})  dPR {dp.mean():+.4f} wins {int((d>0).sum())}/5')
    out[name]=dict(auc=res['auc'],pr=res['pr_auc'],dauc=float(d.mean()),dpr=float(dp.mean()),wins=int((d>0).sum()))
# seed noise
for s in [1,2]:
    def fp(X_tr,y_tr,X_va,s=s):
        X_tr,X_va=to_cat(X_tr,X_va); spw=(y_tr==0).sum()/(y_tr==1).sum()
        m=XGBClassifier(scale_pos_weight=spw,**{**XGB_PARAMS,'random_state':s}); m.fit(X_tr,y_tr); return m.predict_proba(X_va)[:,1]
    res=evaluate(fp,X,y,g); a,p=per_fold(res['oof'],X,y,g); print('seed',s,res['auc'],'dAUC',(a-ba).mean(),np.round(a-ba,4))
H=fe.history(r,X); U=fe.utilisation(r,X); C=fe.comorbidity_flags(r); D=fe.diag_groups(r); M=fe.med_patterns(r)
go('hist_nprior', X.join(H[['n_prior_enc']]), 'cumulative count of earlier encounters')
go('hist_noeidgap', X.join(H.drop(columns=['eid_gap_prev'])), 'all earlier-encounter features except encounter_id gap')
go('hist_all', X.join(H), 'all earlier-encounter features incl encounter_id gap proxy')
go('util', X.join(U), 'utilisation ratios/interactions')
go('comorb_flags', X.join(C), 'Elixhauser-like + acute flags from diag_1-3')
go('diag23_groups', X.join(D), 'diag_2/3 groups + n distinct groups')
go('med_patterns', X.join(M), 'medication pattern features')
json.dump(out,open('exp1.json','w'),indent=1)
