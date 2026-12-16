from common import *; import fe, json
X,y,g=load_train(); r=raw_aligned()
base=evaluate(make_fp(),X,y,g); ba,bp=per_fold(base['oof'],X,y,g)
out={}
def go(name, Xn, notes='', **kw):
    res=run(name,Xn,y,g,notes,**kw); a,p=per_fold(res['oof'],Xn,y,g); d=a-ba; dp=p-bp
    print(f'   dAUC {d.mean():+.4f} (folds {np.round(d,4)})  dPR {dp.mean():+.4f} wins {int((d>0).sum())}/5', flush=True)
    out[name]=dict(auc=res['auc'],auc_sd=res['auc_sd'],pr=res['pr_auc'],dauc=float(d.mean()),dpr=float(dp.mean()),wins=int((d>0).sum()))
    json.dump(out,open('exp5.json','w'),indent=1)
H=fe.history(r,X).drop(columns=['eid_gap_prev']); M=fe.med_patterns(r); C=fe.comorbidity_flags(r)
go('hist_safe_meds_comorb', X.join(H).join(M).join(C), 'history(no eid) + med patterns + comorbidity flags')
go('hist_safe_meds', X.join(H).join(M), 'history(no eid) + med patterns')
core=['n_prior_enc','prior_emerg_adm','prior_los_sum','prev_los','prev_ninp_delta','prev_charlson','charlson_delta','prev_disp','same_d1_as_prev','d1_seen_before','prev_insulin']
go('hist_safe_core', X.join(H[core]), 'history(no eid, no prev_nmed_delta)')
# robustness: hist_safe with different seeds (paired vs baseline same seed)
for s in [1,2]:
    def mk(Xn,s=s):
        def fp(X_tr,y_tr,X_va):
            X_tr,X_va=to_cat(X_tr,X_va); spw=(y_tr==0).sum()/(y_tr==1).sum()
            m=XGBClassifier(scale_pos_weight=spw,**{**XGB_PARAMS,'random_state':s}); m.fit(X_tr,y_tr); return m.predict_proba(X_va)[:,1]
        return fp
    b=evaluate(mk(X),X,y,g); h=evaluate(mk(X.join(H)),X.join(H),y,g)
    print('seed',s,'base',round(b['auc'],4),'hist_safe',round(h['auc'],4),'d',round(h['auc']-b['auc'],4),'dPR',round(h['pr_auc']-b['pr_auc'],4),flush=True)
