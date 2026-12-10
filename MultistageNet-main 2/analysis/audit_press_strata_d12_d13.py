"""Read-only stratified recomputation of signed D12/D13 predictions, selections and intervals."""
from pathlib import Path

import numpy as np
import pandas as pd

import run_physical_stage3_d13 as physical
import run_stage23_d12 as d12
from summarize_stage23_d12 import weighted_rank_association

BASE=d12.ROOT/"save/analysis"
D12=d12.DEFAULT
D13=physical.D13
P3=physical.OUT
LOG=BASE/"msd_logbook_context_20261203"
OUT=BASE/"press_strata_d12_d13_20261203"
KEY=d12.KEY
PRESS=["Compression cycle fill depth_p","Main compression force_p"]
FAMILIES=["rf","hgb","action_stage","physical_real","physical_bootstrap","d12_selected",
          "rf_state_only","hgb_state_only"]
CONTRASTS={"rf_action_minus_state":("rf","rf_state_only"),"hgb_action_minus_state":("hgb","hgb_state_only"),
           "bootstrap_minus_real":("physical_bootstrap","physical_real")}


def save(name,frame):
    frame.to_csv(OUT/(name+".csv"),mode="x",index=False,encoding="utf-8-sig")


def read(p,name):
    return pd.read_csv(p/(name+".csv"))


def labeled():
    source=d12.r2.OUT/"fold_roles.csv"
    r=pd.read_csv(source,parse_dates=["T","tau","Entered_Time"]).query("role=='test'").copy()
    assert len(r)==393 and r.tablet_label_id.is_unique and r.Batch_ID.nunique()==67
    m=pd.read_csv(d12.r2.MACHINE,usecols=["row_idx","TimeStamp","Batch_ID",*PRESS],
                  parse_dates=["TimeStamp"]).set_index("row_idx").sort_index()
    a=r.row_idx.to_numpy()
    h=m.loc[(a[:,None]-np.arange(15,1,-1)).ravel()]
    assert np.all(h.Batch_ID.to_numpy().reshape(-1,14)==r.Batch_ID.to_numpy()[:,None])
    assert np.array_equal(h.TimeStamp.to_numpy().reshape(-1,14),r["T"].to_numpy()[:,None]-
                          np.arange(15,1,-1)*np.timedelta64(1,"m"))
    for suffix,k in [("anchor",0),("prev",2),("obs",1)]:
        s=m.loc[a-k]
        assert np.array_equal(s.TimeStamp,r["T"]-pd.Timedelta(minutes=k))
        assert np.array_equal(s.Batch_ID,r.Batch_ID)
        v=s[PRESS[0]].to_numpy()
        force=s[PRESS[1]].to_numpy()
        assert np.isfinite(v).all() and np.isfinite(force).all()
        r["fill_"+suffix]=v
        r["force_"+suffix]=force
        r["regime_"+suffix]=np.where(v<5,"low","high")
        r["active_"+suffix]=(v>1)&(force>5)
    r["prev_bucket_start"]=r["T"]-pd.Timedelta(minutes=2)
    r["prev_bucket_right"]=r.tau
    r["obs_bucket_start"]=r.tau
    hv=h[PRESS[0]].to_numpy().reshape(-1,14)
    hf=h[PRESS[1]].to_numpy().reshape(-1,14)
    valid=np.isfinite(hv)&np.isfinite(hf)
    state=(hv>1)&(hf>5)
    band=hv>=5
    r["pre_active_minutes"]=state.sum(axis=1)
    r["pre_missing_press_minutes"]=(~valid).sum(axis=1)
    comparable=valid[:,:-1]&valid[:,1:]
    r["pre_active_switches"]=((state[:,:-1]!=state[:,1:])&comparable).sum(axis=1)
    r["pre_fill_switches"]=((band[:,:-1]!=band[:,1:])&comparable).sum(axis=1)
    r["pre_window"]=np.select([~valid.all(axis=1),state.all(axis=1),~state.any(axis=1)],
                              ["incomplete","all_active","all_inactive"],default="mixed")
    r["pre_active_last"]=np.where(r.active_prev,"active","inactive")
    r["pre_to_obs_switch"]=r.active_prev.ne(r.active_obs)
    r["obs_to_entry_switch"]=r.active_obs.ne(r.active_anchor)
    log=read(LOG,"hardness_timestamp_audit")
    q=r.merge(log[["tablet_label_id","fold","Batch_ID","original_row","entered_time","status","band_offset_0",
                   "band_offset_-1","band_offset_-2","cu_time","cu_row","paired_cu_band","entered_minus_paired_cu_min"]],
              on=["tablet_label_id","fold","Batch_ID"],validate="one_to_one")
    assert len(q)==393 and q.status.eq("included").all()
    assert pd.to_datetime(q.entered_time).eq(q.Entered_Time).all()
    for phase,k in [("anchor",0),("obs",-1),("prev",-2)]:
        assert q["regime_"+phase].eq(q[f"band_offset_{k}"]).all()
    assert q.regime_anchor.value_counts().to_dict()=={"high":340,"low":53}
    strategy=read(D12,"h3_strategies").query("strategy=='Penalized Nominal'")
    co=q.merge(strategy[KEY+["available","all_five_common","reason"]],on=KEY,validate="one_to_one")
    assert len(co)==393 and co.available.sum()==370 and co.all_five_common.sum()==299
    co=co.rename(columns={"available":"search_eligible","all_five_common":"hold_common","reason":"search_reason"})
    hold=read(D12,"h3_strategies").query("strategy=='Hold'")
    co=co.merge(hold[KEY+["reason"]].rename(columns={"reason":"hold_reason"}),on=KEY,validate="one_to_one")
    save("cohort_strata",co)
    names=["regime_anchor","regime_prev","regime_obs","active_anchor","active_prev","active_obs","pre_window",
           "pre_active_switches","pre_fill_switches","pre_missing_press_minutes","search_eligible","hold_common"]
    save("identity_crosswalk_counts",co.groupby(names,dropna=False).agg(n=("tablet_label_id","size"),
                                                                       batches=("Batch_ID","nunique")).reset_index())
    return co


def strata(frame):
    for dim,column in [("anchor_fill","regime_anchor"),("predecision_last_bucket","pre_active_last"),
                       ("predecision_history","pre_window")]:
        for level,q in frame.groupby(column,sort=True):
            yield dim,level,q
    yield "all","all",frame


def with_strata(frame,cohort):
    return frame.merge(cohort[KEY+["regime_anchor","pre_active_last","pre_window","search_eligible","hold_common",
                                 "hold_reason"]],on=KEY,validate="many_to_one")


def folds(q):
    yield 0,q
    yield from q.groupby("fold")


def predict(cohort):
    p=read(D13,"observation_predictions").query("role=='test'").rename(columns={
        "physical_real__fixed704":"physical_real","physical_bootstrap__fixed704":"physical_bootstrap",
        "prediction_kp":"d12_selected"})
    a=read(D12,"predictions_blind").query("role=='test'")
    cmp=p.merge(a,on=KEY,suffixes=("","_d12"),validate="one_to_one")
    for n in ("rf","hgb","action_stage"):
        assert np.array_equal(cmp[n],cmp[n+"_d12"])
    p=with_strata(p.merge(a[KEY+["rf_state_only","hgb_state_only"]],on=KEY,validate="one_to_one"),cohort)
    e=p[KEY+["regime_anchor","pre_active_last","pre_window","observed_kp"]].copy()
    for n in FAMILIES:
        e[n]=abs(p[n]-p.observed_kp)
    parts, pair, rows=[],[],[]
    for dim,group,g in strata(e):
        for fold,f in folds(g):
            for model in FAMILIES:
                batch=f.groupby("Batch_ID")[model].mean()
                rows.append(dict(dimension=dim,stratum=group,fold=fold,model=model,n=len(f),batches=len(batch),
                                 sample_mae_kp=f[model].mean(),batch_mae_kp=batch.mean(),
                                 worst_batch=int(batch.idxmax()),worst_batch_mae_kp=batch.max()))
            for label,(a,b) in CONTRASTS.items():
                d=f[a]-f[b]
                per=d.groupby(f.Batch_ID).mean()
                lo,hi=physical.paired_ci(per)
                pair.append(dict(dimension=dim,stratum=group,fold=fold,contrast=label,n=len(f),batches=len(per),
                                 sample_delta_kp=d.mean(),batch_delta_kp=per.mean(),low=lo,high=hi,
                                 improved_batches=int(per.lt(0).sum()),worst_batch=int(per.idxmax()),worst_delta=per.max()))
        g1=g.copy()
        for label,(a,b) in CONTRASTS.items():
            g1[label]=g1[a]-g1[b]
        parts.append(g1.groupby(["fold","Batch_ID"])[FAMILIES+list(CONTRASTS)].mean().join(
            g1.groupby(["fold","Batch_ID"]).size().rename("n")).reset_index().assign(dimension=dim,stratum=group))
    save("prediction_errors",e)
    save("prediction_by_fold",pd.DataFrame(rows))
    save("prediction_by_batch",pd.concat(parts,ignore_index=True))
    save("prediction_paired",pd.DataFrame(pair))
    contributions=[]
    full_counts=e.groupby("Batch_ID").size()
    for label,(a,b) in CONTRASTS.items():
        d=e[a]-e[b]
        for regime,x in e.assign(delta=d).groupby("regime_anchor"):
            batch_totals=x.groupby("Batch_ID").delta.sum().reindex(full_counts.index,fill_value=0)
            contributions.append(dict(contrast=label,stratum=regime,n=len(x),batches=x.Batch_ID.nunique(),
                sample_contribution=x.delta.sum()/len(e),batch_contribution=(batch_totals/full_counts).mean()))
    save("prediction_gain_decomposition",pd.DataFrame(contributions))
    return e


def h3(cohort,err):
    runs=read(D13,"selections_blind").rename(columns={"own_q_improvement":"quality_improvement_kp",
        "distance_delta":"delta_joint_distance","own_cost_improvement":"objective_improvement_kp"})
    historical=read(D12,"h3_strategies").assign(policy="d12_selected")
    runs=pd.concat([runs,historical],ignore_index=True)
    a=with_strata(runs.drop(columns="hold_reason",errors="ignore"),cohort)
    assert len(a)==393*6*5 and a.groupby(["policy","strategy"]).size().eq(393).all()
    summary,bybatch,rejections=[],[],[]
    metrics=["quality_improvement_kp","delta_joint_distance","movement_mm","movement_observed_mm","objective_improvement_kp"]
    for dim,s,q in strata(a):
        for subset,v in [("all393",q),("search370",q[q.search_eligible]),("hold299",q[q.hold_common])]:
            for fold,f in folds(v):
                for (policy,strategy),g in f.groupby(["policy","strategy"]):
                    ident=dict(dimension=dim,stratum=s,subset=subset,fold=fold,policy=policy,strategy=strategy)
                    b=g.groupby("Batch_ID")[metrics].mean()
                    avg=b.mean().to_dict()
                    for col in ("quality_improvement_kp","delta_joint_distance","objective_improvement_kp"):
                        lo,hi=physical.paired_ci(b[col])
                        avg[col+"_low"],avg[col+"_high"]=lo,hi
                    summary.append(dict(**ident,n=len(g),available=int(g.available.sum()),batches=len(b),
                        batches_available=g.loc[g.available,"Batch_ID"].nunique(),**avg))
                    if fold:
                        bybatch.append(b.join(g.groupby("Batch_ID").available.agg(n="size",available="sum")).reset_index().assign(**ident))
                if subset=="all393":
                    rejections.append(f.groupby(["policy","strategy","available","reason"],dropna=False).size().reset_index(name="states")
                                      .assign(dimension=dim,stratum=s,fold=fold))
    save("h3_policy_by_fold",pd.DataFrame(summary))
    save("h3_policy_by_batch",pd.concat(bybatch))
    save("h3_rejections",pd.concat(rejections))
    x=read(D12,"test_observed")[KEY+["joint_distance","joint_tail"]].merge(
        err,on=KEY,validate="one_to_one")
    rows,batches=[],[]
    for dim,s,q in strata(x):
        for fold,f in folds(q):
            for model in FAMILIES[:6]:
                z=f.assign(abs_error_kp=f[model])
                rho,lo,hi=weighted_rank_association(z,"joint_distance")
                per=z.groupby(["Batch_ID","joint_tail"]).abs_error_kp.mean().unstack()
                paired=(per[True]-per[False]).dropna() if {True,False}.issubset(per) else pd.Series(dtype=float)
                plo,phi=physical.paired_ci(paired)
                rows.append(dict(dimension=dim,stratum=s,fold=fold,model=model,n=len(z),batches=z.Batch_ID.nunique(),
                    rho_sample=z.joint_distance.corr(z.abs_error_kp,method="spearman"),rho_batch=rho,low=lo,high=hi,
                    support_tail=int(z.joint_tail.sum()),paired_batches=len(paired),tail_minus_core_kp=paired.mean(),
                    tail_low=plo,tail_high=phi))
                if fold:
                    batches.append(z.groupby(["Batch_ID","joint_tail"]).agg(n=("abs_error_kp","size"),
                        mae_kp=("abs_error_kp","mean"),mean_joint_distance=("joint_distance","mean")).reset_index()
                        .assign(dimension=dim,stratum=s,fold=fold,model=model))
    save("h3_observed_association",pd.DataFrame(rows))
    save("h3_observed_by_batch",pd.concat(batches))


def h4_intervals(cohort):
    p=read(P3,"observation_intervals")
    old=read(D12,"test_observed_intervals").assign(model="d12_selected")
    x=with_strata(pd.concat([p,old],ignore_index=True),cohort)
    assert len(x)==393*24
    assert (x.abs_error_kp.le(x.half_width_kp)==x.covered).all()
    assert np.allclose(x.upper_kp-x.lower_kp,x.width_kp)
    spec=["model","scale","aggregation","alpha"]
    results, paired, batches=[],[],[]
    full_counts=cohort.groupby("Batch_ID").size()
    for dim,group,q in strata(x):
        for s,g in q.groupby(spec):
            for fold,f in folds(g):
                b=f.groupby("Batch_ID").agg(n=("covered","size"),coverage=("covered","mean"),
                    complete_within_stratum=("covered","all"),mean_width_kp=("width_kp","mean"))
                b["fully_in_stratum"]=b.n.eq(full_counts.loc[b.index])
                if fold:
                    batches.append(b.reset_index().assign(dimension=dim,stratum=group,fold=fold,**dict(zip(spec,s))))
                real_group=b[b.fully_in_stratum]
                results.append(dict(dimension=dim,stratum=group,fold=fold,**dict(zip(spec,s)),n=len(f),batches=len(b),
                    sample_coverage=f.covered.mean(),batch_coverage=b.coverage.mean(),
                    within_stratum_complete_n=int(b.complete_within_stratum.sum()),
                    full_batch_denominator=len(real_group),full_batch_complete_n=int(real_group.complete_within_stratum.sum()),
                    mean_width_kp=f.width_kp.mean(),batch_mean_width_kp=b.mean_width_kp.mean(),
                    median_width_kp=f.width_kp.median(),q90_width_kp=f.width_kp.quantile(.9),
                    q95_width_kp=f.width_kp.quantile(.95),max_width_kp=f.width_kp.max(),
                    worst_batch=int(b.coverage.idxmin()),worst_coverage=b.coverage.min()))
        for settings,g in q[q.model.ne("d12_selected")].groupby(spec[1:]):
            for fold,f in folds(g):
                z=f.pivot(index=KEY,columns="model",values=["width_kp","covered"]).astype(float)
                for col in ("width_kp","covered"):
                    d=z[col]["physical_bootstrap"]-z[col]["physical_real"]
                    b=d.groupby(level="Batch_ID").mean()
                    lo,hi=physical.paired_ci(b)
                    paired.append(dict(dimension=dim,stratum=group,fold=fold,**dict(zip(spec[1:],settings)),
                        metric=col,n=len(d),batches=len(b),batch_delta=b.mean(),low=lo,high=hi,
                        n_changed=int(d.ne(0).sum()),sample_delta=d.mean()))
    save("h4_coverage_by_fold",pd.DataFrame(results))
    save("h4_coverage_by_batch",pd.concat(batches))
    save("h4_paired_bootstrap_interval_effect",pd.DataFrame(paired))


def d12_choices():
    b=read(D12,"robust_comparison")
    c=read(D12,"candidate_intervals")
    spec=KEY+["scale","aggregation","alpha"]
    assert not c.duplicated(spec+["candidate_id"]).any() and not b.duplicated(spec).any()
    old=c.loc[c.candidate_id.eq(0),spec+["Q","score","joint_distance"]].rename(
        columns={"Q":"obs_q","score":"obs_cost","joint_distance":"obs_dist"})
    p=b.merge(old,on=spec,validate="one_to_one")
    p["switched"]=p.changed
    for pref,side in [("nominal","nominal"),("robust","robust")]:
        p[pref+"_nominal_gain"]=p.obs_q-p["Q_"+side]
        p[pref+"_cost_gain"]=p.obs_cost-p["score_"+side]
        p[pref+"_move_mm"]=p["movement_mm_"+side]
        p[pref+"_distance_delta"]=p["joint_distance_"+side]-p.obs_dist
    return p.assign(model="d12_selected")


def h4_choices(cohort):
    p=read(P3,"choices_blind").drop(columns=["hold_reason"],errors="ignore")
    opts=with_strata(pd.concat([p,d12_choices()],ignore_index=True),cohort)
    fields=["nominal_gain","cost_gain","move_mm","distance_delta"]
    spec=["model","scale","aggregation","alpha"]
    rows,batches=[],[]
    for dim,s,x in strata(opts):
        for subset,q in [("all393",x),("search370",x[x.search_eligible]),("hold299",x[x.hold_common])]:
            for setting,g in q.groupby(spec):
                for fold,f in folds(g):
                    z=f[f.available]
                    use=[name+"_"+col for name in ("nominal","robust") for col in fields]
                    b=z.groupby("Batch_ID")[use].mean()
                    key=dict(dimension=dim,stratum=s,subset=subset,fold=fold,**dict(zip(spec,setting)))
                    rows.append(dict(**key,n=len(f),available=len(z),batches=len(b),
                        switched=int(z.switched.eq(True).sum()),nominal_negative_cost=int(z.nominal_cost_gain.lt(0).sum()),
                        robust_negative_cost=int(z.robust_cost_gain.lt(0).sum()),**b.mean().to_dict()))
                    if fold:
                        batches.append(b.reset_index().assign(**key))
    save("h4_optimization_by_fold",pd.DataFrame(rows))
    save("h4_optimization_by_batch",pd.concat(batches))


def main():
    sources=[(D12,"complete.json"),(D13,"complete.json"),(P3,"pretruth.json"),
             (P3,"evaluated.json"),(LOG,"complete.json")]
    for path,name in sources:
        d12.read_verified(path,name)
    OUT.mkdir(exist_ok=True)
    assert not any(OUT.iterdir()), "Use an empty output directory."
    c=labeled()
    e=predict(c)
    h3(c,e)
    h4_intervals(c)
    h4_choices(c)
    files=d12.files_under(OUT,OUT.glob("*.csv"))
    d12.r2.save_json(OUT/"complete.json",dict(files=files,
        scope="frozen same-source Test read-only; no re-fit, re-calibration or policy search",
        measured=393,search_eligible=370,hold_common=299,
        sources=d12.files_under(BASE,[p/n for p,n in sources]),script_sha256=d12.r2.digest(Path(__file__))))


if __name__=="__main__":
    main()
