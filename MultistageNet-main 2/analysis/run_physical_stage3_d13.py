"""Read-only use of D12/D13 inputs for Physical calibration and candidate diagnosis."""
import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

import run_stage23_d12 as d12

BASE = d12.ROOT / "save/analysis"
D13 = BASE / "stage12_physical_bridge_v1"
OUT = BASE / "physical_stage3_d13_v1"
PROXIES = ["physical_real","physical_bootstrap","rf","hgb","action_stage"]
MODELS = PROXIES[:2]
KEY = d12.KEY
SPEC = ["model","scale","aggregation","alpha"]


def save(name, table):
    table.to_csv(OUT/(name+".csv"),mode="x",index=False)


def read(name):
    return pd.read_csv(OUT/(name+".csv"))


def signed(paths):
    return d12.files_under(OUT, paths)


def paired_ci(values):
    x = np.asarray(values,dtype=float)
    x = x[np.isfinite(x)]
    if len(x)<2:
        return np.nan, np.nan
    rng=np.random.default_rng(1203)
    return tuple(np.quantile(x[rng.integers(len(x),size=(10000,len(x)))].mean(axis=1),[.025,.975]))


def pretruth():
    d12.read_verified(D13,"complete.json")
    d12.read_verified(D13/"full_replay","replayed.json")
    d12.read_verified(d12.DEFAULT,"complete.json")
    d12.inputs()
    OUT.mkdir(parents=True,exist_ok=False)
    src=D13/"full_replay/candidate_predictions_blind.csv"
    c=pd.read_csv(src)
    frozen=pd.read_csv(d12.DEFAULT/"candidates_blind.csv")
    pd.testing.assert_frame_equal(c[frozen.columns],frozen,rtol=1e-12,atol=1e-12)
    d12.r2.save_json(OUT/"protocol.json",{
        "centers":"D13 fixed704 three-seed means, independent Physical Real and Bootstrap",
        "geometry":"exact D12 candidates and precomputed Fit-only sigma_U1",
        "calibration":"each Physical, U0 / U1, sample-pooled / Batch-max, alpha .10 and .20",
        "interval":"exact rank ceil((n+1)*(1-alpha)); same sigma in score and half-width",
        "selection":"same eligible candidates, Penalized Nominal scores Q + .25M and robust scores Q + half-width + .25M",
        "audit":"high movement >.5mm is a diagnostic only, originally used in D13; no new filtering",
        "test":"read truth after calibrations, choices and cross scores signed",
        "provenance":{str(p):d12.r2.digest(p) for p in (src,D13/"complete.json",d12.DEFAULT/"complete.json",Path(__file__))}})
    cal=c.query("role=='calibration' and candidate_id==0").copy()
    scores, ts, bmax = [], [], []
    for fold,p in cal.groupby("fold"):
        truth=d12.get_labels(p,("calibration",))
        for model,scale in itertools.product(MODELS,("U0","U1")):
            sigma=np.ones(len(p)) if scale=="U0" else p.sigma_U1.to_numpy()
            error=abs(p[model+"_kp"].to_numpy()-truth)
            score=error/sigma
            d=p[KEY].assign(model=model,scale=scale,observed_kp=truth,abs_error_kp=error,sigma=sigma,score=score)
            scores.append(d)
            bmax.append(d.groupby(["fold","model","scale","Batch_ID"],as_index=False).score.max())
            for alpha,agg in itertools.product((.10,.20),("pooled","batch_max")):
                q,k,n,maxi,second=d12.r2.conformal(error,sigma,p.Batch_ID.to_numpy(),alpha,agg=="batch_max")
                assert n==(14 if agg=="batch_max" else len(p)) and np.isfinite(q)
                ts.append(dict(fold=fold,model=model,scale=scale,aggregation=agg,alpha=alpha,q=q,rank=k,n=n,
                               maximum=maxi,second=second))
    thresholds=pd.DataFrame(ts)
    save("calibration_scores",pd.concat(scores))
    save("calibration_batch_max",pd.concat(bmax))
    save("thresholds",thresholds)
    prior=pd.read_csv(D13/"selections_blind.csv")
    prior=prior.query("policy=='physical_bootstrap' and strategy=='Penalized Nominal'").set_index("tablet_label_id")
    assert len(prior)==393 and prior.available.sum()==370
    high=set(prior.index[prior.movement_mm.gt(.5)])
    assert len(high)==23
    hold=pd.read_csv(D13/"selections_blind.csv").query("policy=='physical_bootstrap' and strategy=='Hold'").set_index("tablet_label_id")
    assert hold.available.sum()==299
    test=c.query("role=='test'").copy()
    intervals, choices, cross = [], [], []
    for spec in thresholds.itertuples():
        p=test[test.fold.eq(spec.fold)].copy()
        sigma=1. if spec.scale=="U0" else p.sigma_U1
        p["prediction_kp"]=p[spec.model+"_kp"]
        p["half_width_kp"]=spec.q*sigma
        p["width_kp"]=2*p.half_width_kp
        p["lower_kp"]=p.prediction_kp-p.half_width_kp
        p["upper_kp"]=p.prediction_kp+p.half_width_kp
        settings={s:getattr(spec,s) for s in SPEC}
        p=p.assign(**settings)
        p["quality_kp"]=abs(p.prediction_kp-14.5)
        p["penalized_kp"]=p.quality_kp+.25*p.movement_scaled
        p["robust_kp"]=p.penalized_kp+p.half_width_kp
        intervals.append(p)
        for key, group in p.groupby(KEY,sort=False):
            obs=group.loc[group.candidate_id.eq(0)].iloc[0]
            pool=group[group.eligible]
            sid=obs.tablet_label_id
            base=dict(zip(KEY,key),**settings,available=not pool.empty,hold_available=bool(hold.loc[sid,"available"]),
                      hold_reason=hold.loc[sid,"reason"],d13_high_movement=sid in high,
                      candidate_span_mm=group.loc[group.candidate_id.ne(0),"action_mm"].max()-
                                        group.loc[group.candidate_id.ne(0),"action_mm"].min(),
                      a_obs_mm=obs.a_obs_mm,a_prev_mm=obs.a_prev_mm)
            if pool.empty:
                choices.append(dict(**base,reason="state_support" if obs.state_nn_distance>obs.state_cutoff else "empty_pool"))
                continue
            sort=["movement_mm","action_mm","candidate_id"]
            nominal=pool.sort_values(["penalized_kp",*sort]).iloc[0]
            robust=nominal if spec.scale=="U0" else pool.sort_values(["robust_kp",*sort]).iloc[0]
            assert robust.robust_kp<=nominal.robust_kp+1e-12
            row=dict(**base,switched=nominal.candidate_id!=robust.candidate_id)
            for policy, pick in [("nominal",nominal),("robust",robust)]:
                vals=[]
                for evaluator in PROXIES:
                    q_obs=abs(obs[evaluator+"_kp"]-14.5)
                    q_pick=abs(pick[evaluator+"_kp"]-14.5)
                    cost_obs=q_obs+.25*obs.movement_scaled
                    cost=q_pick+.25*pick.movement_scaled
                    vals.append(dict(**base,policy=policy,evaluator=evaluator,candidate_id=int(pick.candidate_id),
                                     q_gain=q_obs-q_pick,cost_gain=cost_obs-cost,cost=cost))
                cross.extend(vals)
                stats=dict(candidate_id=int(pick.candidate_id),action_mm=pick.action_mm,move_mm=pick.movement_mm,
                           joint_distance=pick.joint_distance,joint_tail=pick.joint_tail,
                           distance_delta=pick.joint_distance-obs.joint_distance,
                           nominal_gain=obs.quality_kp-pick.quality_kp,cost_gain=obs.penalized_kp-pick.penalized_kp,
                           robust_gain=obs.robust_kp-pick.robust_kp,half_width_kp=pick.half_width_kp,
                           mean_cross_cost=np.mean([v["cost"] for v in vals]),worst_cross_cost=max(v["cost"] for v in vals),
                           cross_q_recognition=np.mean([v["q_gain"]>0 for v in vals if v["evaluator"]!=spec.model]),
                           cross_cost_recognition=np.mean([v["cost_gain"]>0 for v in vals if v["evaluator"]!=spec.model]))
                row.update({policy+"_"+k:v for k,v in stats.items()})
            choices.append(row)
    opt=pd.DataFrame(choices)
    old=pd.read_csv(D13/"selections_blind.csv").query("strategy=='Penalized Nominal' and policy in @MODELS")
    check=opt.query("scale=='U0' and aggregation=='batch_max' and alpha==.1").merge(
        old.rename(columns={"policy":"model"}),on=KEY+["model"],suffixes=("","_old"),validate="one_to_one")
    assert len(check)==786 and np.allclose(check.nominal_candidate_id,check.candidate_id,equal_nan=True)
    save("choices_blind",opt)
    save("cross_scores_blind",pd.DataFrame(cross))
    save("candidate_intervals_blind",pd.concat(intervals,ignore_index=True))
    paths=[OUT/(n+".csv") for n in ("calibration_scores","calibration_batch_max","thresholds","choices_blind",
                                    "cross_scores_blind","candidate_intervals_blind")]
    d12.r2.save_json(OUT/"pretruth.json",dict(files=signed(paths+[OUT/"protocol.json"]),
                                            test_truth_rows=0,calibration_identity_rows=len(cal),nominal_matches_d13=len(check)))


def coverage_summary(intervals):
    fold_rows,batch_rows=[],[]
    for layer,source in [("all",intervals),("core",intervals[~intervals.joint_tail]),("tail",intervals[intervals.joint_tail])]:
        for setting,p in source.groupby(SPEC):
            s=dict(zip(SPEC,setting),support=layer)
            for fold,q in list(p.groupby("fold"))+[(0,p)]:
                g=q.groupby(["fold","Batch_ID"]).agg(n=("covered","size"),coverage=("covered","mean"),
                    whole=("covered","all"),width=("width_kp","mean"),max_width=("width_kp","max")).reset_index()
                worst=g.loc[g.coverage.idxmin()]
                if fold:
                    batch_rows.append(g.assign(**s))
                fold_rows.append(dict(**s,fold=fold,n=len(q),batches=len(g),sample_coverage=q.covered.mean(),
                    batch_equal_coverage=g.coverage.mean(),whole_batches=int(g.whole.sum()),whole_batch_coverage=g.whole.mean(),
                    worst_batch=int(worst.Batch_ID),worst_batch_n=int(worst.n),worst_coverage=worst.coverage,
                    mean_half_width=q.half_width_kp.mean(),mean_width=q.width_kp.mean(),batch_equal_width=g.width.mean(),
                    q10_width=q.width_kp.quantile(.1),median_width=q.width_kp.median(),q90_width=q.width_kp.quantile(.9),
                    q95_width=q.width_kp.quantile(.95),max_width=q.width_kp.max()))
    save("coverage_by_fold",pd.DataFrame(fold_rows))
    save("coverage_by_batch",pd.concat(batch_rows))


def compare_pairs(p):
    rows=[]
    for key,q in p.groupby(["scale","aggregation","alpha"]):
        fixed=dict(zip(SPEC[1:],key))
        vals=q.pivot(index=KEY,columns="model",values=["width_kp","covered"]).astype(float)
        for item in ("width_kp","covered"):
            d=vals[item][MODELS[1]]-vals[item][MODELS[0]]
            per=d.groupby(level="Batch_ID").mean()
            lo,hi=paired_ci(per)
            rows.append(dict(**fixed,metric=item,bootstrap_minus_real=per.mean(),low=lo,high=hi,
                             improved_batches=int((per<0 if item=="width_kp" else per>0).sum()),batches=len(per)))
    save("bootstrap_interval_pairing",pd.DataFrame(rows))


def optimization_summary(opt):
    infos=[]
    batches=[]
    for subset,source in [
        ("all_states",opt),("common_hold",opt[opt.hold_available]),("hold_unavailable",opt[~opt.hold_available]),
        ("hold_outside_band",opt[opt.hold_reason.eq("hold_outside_band")]),
        ("D13_high_move",opt[opt.d13_high_movement]),("D13_other",opt[~opt.d13_high_movement])]:
        for s,x in source.groupby(SPEC):
            for fold,g in list(x.groupby("fold"))+[(0,x)]:
                avail=g[g.available].copy()
                base=dict(zip(SPEC,s),subset=subset,fold=fold,n=len(g),available=len(avail),
                          switched=int(avail.switched.eq(True).sum()))
                if avail.empty:
                    infos.append(base)
                    continue
                metrics=["move_mm","distance_delta","nominal_gain","cost_gain","robust_gain","half_width_kp",
                         "mean_cross_cost","worst_cross_cost","cross_q_recognition","cross_cost_recognition"]
                means=avail.groupby("Batch_ID")[[p+"_"+m for p in ("nominal","robust") for m in metrics]].mean()
                if fold:
                    batches.append(means.reset_index().assign(**{k:v for k,v in base.items() if k not in ["n","available","switched"]}))
                for policy in ("nominal","robust"):
                    base[policy+"_negative_cost"]=int(avail[policy+"_cost_gain"].lt(0).sum())
                    base[policy+"_negative_quality"]=int(avail[policy+"_nominal_gain"].lt(0).sum())
                    base[policy+"_large_move"]=int(avail[policy+"_move_mm"].gt(.5).sum())
                base["both_negative_cost"]=int((avail.nominal_cost_gain.lt(0)&avail.robust_cost_gain.lt(0)).sum())
                infos.append(dict(**base,**means.mean().to_dict()))
    save("optimization_by_fold",pd.DataFrame(infos))
    save("optimization_by_batch",pd.concat(batches))


def evaluate():
    d12.read_verified(OUT,"pretruth.json")
    p=read("candidate_intervals_blind").query("candidate_id==0").copy()
    targets=p[KEY].drop_duplicates()
    assert len(targets)==393 and targets.tablet_label_id.is_unique
    targets=targets.assign(observed_kp=d12.get_labels(targets,("test",)))
    p=p.merge(targets,on=KEY,validate="many_to_one")
    p["abs_error_kp"]=abs(p.observed_kp-p.prediction_kp)
    p["covered"]=p.abs_error_kp<=p.half_width_kp
    assert len(p)==393*16 and np.allclose(p.upper_kp-p.lower_kp,p.width_kp)
    save("observation_intervals",p)
    coverage_summary(p)
    compare_pairs(p)
    optimization_summary(read("choices_blind"))
    old=pd.read_csv(d12.DEFAULT/"h4_coverage_by_fold.csv")
    old.query("fold==0 and support=='all'").to_csv(OUT/"D12_tree_reference.csv",mode="x",index=False)
    d12.r2.save_json(OUT/"evaluated.json",dict(test_label_rows=len(targets),files=signed(
        [OUT/(n+".csv") for n in ("observation_intervals","coverage_by_fold","coverage_by_batch",
                                 "bootstrap_interval_pairing","optimization_by_fold","optimization_by_batch","D12_tree_reference")])))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["pretruth","evaluate"])
    args=parser.parse_args()
    {"pretruth":pretruth,"evaluate":evaluate}[args.phase]()
