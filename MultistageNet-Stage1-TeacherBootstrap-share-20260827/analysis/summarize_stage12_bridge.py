"""Seal model-conditional optimization, then evaluate against observation truth once."""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import r2_score

import run_stage12_bridge as b


def save(name, data):
    data.to_csv(b.OUT/(name+".csv"),index=False,mode="x")


def interval(values):
    v=np.asarray(values,dtype=float)
    if len(v)<2:
        return np.nan,np.nan
    picks=np.random.default_rng(1203).integers(len(v),size=(10000,len(v)))
    return tuple(np.quantile(v[picks].mean(axis=1),[.025,.975]))


def diagnostics(c):
    rows=[]
    for key,p in c[c.candidate_id.ne(0)].groupby(b.KEY,sort=False):
        rec=dict(zip(b.KEY,key),candidates=len(p),eligible_count=int(p.eligible.sum()),
                 candidate_span_mm=p.action_mm.max()-p.action_mm.min(),local_iqr_mm=p.local_iqr.iloc[0])
        ranks={}
        for name in b.FAMILIES:
            y=p[name+"_kp"].to_numpy()
            span=np.ptp(y)
            rec.update({name+"_span_kp":span,name+"_constant":span<=1e-6,name+"_near_constant":span<=.01})
            ranks[name]=rankdata(abs(y-14.5))
        for lhs,rhs in itertools.combinations(b.FAMILIES,2):
            u,v=ranks[lhs],ranks[rhs]
            rec[f"spearman_{lhs}_{rhs}"]=np.corrcoef(u,v)[0,1] if np.ptp(u) and np.ptp(v) else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def choose(c):
    selection,cross,agreement=[],[],[]
    for key,p in c.groupby(b.KEY,sort=False):
        meta=dict(zip(b.KEY,key))
        p=p.sort_values("candidate_id")
        hist=p.iloc[0]
        options=p[p.eligible]
        assert hist.candidate_id==0 and not hist.eligible
        grid=p[p.candidate_id.ne(0)]
        span=grid.action_mm.max()-grid.action_mm.min()
        chosen={}
        for name in b.FAMILIES:
            historical_cost=abs(hist[name+"_kp"]-14.5)+.25*hist.movement_scaled
            rows=[]
            for rec in p.to_dict("records"):
                q=abs(rec[name+"_kp"]-14.5)
                rows.append({**rec,"Q":q,"score":q+.25*rec["movement_scaled"],
                             "robust_smoke_score":q+.25*rec["movement_scaled"]})
            strategy=b.d12.r2.selections(rows,int(meta["fold"]),int(meta["tablet_label_id"]))
            chosen[name]=strategy["Penalized Nominal"]
            for kind in b.d12.STRATEGIES:
                row=strategy[kind]
                result=dict(**meta,policy=name,strategy=kind,available=row is not None,grid_span_mm=span,
                            local_iqr_mm=hist.local_iqr,historical_tail=hist.joint_tail)
                if row is None:
                    result["reason"]="state_support" if hist.state_nn_distance>hist.state_cutoff else (
                        "hold_outside_band" if kind=="Hold" else "empty_supported_pool")
                else:
                    result.update(candidate_id=row["candidate_id"],action_mm=row["action_mm"],
                                  movement_mm=row["movement_mm"],movement_observed_mm=row["movement_observed_mm"],
                                  candidate_tail=row["joint_tail"],joint_distance=row["joint_distance"],
                                  distance_delta=row["joint_distance"]-hist.joint_distance,
                                  own_q_improvement=abs(hist[name+"_kp"]-14.5)-row["Q"],
                                  own_cost_improvement=historical_cost-row["score"])
                    if kind in ("Pure Nominal","Penalized Nominal"):
                        evals=[]
                        for evaluator in b.FAMILIES:
                            q=abs(row[evaluator+"_kp"]-14.5)
                            hq=abs(hist[evaluator+"_kp"]-14.5)
                            cost=q+.25*row["movement_scaled"]
                            cost_gain=hq+.25*hist.movement_scaled-cost
                            evals.append(dict(**meta,policy=name,strategy=kind,candidate_id=row["candidate_id"],
                                              evaluator=evaluator,q_kp=q,cost_kp=cost,q_improvement=hq-q,
                                              cost_improvement=cost_gain,recognizes_q_gain=hq-q>0,
                                              recognizes_cost_gain=cost_gain>0))
                        cross.extend(evals)
                        for label,values in [("all",evals),("other",[e for e in evals if e["evaluator"]!=name])]:
                            for col in ("q_kp","cost_kp","q_improvement","cost_improvement"):
                                s=[e[col] for e in values]
                                result[f"{label}_mean_{col}"]=np.mean(s)
                                result[f"{label}_worst_{col}"]=(min(s) if "improvement" in col else max(s))
                            for col in ("recognizes_q_gain","recognizes_cost_gain"):
                                result[f"{label}_{col}_share"]=np.mean([e[col] for e in values])
                selection.append(result)
        ids={n:(r["candidate_id"] if r else np.nan) for n,r in chosen.items()}
        a=dict(**meta,**ids,available=all(pd.notna(v) for v in ids.values()))
        if a["available"]:
            a["n_distinct"]=len(set(ids.values()))
            a["all_agree"]=a["n_distinct"]==1
            a["physical_switched"]=ids[b.ARMS[0]]!=ids[b.ARMS[1]]
            a["physical_action_delta_mm"]=abs(chosen[b.ARMS[0]]["action_mm"]-chosen[b.ARMS[1]]["action_mm"])
            for lhs,rhs in itertools.combinations(b.FAMILIES,2):
                a[f"same_{lhs}_{rhs}"]=ids[lhs]==ids[rhs]
        agreement.append(a)
        assert all((r is not None)==(not options.empty) for r in chosen.values())
    return pd.DataFrame(selection),pd.DataFrame(cross),pd.DataFrame(agreement)


def pretruth():
    b.frozen()
    src=b.OUT/"full_replay"
    man=b.d12.read_verified(src,"replayed.json")
    assert man["folds"]==list(range(1,6)) and man["seeds"]==list(b.SEEDS)
    c=pd.read_csv(src/"candidate_predictions_blind.csv")
    d=pd.read_csv(b.d12.DEFAULT/"candidates_blind.csv")
    pd.testing.assert_frame_equal(c[d.columns].reset_index(drop=True),d.reset_index(drop=True),
                                  rtol=1e-12,atol=1e-12)
    assert len(c.query("role=='test'"))==2669
    observed=c[c.candidate_id.eq(0)].copy()
    for f in range(1,6):
        sd=b.OUT/f"fold_{f}"
        t=pd.read_csv(sd/"teacher/teacher_deployment_blind.csv")
        x=pd.concat([pd.read_csv(sd/f"seed_{seed}"/"blind_predictions.csv") for seed in b.SEEDS])
        avg=x.groupby(b.KEY+["arm","snapshot"],sort=False).prediction_kp.mean().unstack(["arm","snapshot"])
        avg.columns=["__".join(column) for column in avg.columns]
        avg=avg.reset_index().merge(t,on=b.KEY,validate="one_to_one")
        m=observed.fold.eq(f)
        check=observed[m].merge(avg,on=b.KEY,validate="one_to_one")
        for arm in b.ARMS:
            assert np.allclose(check[arm+"_kp"],check[arm+"__fixed704"],atol=1e-5,rtol=0)
        if f==1:
            prediction=avg
        else:
            prediction=pd.concat((prediction,avg),ignore_index=True)
    diag=diagnostics(c)
    select,cross,agree=choose(c.query("role=='test'"))
    orig=pd.read_csv(b.d12.DEFAULT/"h3_strategies.csv")
    # Rebuild D12's selected model strategy from each of the already-frozen reference scores.
    policy=select.merge(c[c.candidate_id.eq(0)][b.KEY+["family"]],on=b.KEY,validate="many_to_one")
    policy=policy.loc[policy.family.eq(policy.policy)]
    check=orig.merge(policy,on=b.KEY+["strategy"],suffixes=("_d12","_bridge"),validate="one_to_one")
    assert len(check)==len(orig)==393*5
    assert np.array_equal(check.available_d12,check.available_bridge)
    assert np.allclose(check.candidate_id_d12,check.candidate_id_bridge,equal_nan=True)
    outputs={"observation_predictions_blind":prediction,"candidate_diagnostics":diag,
             "selections_blind":select,"cross_scores_blind":cross,"agreement_blind":agree}
    for name,t in outputs.items():
        save(name,t)
    b.d12.r2.save_json(b.OUT/"pretruth.json",dict(
        truth_access={"calibration":0,"test":0},d12_replayed_choices=len(check),
        replayed_hash=b.d12.r2.digest(src/"replayed.json"),
        files=b.d12.files_under(b.OUT,[b.OUT/(n+".csv") for n in outputs])))


def evaluate():
    b.frozen()
    pre=b.d12.read_verified(b.OUT,"pretruth.json")
    assert pre["replayed_hash"]==b.d12.r2.digest(b.OUT/"full_replay/replayed.json")
    p=pd.read_csv(b.OUT/"observation_predictions_blind.csv")
    ref=pd.read_csv(b.d12.DEFAULT/"predictions_blind.csv")
    p=p.merge(ref[b.KEY+list(b.REFS)+["prediction_kp"]],on=b.KEY,validate="one_to_one")
    truth=[]
    for fold in range(1,6):
        q=p.query("fold==@fold and role=='validation'")[b.KEY].copy()
        q["observed_kp"]=b.d12.get_labels(q,("validation",))
        truth.append(q)
    t=p.query("role=='test'")[b.KEY].copy()
    assert len(t)==393 and t.tablet_label_id.is_unique and t.Batch_ID.nunique()==67
    t["observed_kp"]=b.d12.get_labels(t,("test",))
    truth.append(t)
    p=p.merge(pd.concat(truth),on=b.KEY,validate="one_to_one")
    model_cols=[arm+"__"+snap for arm,snap in itertools.product(b.ARMS,("fixed704","validation_best"))]
    model_cols+=list(b.REFS)+["teacher_kp","prediction_kp"]
    metrics,delta,per_batch=[],[],[]
    for role,part in p.groupby("role"):
        for model in model_cols:
            part=part.assign(err=abs(part[model]-part.observed_kp))
            per_batch.append(part.groupby(["fold","Batch_ID"]).err.agg(n="size",mae_kp="mean").reset_index()
                             .assign(role=role,model=model))
            for fold,q in list(part.groupby("fold"))+[(0,part)]:
                bts=q.groupby("Batch_ID").err.mean()
                metrics.append(dict(role=role,fold=fold,model=model,n=len(q),batches=len(bts),
                                    sample_mae_kp=q.err.mean(),batch_mae_kp=bts.mean(),
                                    r2=r2_score(q.observed_kp,q[model]),worst_batch=int(bts.idxmax()),
                                    worst_batch_mae_kp=bts.max()))
        for snap in ("fixed704","validation_best"):
            real,pseudo=[an+"__"+snap for an in b.ARMS]
            dif=abs(part[pseudo]-part.observed_kp)-abs(part[real]-part.observed_kp)
            for fold,q in list(part.assign(delta=dif).groupby("fold"))+[(0,part.assign(delta=dif))]:
                batches=q.groupby("Batch_ID").delta.mean()
                lo,hi=interval(batches)
                delta.append(dict(role=role,fold=fold,snapshot=snap,n=len(q),batches=len(batches),
                                  delta_kp=batches.mean(),low=lo,high=hi,improved=int((batches<0).sum()),
                                  worst_batch=int(batches.idxmax()),worst_delta_kp=batches.max()))
    save("observation_predictions",p)
    save("performance_by_batch",pd.concat(per_batch))
    save("performance_by_fold",pd.DataFrame(metrics))
    save("bootstrap_paired_effect",pd.DataFrame(delta))
    selections=pd.read_csv(b.OUT/"selections_blind.csv")
    available=selections[selections.available].copy()
    available["span_stratum"]=pd.cut(available.grid_span_mm,[-np.inf,.25,1,np.inf],labels=["low","middle","high"])
    available["move_stratum"]=pd.cut(available.movement_mm,[-np.inf,.05,.5,np.inf],labels=["low","middle","high"])
    metrics_to_aggregate=["own_q_improvement","own_cost_improvement","distance_delta","movement_mm","movement_observed_mm",
                          "all_mean_cost_kp","all_worst_cost_kp","other_mean_cost_improvement",
                          "other_worst_cost_improvement","all_recognizes_q_gain_share","other_recognizes_q_gain_share",
                          "all_recognizes_cost_gain_share","other_recognizes_cost_gain_share"]
    overview=[]
    for subset,x in [("all",selections),("all_five_strategies_common",selections[selections.tablet_label_id.isin(
            selections.groupby("tablet_label_id").available.all().loc[lambda q:q].index)])]:
        for fold,part in list(x.groupby("fold"))+[(0,x)]:
            for (policy,kind),g in part.groupby(["policy","strategy"]):
                d=g.groupby("Batch_ID")[metrics_to_aggregate].mean()
                vals=d.mean().to_dict()
                for measure in ("own_q_improvement","distance_delta"):
                    lo,hi=interval(d[measure].dropna())
                    vals[measure+"_low"]=lo
                    vals[measure+"_high"]=hi
                overview.append(dict(subset=subset,fold=fold,policy=policy,strategy=kind,n=len(g),
                                     available=int(g.available.sum()),batches=g.Batch_ID.nunique(),**vals))
    save("optimization_by_fold",pd.DataFrame(overview))
    bybatch=selections.groupby(["fold","Batch_ID","policy","strategy"]).agg(
        n=("available","size"),available=("available","sum"),**{c:(c,"mean") for c in metrics_to_aggregate}).reset_index()
    save("optimization_by_batch",bybatch)
    save("rejections",selections.groupby(["fold","policy","strategy","reason"],dropna=False).size().reset_index(name="states"))
    strata=[]
    for col in ("span_stratum","move_stratum","historical_tail","candidate_tail"):
        for (policy,kind,level),g in available.groupby(["policy","strategy",col],observed=True):
            means=g.groupby("Batch_ID")[metrics_to_aggregate].mean().mean()
            strata.append(dict(stratum=col,level=level,policy=policy,strategy=kind,n=len(g),
                               batches=g.Batch_ID.nunique(),**means.to_dict()))
    save("optimization_strata",pd.DataFrame(strata))
    primary=available.query("strategy=='Penalized Nominal'")
    extremes=[]
    for policy,q in primary.groupby("policy"):
        for metric,ascending in [("movement_mm",False),("grid_span_mm",False),("distance_delta",False),
                                 ("other_worst_cost_improvement",True),("own_q_improvement",True)]:
            extremes.append(q.sort_values([metric,"tablet_label_id"],ascending=[ascending,True]).head(10).assign(case=metric))
    save("extreme_candidate_cases",pd.concat(extremes))
    phys=bybatch.query("strategy=='Penalized Nominal' and policy in @b.ARMS").pivot(
        index=["fold","Batch_ID"],columns="policy",values=["own_q_improvement","distance_delta"])
    save("physical_policy_batch_differences",pd.DataFrame(
        {metric:phys[metric][b.ARMS[1]]-phys[metric][b.ARMS[0]] for metric in ["own_q_improvement","distance_delta"]}).reset_index())
    b.seal(b.OUT,"complete.json",test_label_rows=len(t),calibration_truth_rows=0)


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("phase",choices=["pretruth","evaluate"])
    args=parser.parse_args()
    {"pretruth":pretruth,"evaluate":evaluate}[args.phase]()
