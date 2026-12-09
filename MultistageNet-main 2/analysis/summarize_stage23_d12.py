"""Produce descriptive D12 tables and figures from frozen predictions and Test results."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import r2_score

import run_stage23_d12 as run

METRICS = ["quality_improvement_kp", "delta_joint_distance", "movement_mm",
           "movement_observed_mm", "objective_improvement_kp"]
SPEC = ["scale", "aggregation", "alpha"]


def save(out, name, tab):
    tab.to_csv(out / (name+".csv"), index=False)


def interval(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return np.nan, np.nan
    indices = np.random.default_rng(1203).integers(len(values), size=(10000, len(values)))
    return tuple(np.quantile(values[indices].mean(axis=1), [.025,.975]))


def weighted_rank_association(part, predictor):
    if len(part) < 2:
        return np.nan, np.nan, np.nan
    x = rankdata(part[predictor])
    y = rankdata(part.abs_error_kp)
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan, np.nan, np.nan
    vals = pd.DataFrame({"Batch_ID":part.Batch_ID.to_numpy(),"x":x,"y":y,
                         "xx":x*x,"yy":y*y,"xy":x*y}).groupby("Batch_ID").mean().to_numpy()
    draws = np.random.default_rng(1203).integers(len(vals), size=(10000,len(vals)))

    def corr(moment):
        a,b,c,d,e = moment.T
        denom = np.sqrt(np.maximum(c-a*a,0)*np.maximum(d-b*b,0))
        return np.divide(e-a*b, denom, out=np.full_like(denom, np.nan), where=denom>0)

    point = float(corr(vals.mean(axis=0)))
    low, high = np.nanquantile(corr(vals[draws].mean(axis=1)), [.025,.975])
    return point, low, high


def model_tables(out, obs):
    blind = pd.read_csv(out/"predictions_blind.csv")
    validation = pd.concat([pd.read_csv(out/f"fold_{i}/fit_validation_targets.csv").query("role=='validation'")
                            for i in range(1,6)])
    test = blind.query("role=='test'").merge(obs[run.KEY+["observed_kp"]],on=run.KEY,validate="one_to_one")
    val = blind.merge(validation,on=run.KEY,validate="one_to_one")
    metrics, delta, delta_fold = [], [], []
    for role, source in [("validation",val),("test",test)]:
        for fold, part in list(source.groupby("fold"))+[(0,source)]:
            for arm in run.ARMS+["prediction_kp"]:
                err = abs(part[arm]-part.observed_kp)
                metrics.append({"fold":fold,"role":role,"arm":arm,"samples":len(part),"batches":part.Batch_ID.nunique(),
                                "sample_mae_kp":err.mean(),"batch_mae_kp":err.groupby(part.Batch_ID).mean().mean(),
                                "r2":r2_score(part.observed_kp,part[arm])})
        for arm in ("rf","hgb"):
            d = abs(source[arm]-source.observed_kp) - abs(source[arm+"_state_only"]-source.observed_kp)
            grouped = source.assign(delta_kp=d).groupby(["fold","Batch_ID"]).delta_kp.agg(["mean","size"]).reset_index()
            delta.append(grouped.assign(role=role,family=arm))
            for fold, part in list(grouped.groupby("fold"))+[(0,grouped)]:
                # Validation groups can recur across folds. Summarize within physical batch before resampling.
                paired = part.groupby("Batch_ID")["mean"].mean()
                lo, hi = interval(paired)
                delta_fold.append({"role":role,"family":arm,"fold":fold,"delta_kp":paired.mean(),
                                   "ci_low":lo,"ci_high":hi,"batch_fold_rows":len(part),
                                   "unique_batches":len(paired),"improved_batches":int((paired<0).sum())})
    save(out,"model_metrics",pd.DataFrame(metrics))
    save(out,"action_increment_by_batch",pd.concat(delta))
    save(out,"action_increment_by_fold",pd.DataFrame(delta_fold))
    diagnostics = pd.read_csv(out/"candidate_diagnostics.csv")
    rows = []
    for role in ("validation","test"):
        subset = diagnostics[diagnostics.role.eq(role)]
        for fold, p in list(subset.groupby("fold"))+[(0,subset)]:
            for field in [c for c in p.columns if c.endswith(("range_kp","constant","span_mm","iqr_mm"))
                          or c.startswith("spearman") or c in ("n_candidates","n_eligible")]:
                s = p[field].dropna().astype(float)
                rows.append(dict(role=role,fold=fold,metric=field,n=len(s),denominator=len(p),mean=s.mean(),
                                 q05=s.quantile(.05),median=s.median(),q95=s.quantile(.95),maximum=s.max()))
    save(out,"action_response_summary",pd.DataFrame(rows))
    return diagnostics


def h3_tables(out, obs):
    strategies = pd.read_csv(out/"h3_strategies.csv")
    int_rows, batch_rows = [], []
    for subset, data in [("all",strategies),("all_five_common",strategies[strategies.all_five_common]),
                         ("search_common",strategies[strategies.search_common])]:
        grouped = data.groupby(["fold","Batch_ID","strategy"])
        intervals = grouped[METRICS].mean().join(grouped.available.agg(["sum","size"])).reset_index()
        batch_rows.append(intervals.assign(subset=subset))
        for fold, part in list(intervals.groupby("fold"))+[(0,intervals)]:
            for name, arm in part.groupby("strategy"):
                for metric in METRICS:
                    lo,hi = interval(arm[metric])
                    worst = arm.loc[arm[metric].idxmin()] if arm[metric].notna().any() else None
                    int_rows.append(dict(subset=subset,fold=fold,strategy=name,metric=metric,
                                         average=arm[metric].mean(),ci_low=lo,ci_high=hi,
                                         denominator_states=arm["size"].sum(),available_states=arm["sum"].sum(),
                                         available_batches=arm[metric].count(),denominator_batches=len(arm),
                                         worst_batch=int(worst.Batch_ID) if worst is not None else None,
                                         worst_batch_value=worst[metric] if worst is not None else None))
    save(out,"h3_strategy_by_batch",pd.concat(batch_rows))
    save(out,"h3_strategy_by_fold",pd.DataFrame(int_rows))
    save(out,"h3_rejections",strategies.groupby(["fold","strategy","available","reason"],dropna=False).size().reset_index(name="states"))
    associations = []
    batch = obs.groupby(["fold","Batch_ID"]).agg(samples=("abs_error_kp","size"),mae_kp=("abs_error_kp","mean"),
                                                mean_distance=("joint_distance","mean"),tail_n=("joint_tail","sum")).reset_index()
    layer = obs.groupby(["fold","Batch_ID","joint_tail"]).abs_error_kp.agg(["mean","size"]).reset_index()
    save(out,"h3_observed_by_batch",batch.merge(layer.groupby(["fold","Batch_ID"]).size().rename("layers").reset_index(),on=["fold","Batch_ID"]))
    save(out,"h3_observed_support_by_batch",layer)
    for fold, part in list(obs.groupby("fold"))+[(0,obs)]:
        high = part[part.joint_tail]
        low = part[~part.joint_tail]
        means = part.groupby(["Batch_ID","joint_tail"]).abs_error_kp.mean().unstack()
        paired = (means[True]-means[False]).dropna() if {True,False}.issubset(means) else pd.Series(dtype=float)
        lo, hi = interval(paired)
        rho, rho_lo, rho_hi = weighted_rank_association(part,"joint_distance")
        associations.append(dict(fold=fold,n=len(part),batches=part.Batch_ID.nunique(),
                                 rho_sample=part.joint_distance.corr(part.abs_error_kp,method="spearman"),
                                 rho_equal_batch=rho,rho_ci_low=rho_lo,rho_ci_high=rho_hi,
                                 high_n=len(high),low_n=len(low),high_batches=high.Batch_ID.nunique(),low_batches=low.Batch_ID.nunique(),
                                 high_batch_mae=high.groupby("Batch_ID").abs_error_kp.mean().mean(),
                                 low_batch_mae=low.groupby("Batch_ID").abs_error_kp.mean().mean(),
                                 paired_batches=len(paired),paired_high_minus_low_kp=paired.mean(),
                                 paired_ci_low=lo,paired_ci_high=hi))
    save(out,"h3_association_by_fold",pd.DataFrame(associations))
    return strategies


def h4_tables(out, actual):
    batch = actual.groupby(SPEC+["fold","Batch_ID","joint_tail"]).agg(
        n=("covered","size"), covered=("covered","sum"), half_width_kp=("half_width_kp","mean"),
        mean_total_width_kp=("width_kp","mean")).reset_index()
    save(out,"h4_support_by_batch",batch)
    rows, full_batch = [], []
    for tail, dataset in [("all",actual),("core",actual[~actual.joint_tail]),("tail",actual[actual.joint_tail])]:
        for (scale,agg,alpha), part in dataset.groupby(SPEC):
            for fold,p in list(part.groupby("fold"))+[(0,part)]:
                g = p.groupby(["fold","Batch_ID"])
                tab = g.agg(n=("covered","size"),covered=("covered","sum"),coverage=("covered","mean"),
                            all_covered=("covered","all"),half_width_kp=("half_width_kp","mean"),
                            width_kp=("width_kp","mean")).reset_index()
                if fold:
                    full_batch.append(tab.assign(scale=scale,aggregation=agg,alpha=alpha,support=tail))
                worst = tab.loc[tab.coverage.idxmin()]
                rows.append(dict(scale=scale,aggregation=agg,alpha=alpha,fold=fold,support=tail,n=len(p),batches=len(tab),
                                 sample_coverage=p.covered.mean(),batch_equal_coverage=tab.coverage.mean(),
                                 whole_batch_coverage=tab.all_covered.mean(),whole_batches=int(tab.all_covered.sum()),
                                 worst_batch_coverage=worst.coverage,worst_batch_ID=int(worst.Batch_ID),
                                 worst_batch_n=int(worst.n),zero_coverage_batches=int(tab.coverage.eq(0).sum()),
                                 mean_half_width_kp=p.half_width_kp.mean(),mean_width_kp=p.width_kp.mean(),
                                 batch_equal_width_kp=tab.width_kp.mean()))
    summary=pd.DataFrame(rows)
    save(out,"h4_coverage_by_fold",summary)
    save(out,"h4_coverage_by_batch",pd.concat(full_batch))
    deltas=[]
    for (agg,alpha),part in actual.groupby(["aggregation","alpha"]):
        b=part.pivot(index=run.KEY,columns="scale",values=["covered","width_kp"]).astype(float)
        paired = pd.DataFrame({"coverage":b["covered"]["U1"]-b["covered"]["U0"],
                               "width_kp":b["width_kp"]["U1"]-b["width_kp"]["U0"]}).groupby(level="Batch_ID").mean()
        for metric in paired:
            lo,hi=interval(paired[metric])
            deltas.append(dict(aggregation=agg,alpha=alpha,metric=metric,delta=paired[metric].mean(),ci_low=lo,ci_high=hi))
    save(out,"h4_u1_minus_u0_paired",pd.DataFrame(deltas))
    robust = pd.read_csv(out/"robust_comparison.csv")
    metrics=[x for x in robust if x.endswith("_delta")]
    grouped=robust.groupby(SPEC+["fold","Batch_ID"])
    rb=grouped[metrics].mean().join(grouped.available.agg(["sum","size"])).join(grouped.changed.agg(
        lambda x: x.eq(True).sum()).rename("changed")).reset_index()
    save(out,"robust_by_batch",rb)
    robust_rows=[]
    for key, part in rb.groupby(SPEC):
        for fold,p in list(part.groupby("fold"))+[(0,part)]:
            robust_rows.append(dict(zip(SPEC,key),fold=fold,available=p["sum"].sum(),states=p["size"].sum(),
                                    changed=p.changed.sum(),**p[metrics].mean().to_dict()))
    save(out,"robust_by_fold",pd.DataFrame(robust_rows))
    return summary


def plots(out, obs, diagnostics, strategies, coverage):
    plt.rcParams.update({"figure.dpi":140,"savefig.dpi":200,"axes.spines.top":False,"axes.spines.right":False})
    path = out/"figures"
    path.mkdir(exist_ok=False)
    fig, ax = plt.subplots(figsize=(6.6,4))
    data = diagnostics.query("role=='test'")
    ax.boxplot([data[name+"_range_kp"] for name in run.FAMILIES],tick_labels=["RF","HGB","Action Stage"],
               showfliers=True)
    ax.set_yscale("symlog",linthresh=.001)
    ax.axhline(.01,color="#ab4a2c",linestyle="--",label="Near-constant threshold")
    ax.set(ylabel="Candidate prediction range (kp)",title="Five-fold action response")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path/"action_response.png")
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(10,4.1))
    for method,color in [("Pure Nominal","#2b6ba1"),("Penalized Nominal","#a65b32")]:
        p=strategies[(strategies.strategy==method)&strategies.available]
        axes[0].scatter(p.delta_joint_distance,p.quality_improvement_kp,s=12,alpha=.42,label=method,c=color)
    axes[0].axvline(0,c="#555555",lw=.8)
    axes[0].axhline(0,c="#555555",lw=.8)
    axes[0].set(xlabel="Joint distance change vs. observed action",ylabel="Nominal quality improvement (kp)")
    axes[0].legend(frameon=False)
    axes[1].scatter(obs.joint_distance,obs.abs_error_kp,s=11,alpha=.48,c="#365c6b")
    axes[1].set(xlabel="Observed-action joint distance",ylabel="Observed absolute error (kp)")
    fig.tight_layout()
    fig.savefig(path/"h3_two_evidence_paths.png")
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(6.8,4.3))
    p=coverage.query("fold==0 and support=='all' and alpha==0.1")
    for row in p.itertuples():
        ax.scatter(row.mean_width_kp,row.batch_equal_coverage,s=52)
        ax.annotate(f"{row.scale} {row.aggregation}",(row.mean_width_kp,row.batch_equal_coverage),
                    xytext=(6,6),textcoords="offset points",fontsize=9)
    ax.axhline(.9,c="#555555",lw=.8,ls="--")
    ax.margins(x=.25,y=.24)
    ax.set(xlabel="Mean total width (kp)",ylabel="Equal-batch coverage",title="Observed-action calibration at 90%")
    fig.tight_layout()
    fig.savefig(path/"h4_coverage_width.png")
    plt.close(fig)


def summarize(out):
    run.read_verified(out,"trained.json")
    run.read_verified(out,"calibrated.json")
    run.read_verified(out,"test_pretruth.json")
    run.read_verified(out,"tested.json")
    obs=pd.read_csv(out/"test_observed.csv")
    actual=pd.read_csv(out/"test_observed_intervals.csv")
    assert len(actual)==393*8
    assert np.allclose(actual.upper_kp-actual.lower_kp,actual.width_kp)
    diagnostics=model_tables(out,obs)
    strategies=h3_tables(out,obs)
    coverage=h4_tables(out,actual)
    plots(out,obs,diagnostics,strategies,coverage)
    r2h = run.r2.digest(out/"tested.json")
    run.r2.save_json(out/"complete.json",{"tested_hash":r2h,
        "files":run.files_under(out,(p for p in out.rglob("*") if p.is_file()))})


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=run.DEFAULT)
    summarize(parser.parse_args().out)
