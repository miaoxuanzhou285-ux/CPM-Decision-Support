"""Test evaluation for the sealed D15 Stage III predictions and choices."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import rankdata

import run_stage3_u23 as stage
from run_stage3_u23 import KEY, MODELS, SCALES, SPEC, read, write
from summarize_stage23_d12 import interval

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def strata(frame):
    return {
        "all":frame, "high":frame[frame.regime_anchor.eq("high")], "low":frame[frame.regime_anchor.eq("low")],
        "active_last":frame[frame.last_active], "inactive_last":frame[~frame.last_active],
        "all14":frame[frame.history.eq("all_active")], "mixed14":frame[frame.history.eq("mixed")],
        "missing14":frame[frame.history.eq("incomplete")], "inactive14":frame[frame.history.eq("all_inactive")],
    }


def combine_groups(frame, by, metrics):
    b=frame.groupby(by+["Batch_ID"])[metrics].mean()
    equal=b.groupby(level=by).mean().add_prefix("batch_equal_")
    return equal.reset_index()


def coverage(frame):
    by=SPEC
    k=frame.groupby(by)
    n=k.size().rename("n")
    s=k.agg(covered=("covered","sum"),sample_coverage=("covered","mean"),
            mean_width=("width_kp","mean"),median_width=("width_kp","median"),
            max_width=("width_kp","max"),mean_half_width=("half_width_kp","mean"),interval_score=("interval_score","mean"))
    quantiles=k.width_kp.quantile([.90,.95,.99]).unstack()
    quantiles.columns=["q90_width","q95_width","q99_width"]
    per=frame.groupby(by+["Batch_ID"]).agg(n=("covered","size"),coverage=("covered","mean"),
                    all_covered=("covered","all"),width=("width_kp","mean"),max_width=("width_kp","max"),
                    interval_score=("interval_score","mean"),max_miss=("miss_kp","max")).reset_index()
    batch=per.groupby(by).agg(batches=("Batch_ID","size"),batch_coverage=("coverage","mean"),
              full_batches=("all_covered","sum"),full_batch_coverage=("all_covered","mean"),
              worst_batch_coverage=("coverage","min"),batch_equal_width=("width","mean"),
              batch_equal_interval_score=("interval_score","mean"))
    ids=per.sort_values(["coverage","Batch_ID"]).drop_duplicates(by).set_index(by).Batch_ID.rename("worst_batch_id")
    return n.to_frame().join(s).join(quantiles).join(batch).join(ids).reset_index(),per


def paired_coverage(frame):
    pairs=(("U1","U0"),("U2","U1"),("U3","U2"),("U3","U1"),("U3_val2","U3"),("U3_val3","U3_val2"))
    cols=KEY+["model","alpha","aggregation"]
    stats=["covered","width_kp","interval_score"]
    results=[]
    for left,right in pairs:
        a=frame[frame.scale.eq(left)]
        b=frame[frame.scale.eq(right)]
        paired=a[cols+stats].merge(b[cols+stats],on=cols,validate="one_to_one",suffixes=("","_ref"))
        assert len(paired)==len(a)==len(b)
        for column in stats:
            paired[column]=paired[column].astype(float)-paired[column+"_ref"].astype(float)
        group=["model","aggregation","alpha"]
        for cell,p in paired.groupby(group):
            batch=p.groupby("Batch_ID")[stats].mean()
            row=dict(zip(group,cell),left=left,right=right,n=len(p),batches=len(batch))
            for column in stats:
                qi=interval(batch[column])
                row.update({column+"_delta":batch[column].mean(),column+"_low":qi[0],column+"_high":qi[1]})
            results.append(row)
    return pd.DataFrame(results)


def corr_draw(frame, variables):
    x=rankdata(frame[variables].to_numpy(),axis=0)
    y=rankdata(frame.abs_error_kp.to_numpy())
    p=len(variables)
    moments=np.column_stack([x,x*x,x*y[:,None],y,y*y])
    groups=pd.DataFrame(moments).assign(batch=frame.Batch_ID.to_numpy()).groupby("batch").mean().to_numpy()
    if len(groups)<2:
        return np.full(p,np.nan),np.full(p,np.nan),np.full((1,p),np.nan)
    rows=np.random.default_rng(1203).integers(len(groups),size=(10000,len(groups)))
    def corr(a):
        u,v,w=a[...,:p],a[...,p:2*p],a[...,2*p:3*p]
        m=a[...,3*p,None]
        denom=np.sqrt(np.maximum(0,v-u*u)*np.maximum(0,a[...,3*p+1,None]-m*m))
        return np.divide(w-u*m,denom,out=np.full_like(w,np.nan),where=denom>1e-12)
    return corr(moments.mean(axis=0)),corr(groups.mean(axis=0)),corr(groups[rows].mean(axis=1))


def association(intervals, components):
    q=intervals.query("scale=='U0' and aggregation=='batch_max' and alpha==.1")
    c=components.query("role=='test' and pool=='original' and candidate_id==0")
    variables=["joint_distance","group_distance","tree_range_kp","three_range_kp",*SCALES]
    a=q.merge(c[KEY+list(SCALES)],on=KEY,validate="many_to_one")
    outputs=[]
    comparisons=[("U2","U1"),("U3","U2"),("U3","U1"),("U3_val2","U3"),("U3_val3","U3_val2")]
    for m,f in a.groupby("model"):
        slices=strata(f)
        slices.update({f"joint_{s}":g for s,g in f.groupby("joint_layer")})
        slices.update({f"fold_{s}":g for s,g in f.groupby("fold")})
        for label,g in slices.items():
            if g.empty:
                continue
            sample,batch,draws=corr_draw(g,variables)
            stats=list(zip(variables,sample,batch,draws.T))
            for left,right in comparisons:
                i,j=variables.index(left),variables.index(right)
                stats.append((left+"-"+right,sample[i]-sample[j],batch[i]-batch[j],draws[:,i]-draws[:,j]))
            for name,s,point,d in stats:
                finite=d[np.isfinite(d)]
                low,high=np.quantile(finite,[.025,.975]) if len(finite)>1 else (np.nan,np.nan)
                outputs.append(dict(model=m,stratum=label,component=name,n=len(g),batches=g.Batch_ID.nunique(),
                                    sample_spearman=s,batch_spearman=point,ci_low=low,ci_high=high))
    pairwise=c[["joint_distance","group_distance","tree_range_kp","three_range_kp"]].corr(method="spearman").stack()
    return pd.DataFrame(outputs),pairwise.rename("spearman").rename_axis(["first","second"]).reset_index()


def policy_stats(frame, dimensions):
    group=dimensions+SPEC+["variant","activity_rule","strategy"]
    cols=["action_mm","movement_mm","joint_distance","support_delta","quality_gain","cost_gain","worst_gain","half_width_kp"]
    d=frame.assign(returned=frame.action_mm.notna(),recommend=frame.status.eq("recommend"),
                  abstain=frame.status.eq("abstain"),hold=frame.status.eq("hold"),original_output=frame.status.eq("output"),
                  high_move=frame.movement_mm.gt(.5))
    g=d.groupby(group)
    counts=g.agg(n=("role","size"),returned=("returned","sum"),recommend=("recommend","sum"),
                 hold=("hold","sum"),abstain=("abstain","sum"),original_output=("original_output","sum"),
                 cross_band=("cross_band","sum"),high_move=("high_move","sum"))
    assert counts.n.eq(counts.abstain+counts.hold+counts.recommend+counts.original_output).all()
    stats=counts.join(g[cols].mean()).reset_index()
    if "Batch_ID" not in group:
        stats=stats.merge(combine_groups(d,group,cols),on=group,validate="one_to_one")
    return stats


def policy_pair(frame):
    cols=KEY+["model","aggregation","alpha","variant","activity_rule"]
    metrics=["movement_mm","joint_distance","quality_gain","cost_gain","worst_gain","half_width_kp"]
    spec=[("U0","U0"),("U1","U1"),("U2","U2"),("U3","U3"),("U3_val2","U3_val2"),("U3_val3","U3_val3"),
          ("U2","U1"),("U3","U2"),("U3","U1"),("U3_val2","U3"),("U3_val3","U3_val2")]
    all_p=[]
    for left,right in spec:
        a=frame[(frame.scale==left) & frame.strategy.eq("robust")]
        strat="nominal" if left==right else "robust"
        b=frame[(frame.scale==right) & frame.strategy.eq(strat)]
        both=a[cols+metrics+["action_mm","status"]].merge(b[cols+metrics+["action_mm","status"]],
                    on=cols,validate="one_to_one",suffixes=("","_ref"))
        both["common"]=both.action_mm.notna() & both.action_mm_ref.notna()
        both["changed"]=both.common & (both.action_mm-both.action_mm_ref).abs().gt(1e-10)
        both["status_change"]=both.status.ne(both.status_ref)
        for m in metrics:
            both[m]=both[m]-both[m+"_ref"]
        for name,g in {"all":both, "original370":both[both.tablet_label_id.isin(frame.loc[frame.search_eligible,"tablet_label_id"])],
                       "common299":both[both.tablet_label_id.isin(frame.loc[frame.hold_common,"tablet_label_id"])]}.items():
            grouping=["model","aggregation","alpha","variant","activity_rule"]
            h=g.groupby(grouping)
            counts=h.agg(n=("role","size"),common=("common","sum"),changed=("changed","sum"),status_change=("status_change","sum"))
            avg=combine_groups(g,grouping,metrics)
            all_p.append(counts.reset_index().merge(avg,on=grouping,validate="one_to_one").assign(
                left=left,right=right,right_strategy=strat,stratum=name))
    return pd.concat(all_p,ignore_index=True)


def cross_scores(out, paired, opts, components, thresholds):
    """Score each compared action under a common evaluator and threshold."""
    keys=KEY+["model","aggregation","alpha","variant","activity_rule"]
    keep=keys+["scale","strategy","candidate_id","robust_kp"]
    r=opts[keep].query("strategy=='robust'")
    diffs=[]
    for left,right in [("U2","U1"),("U3","U2"),("U3","U1"),("U3_val2","U3"),("U3_val3","U3_val2")]:
        a=r[r.scale.eq(left)]
        b=r[r.scale.eq(right)]
        cases=a.merge(b,on=keys,validate="one_to_one",suffixes=("_left","_right")).dropna(subset=["candidate_id_left","candidate_id_right"])
        cases["pool"]=np.where(cases.variant.eq("original"),"original","same")
        c=components.query("role=='test'")[KEY+["pool","candidate_id","movement_scaled",*stage.CENTER.values(),left,right]]
        for side in ("left","right"):
            cases=cases.merge(c.rename(columns={"candidate_id":"candidate_id_"+side,**{k:k+"_"+side for k in c.columns if
                              k not in KEY+["pool","candidate_id"]}}),on=KEY+["pool","candidate_id_"+side],validate="many_to_one")
        dest=[]
        for model,g in cases.groupby("model"):
            g=g.copy()
            for chosen in ("left","right"):
                g["center_cost_"+chosen]=abs(g[stage.CENTER[model]+"_"+chosen]-14.5)+.25*g["movement_scaled_"+chosen]
            for evaluator in (left,right):
                t=thresholds.query("scale==@evaluator and model==@model")[["fold","aggregation","alpha","q"]]
                v=g.merge(t,on=["fold","aggregation","alpha"],validate="many_to_one")
                delta=(v.center_cost_left+v.q*v[evaluator+"_left"])-(v.center_cost_right+v.q*v[evaluator+"_right"])
                dest.append(v[keys].assign(left=left,right=right,evaluator=evaluator,robust_delta=delta))
        diffs.extend(dest)
    return pd.concat(diffs,ignore_index=True)


def figures(out,cov,assoc):
    f=out/"coverage_width.png"
    g=cov.query("stratum=='all' and fold==0 and alpha==.1 and scale in ['U0','U1','U2','U3']")
    fig,axs=plt.subplots(1,3,figsize=(12,3.6),layout="constrained",sharey=True)
    colors=["#2a5885","#4f8b69","#b56632","#7c5c89"]
    for ax,m in zip(axs,MODELS):
        for scale,color in zip(SCALES,colors):
            h=g.query("model==@m and scale==@scale")
            for mode,marker in (("pooled","o"),("batch_max","s")):
                s=h[h.aggregation.eq(mode)]
                if len(s):
                    ax.scatter(s.mean_width,s.batch_coverage,marker=marker,color=color,label=scale if mode=="pooled" else None)
        ax.axhline(.90,c="#aaa",ls="--",lw=1)
        ax.set(title=m.replace("_"," ").title(),xlabel="Mean full width (kp)")
    axs[0].set_ylabel("Batch-equal observation coverage")
    axs[-1].legend(frameon=False)
    fig.suptitle("90% nominal level · circles pooled · squares Batch-max")
    fig.savefig(f,dpi=170)
    plt.close(fig)
    f=out/"scale_residual_association.png"
    a=assoc.query("model=='physical_bootstrap' and stratum=='all'").set_index("component")
    components=["joint_distance","group_distance","tree_range_kp","U1","U2","U3"]
    a=a.loc[components]
    fig,ax=plt.subplots(figsize=(7,3.8),layout="constrained")
    y=np.arange(len(a))
    ax.errorbar(a.batch_spearman,y,xerr=np.maximum(0,np.array([a.batch_spearman-a.ci_low,a.ci_high-a.batch_spearman])),
                capsize=3,fmt="o",c="#2a5885")
    ax.set_yticks(y,["Joint distance","Batch-centroid distance","Tree family range","U1","U2","U3"])
    ax.invert_yaxis()
    ax.axvline(0,color="#aaa",ls="--",lw=1)
    ax.set(xlabel="Batch-equal rank association with observed absolute error",title="Physical-Bootstrap · descriptive 95% intervals")
    fig.savefig(f,dpi=170)
    plt.close(fig)


def evaluate(tag):
    stage.check_protocol()
    out=stage.OUT/tag
    stage.d12.read_verified(out,"pretruth.json")
    stage.d12.read_verified(out,"blind_scales.json")
    states=stage.collect(out,"states")
    c=stage.collect(out,"candidate_components_blind")
    p=read(out/"observation_intervals_blind.csv")
    choices=read(out/"choices_blind.csv").merge(states,on=KEY,validate="many_to_one")
    thresholds=read(out/"thresholds.csv")
    assert not p.duplicated(KEY+SPEC).any() and len(p)==28296
    # Outer Test labels enter only here, after the full threshold and choice seal.
    test=states[KEY].copy()
    test["observed_kp"]=stage.d12.get_labels(test,("test",))
    p=p.merge(test,on=KEY,validate="many_to_one").merge(states,on=KEY,validate="many_to_one")
    p["abs_error_kp"]=abs(p.observed_kp-p.center_kp)
    p["lower_kp"]=p.center_kp-p.half_width_kp
    p["upper_kp"]=p.center_kp+p.half_width_kp
    p["covered"]=p.observed_kp.between(p.lower_kp,p.upper_kp)
    p["width_kp"]=2*p.half_width_kp
    p["miss_kp"]=(p.abs_error_kp-p.half_width_kp).clip(lower=0)
    p["interval_score"]=p.width_kp+2*p.miss_kp/p.alpha
    p["floor_component"]=p.sigma_eff-(p.group_component+p.joint_component+p.disagreement_component)
    p["floor_component"]=p.floor_component.clip(lower=0).where(p.scale.ne("U0"),0.)
    p["constant_component"]=np.where(p.scale.eq("U0"),1.,0.)
    np.testing.assert_allclose(p.sigma_eff,p.floor_component+p.constant_component+p.group_component+
                               p.joint_component+p.disagreement_component,atol=1e-12)
    for field in ("floor","constant","group","joint","disagreement"):
        p["half_width_"+field]=p.q*p[field+"_component"]
    t=thresholds.merge(p[KEY+SPEC+["half_width_kp","covered"]],on=["fold",*SPEC])
    assert len(t)==len(p)
    d=read(stage.D12/"test_observed_intervals.csv",usecols=KEY+["scale","aggregation","alpha","half_width_kp","covered"])
    old=read(stage.P3/"observation_intervals.csv",usecols=KEY+SPEC+["half_width_kp","covered"])
    old=pd.concat([d.assign(model="d12_selected"),old],ignore_index=True)
    check=p.merge(old,on=KEY+SPEC,validate="one_to_one",suffixes=("","_old"))
    assert len(check)==len(old)==9432 and check.covered.eq(check.covered_old).all()
    np.testing.assert_allclose(check.half_width_kp,check.half_width_kp_old,atol=1e-10,rtol=1e-10)
    cov,by,cpair=[],[],[]
    evaluation=strata(p)
    evaluation.update({f"joint_{x}":z for x,z in p.groupby("joint_layer")})
    evaluation.update({f"support_tail_{x}":z for x,z in p.groupby("joint_tail")})
    for label,g in evaluation.items():
        s,b=coverage(g)
        cov.append(s.assign(stratum=label,fold=0))
        by.append(b.assign(stratum=label))
        if len(g):
            cpair.append(paired_coverage(g).assign(stratum=label))
        for fold,frame in g.groupby("fold"):
            s,_=coverage(frame)
            cov.append(s.assign(stratum=label,fold=fold))
    coverage_all=pd.concat(cov,ignore_index=True)
    assoc,assoc_pair=association(p,c)
    opt_scopes=strata(choices)
    opt_scopes.update(original370=choices[choices.search_eligible],common299=choices[choices.hold_common])
    policy=[policy_stats(g,[]).assign(stratum=label) for label,g in opt_scopes.items()]
    shift=policy_pair(choices)
    cross=cross_scores(out,shift,choices,c,thresholds)
    source=read(out/"u2_attribution_blind.csv")
    fields={"total_switch":("u1","u2"),"fixed_q_switch":("u1","u2_fixed_q1"),
            "threshold_only":("u1","u1_with_q2"),"u1_floor_switch":("u1","u1_no_floor"),
            "u2_floor_switch":("u2","u2_no_floor"),"same_q_no_floor":("u1_no_floor","u2_fixed_q1_no_floor"),
            "u2_threshold_no_floor":("u2_fixed_q1_no_floor","u2_no_floor")}
    for field,(a,b) in fields.items():
        source[field]=source[a].ne(source[b])
    ua=source.groupby(["model","aggregation","alpha"])[list(fields)].agg(["sum","count"]).reset_index()
    ua.columns=[a+"_"+b if b else a for a,b in ua.columns]
    assert not source.same_q_no_floor.any()
    extremes=p.sort_values("width_kp",ascending=False).groupby(SPEC).head(10)
    failures=p.sort_values("miss_kp",ascending=False).query("miss_kp>0").groupby(SPEC).head(10)
    files=[]
    for name,table in {"observation_intervals":p,"coverage_summary":coverage_all,"coverage_by_batch":pd.concat(by),
                       "coverage_pairs":pd.concat(cpair),"residual_association":assoc,"component_correlations":assoc_pair,
                       "extreme_width":extremes,"coverage_failures":failures,"policy_summary":pd.concat(policy),
                       "policy_by_fold":policy_stats(choices,["fold"]),"policy_by_batch":policy_stats(choices,["fold","Batch_ID"]),
                       "policy_pairs":shift,"cross_scored_choices":cross,
                       "u2_attribution":source,"u2_attribution_summary":ua}.items():
        write(out,name,table)
        files.append(out/(name+".csv"))
    figures(out,coverage_all,assoc)
    files+=list(out.glob("*.png"))
    stage.seal(out,"evaluated",files+[out/"pretruth.json"],test_role_rows=len(test),baseline_intervals_replayed=len(check),
               exploratory=True,chosen_after_test=False)
    print(f"Test rows={len(test)}; coverage baseline matches={len(check)}; policy rows={len(choices)}",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default="run_v1")
    args=parser.parse_args()
    evaluate(args.tag)
