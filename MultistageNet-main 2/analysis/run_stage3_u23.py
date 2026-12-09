"""D15 Stage III scale extension. Each phase has a separate input/output seal."""
import argparse
import itertools
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

import run_physical_stage3_d13 as p3
import run_stage23_d12 as d12

KEY = d12.KEY
MODELS = ("physical_bootstrap", "physical_real", "d12_selected")
CENTER = {"physical_bootstrap": "physical_bootstrap_kp", "physical_real": "physical_real_kp",
          "d12_selected": "prediction_kp"}
SCALES = ("U0", "U1", "U2", "U3", "U3_val2", "U3_val3")
SPEC = ["model", "scale", "aggregation", "alpha"]
BASE = d12.DEFAULT.parent
OUT = BASE / "stage3_u23_d15_20261204"
D12, D13, P3 = d12.DEFAULT, p3.D13, p3.OUT
D14 = BASE / "press_eligibility_ablation_20261204/run_v2"
CAND = D13 / "full_replay/candidate_predictions_blind.csv"
BASE_KEYS = KEY + ["candidate_id"]


def read(path, **kwargs):
    return pd.read_csv(path, low_memory=False, **kwargs)


def write(out, name, table):
    table.to_csv(out / (name+".csv"), mode="x", index=False)


def seal(out, name, files, **extra):
    d12.r2.save_json(out / (name+".json"), dict(files=d12.files_under(out, files), **extra))


def freeze():
    d12.inputs()
    verification = [(D12, "complete.json"), (D13, "complete.json"),
                    (D13/"full_replay", "replayed.json"), (P3, "pretruth.json"),
                    (D14, "pretruth.json")]
    for folder, file in verification:
        d12.read_verified(folder, file)
    paths = [folder/file for folder, file in verification]
    paths += [Path(__file__), Path(__file__).with_name("evaluate_stage3_u23.py"), Path(p3.__file__),
              Path(d12.__file__), Path(d12.r2.__file__),
              d12.r2.OUT/"protocol.json", d12.r2.OUT/"fold_roles.csv", CAND, D12/"fit_scales.csv",
              D12/"predictions_blind.csv", D12/"thresholds.csv", P3/"thresholds.csv",
              D12/"calibration_scores.csv", P3/"calibration_scores.csv", D12/"robust_comparison.csv",
              P3/"choices_blind.csv", D12/"test_observed_intervals.csv", P3/"observation_intervals.csv"]
    for f in range(1, 6):
        paths += [D12/f"fold_{f}/preprocessing.joblib", D14/f"fold_{f}/states.csv",
                  D14/f"fold_{f}/candidate_predictions_blind.csv", D14/f"fold_{f}/policy_choices_blind.csv"]
    OUT.mkdir(exist_ok=False)
    d12.r2.save_json(OUT/"protocol.json", {
        "decision": "D15 EXP-04 extension authorized 2026-12-04; same-source exploration",
        "sources": d12.files_under(d12.ROOT.parent, paths),
        "centers": CENTER, "center_family": "D12 fold 1 HGB, folds 2-5 RF; D13 fixed704 three-seed averages",
        "geometry": "D12 standardized 117-state RMS distance; Fit observed-action joint nearest neighbor; state centroid per Fit Batch, nearest centroid; Fit rows exclude full own Batch from centroid and joint references",
        "normalization": "sample q90 linear interpolation; 0.01 distance/kp reference floor, then .05 effective-scale floor after equal sum",
        "scales": {"U0":"1","U1":"dT/cT","U2":"dT/cT+dGroup/cG","U3":"U2_raw+range(RF,HGB)/Fit-OOF q90",
                   "U3_val2":"U2_raw+range(RF,HGB)/Validation q90",
                   "U3_val3":"U2_raw+range(RF,HGB,ActionStage)/Validation q90; original pool only"},
        "oof": "GroupKFold(4) on ordered outer Fit observations by Batch; imputer/scaler/action scaling fit on inner train; D12 RF/HGB seed 0,1,2; no auxiliary Student; 24 fits per fold, reuse smoke fold",
        "calibration": "per fold/center independent observation residual; alpha .10/.20, pooled and Batch-max exact ranks; same sigma for score and half-width; frozen U0/U1 replay and retain thresholds",
        "policy": "same pool per comparison; center quality abs(kp-14.5), original .25 movement coefficient, tie move then action then id; G2 fixed last/all14 qualification, Hold only where supported, strict gain >1e-10 for distinct recommendation",
        "evaluation": "observation-only cover; paired 10000 Batch draws seed 1203, weighted midranks, coverage/width/Interval Score and tails; Fit-only joint tertiles, fixed q95 support, D14 strata and denominators; all conditions retained",
        "u2_attribution": "same q/no floor analytic invariance; counterfactual U1 q with U2 scale, U2 q with U1 scale, and U2 q without floors; diagnostics only",
        "order": "freeze -> smoke old-score/old-choice replay and synthetic; no new Calibration/Test target access -> remaining four folds -> all blind scale seal -> calibration -> choices seal -> unified Test -> verify",
        "out_of_scope": "G2 val3, G3, auxiliary Student, new center fit, CIO, anchor or label changes"})


def check_protocol():
    sources=d12.read_json(OUT/"protocol.json")["sources"]
    repair=OUT/"engineering_repair.json"
    if repair.exists():
        r=d12.read_json(repair)
        key=Path(__file__).relative_to(d12.ROOT.parent).as_posix()
        assert d12.r2.digest(OUT/"runner_v1_snapshot.py")==sources[key]==r["original_sha256"]
        assert d12.r2.digest(OUT/"protocol.json")==r["protocol_sha256"]
        sources[key]=r["revised_sha256"]
    d12.verify(d12.ROOT.parent,sources)


def q90(values, floor=.01):
    assert np.isfinite(values).all() and len(values)
    raw = float(np.quantile(values, .90))
    return raw, max(raw, floor)


def effective(c):
    c["U0"] = 1.
    c["U1_raw"] = c.dT_norm
    c["U2_raw"] = c.dT_norm+c.group_norm
    for name in SCALES[3:]:
        c[name+"_raw"] = c.U2_raw+c["ens_"+name+"_norm"]
    for name in SCALES[1:]:
        c[name] = c[name+"_raw"].clip(lower=.05)
    return c


def fit_oof(part, machine):
    fit = part.loc[part.role.eq("fit")].reset_index(drop=True)
    y = d12.get_labels(fit[KEY], ("fit",))
    out, log = [], []
    for inner,(a,b) in enumerate(GroupKFold(4).split(fit, groups=fit.Batch_ID), 1):
        assert set(fit.Batch_ID.iloc[a]).isdisjoint(fit.Batch_ID.iloc[b])
        local = fit.copy()
        local.loc[b,"role"] = "inner_held"
        _, x, _, _, prep = d12.design(local, machine)
        _, xa, _, _, independent = d12.design(local.iloc[a], machine)
        np.testing.assert_allclose(x[a], xa, atol=1e-12)
        assert prep["action_mean"] == independent["action_mean"]
        pred = {}
        for model, seed in itertools.product(("rf","hgb"), d12.SEEDS):
            t = time.perf_counter()
            est = d12.r2.gate.tree_model(model, seed)
            if model == "rf":
                est.set_params(n_jobs=1)
            est.fit(x[a], y[a])
            pred[f"{model}_{seed}"] = est.predict(x[b])
            log.append(dict(fold=fit.fold.iloc[0], inner=inner, model=model, seed=seed,
                            fit_rows=len(a), held_rows=len(b), train_batches=",".join(map(str,sorted(fit.Batch_ID.iloc[a].unique()))),
                            held_batches=",".join(map(str,sorted(fit.Batch_ID.iloc[b].unique()))), seconds=time.perf_counter()-t))
        out.append(fit.loc[b,KEY].assign(inner=inner, **pred))
    oof = pd.concat(out, ignore_index=True)
    assert len(oof)==len(fit) and not oof.duplicated(KEY).any()
    assert oof.groupby("Batch_ID").inner.nunique().eq(1).all()
    for model in ("rf","hgb"):
        oof[model+"_kp"] = oof[[f"{model}_{s}" for s in d12.SEEDS]].mean(axis=1)
    oof["disagreement_kp"] = abs(oof.rf_kp-oof.hgb_kp)
    return oof, pd.DataFrame(log)


def baseline_thresholds():
    return pd.concat([read(D12/"thresholds.csv").assign(model="d12_selected"), read(P3/"thresholds.csv")],
                     ignore_index=True)


def check_old_scores(fold):
    d = read(D12/"calibration_scores.csv", usecols=KEY+["score_U0","score_U1"])
    d = d.melt(id_vars=KEY, var_name="scale", value_name="score").assign(model="d12_selected")
    d["scale"] = d.scale.str.removeprefix("score_")
    p = read(P3/"calibration_scores.csv", usecols=KEY+["model","scale","score"])
    scored = pd.concat([d,p]).query("fold==@fold")
    t = baseline_thresholds().query("fold==@fold")
    for spec in t.itertuples():
        g = scored.loc[scored.model.eq(spec.model) & scored.scale.eq(spec.scale)]
        ref = rank(g.score.to_numpy(), g.Batch_ID.to_numpy(), spec.alpha, spec.aggregation)
        compare_quantile(ref, spec)
    return len(t)


def rank(scores, batches, alpha, agg):
    if agg == "batch_max":
        scores = pd.DataFrame({"score":scores,"batch":batches}).groupby("batch").score.max().to_numpy()
    ordered = np.sort(scores)
    n = len(ordered)
    k = int(np.ceil((n+1)*(1-alpha)))
    assert n>=2 and np.isfinite(ordered).all()
    return dict(q=float(ordered[k-1]) if k<=n else np.inf, rank=k, n=n,
                maximum=float(ordered[-1]), second=float(ordered[-2]))


def compare_quantile(got, ref):
    known = ref.to_dict() if isinstance(ref, pd.Series) else ref._asdict()
    assert got["rank"] == known["rank"] and got["n"] == known["n"]
    np.testing.assert_allclose([got[k] for k in ("q","maximum","second")], [known[k] for k in ("q","maximum","second")],
                               rtol=1e-12, atol=1e-12)


def fold_components(fold, roles, machine, old, ref_scales, target):
    start=time.perf_counter()
    part=d12.ordered(roles, fold)
    prep=joblib.load(D12/f"fold_{fold}/preprocessing.joblib")
    z, _, prev, obs, _=d12.design(part, machine, prep)
    fit=part.role.eq("fit").to_numpy()
    idx=pd.Series(np.arange(len(part)), index=part.tablet_label_id)
    fit_batch=part.Batch_ID.to_numpy()[fit]
    fit_table=pd.DataFrame(z[fit]).assign(Batch_ID=fit_batch)
    centers=fit_table.groupby("Batch_ID").mean()
    center_dist=cdist(z,centers)/np.sqrt(z.shape[1])
    assert len(centers)>1 and np.isfinite(center_dist).all()
    group_oof=np.where(fit_batch[:,None]==centers.index.to_numpy(), np.inf, center_dist[fit]).min(axis=1)
    cg_raw,cg=q90(group_oof)
    action_scale=ref_scales.action_fit_iqr_floor_mm
    d=cdist(z[fit],z[fit])/np.sqrt(z.shape[1])
    joint=np.hypot(d,(obs[fit,None]-obs[fit])/action_scale)
    joint_oof=np.where(fit_batch[:,None]==fit_batch,np.inf,joint).min(axis=1)
    ct_raw,ct=q90(joint_oof)
    np.testing.assert_allclose(ct,ref_scales.joint_fit_q90_floor,atol=1e-12,rtol=1e-12)
    fit_geom=part.loc[fit,KEY].assign(group_leave_batch=group_oof,joint_leave_batch=joint_oof)
    g2=read(D14/f"fold_{fold}/candidate_predictions_blind.csv").query("pool=='same'").copy()
    g2["prediction_kp"]=g2[old.family.iloc[0]+"_kp"]
    g2["family"]=old.family.iloc[0]
    old=old.assign(pool="original")
    c=pd.concat([old,g2],ignore_index=True)
    assert not c.duplicated(BASE_KEYS+["pool"]).any()
    assert len(old.query("role=='test' and candidate_id==0"))==part.role.eq("test").sum()
    loc=idx.loc[c.tablet_label_id].to_numpy()
    assert np.array_equal(part.role.to_numpy()[loc],c.role) and np.array_equal(part.Batch_ID.to_numpy()[loc],c.Batch_ID)
    original=c.pool.eq("original")
    np.testing.assert_allclose(c.loc[original,"a_prev_mm"],prev[loc[original]],atol=1e-12)
    # D14's extension rows omit the references. Recover by the already
    # verified fold/role/measurement/batch keys, using the frozen input windows.
    c.loc[~original,"a_prev_mm"]=prev[loc[~original]]
    c.loc[~original,"a_obs_mm"]=obs[loc[~original]]
    np.testing.assert_allclose(c.movement_mm,abs(c.action_mm-c.a_prev_mm),atol=1e-9,rtol=0)
    nearest=center_dist[loc].argmin(axis=1)
    c["center_Batch_ID"]=centers.index.to_numpy()[nearest]
    c["group_distance"]=center_dist[loc,nearest]
    c["group_norm"]=c.group_distance/cg
    c["dT_norm"]=c.joint_distance/ct
    oof,fitlog=fit_oof(part,machine)
    ref=old.query("role=='validation' and candidate_id==0").copy()
    v=d12.DEFAULT/"predictions_blind.csv"
    val=read(v).query("fold==@fold and role=='validation'")
    view=ref.merge(val,on=KEY,validate="one_to_one")
    assert len(ref)==len(val)==len(view)
    for m in ("rf","hgb","action_stage"):
        np.testing.assert_allclose(view[m+"_kp"],view[m],atol=1e-10,rtol=1e-10)
    def spread(frame, members):
        a=frame[[m+"_kp" for m in members]].to_numpy()
        return np.ptp(a,axis=1)
    c["tree_range_kp"]=spread(c,("rf","hgb"))
    c["three_range_kp"]=spread(c,("rf","hgb","action_stage"))
    ref["tree_range_kp"]=spread(ref,("rf","hgb"))
    ref["three_range_kp"]=spread(ref,("rf","hgb","action_stage"))
    refs={"U3":oof.disagreement_kp,"U3_val2":ref.tree_range_kp,"U3_val3":ref.three_range_kp}
    constants=dict(fold=fold,cT=ct,cT_raw=ct_raw,cG=cg,cG_raw=cg_raw,
                   support_tertile_1=np.quantile(joint_oof,1/3),support_tertile_2=np.quantile(joint_oof,2/3),
                   support_q95=ref_scales.support_joint_q95, fit_n=fit.sum(), fit_batches=len(centers), val_n=len(ref))
    for name, values in refs.items():
        raw, const=q90(values)
        c["ens_"+name+"_norm"]=c["three_range_kp" if name=="U3_val3" else "tree_range_kp"]/const
        constants.update({name+"_ce":const,name+"_ce_raw":raw,name+"_ref_n":len(values)})
    c=effective(c)
    c["joint_layer"]=np.select([c.joint_distance.le(constants["support_tertile_1"]),
                                c.joint_distance.le(constants["support_tertile_2"])],["low","mid"],default="high")
    c["joint_tail"]=c.joint_distance.gt(constants["support_q95"])
    np.testing.assert_allclose(c.U1,c.sigma_U1,atol=1e-11,rtol=1e-11)
    use=c.pool.eq("original")
    assert np.isfinite(c.loc[use,list(SCALES)]).all().all()
    assert np.isfinite(c.loc[~use,list(SCALES[:-1])]).all().all()
    assert c.loc[~use,"U3_val3"].isna().all()
    assert c.groupby(KEY).group_norm.nunique().eq(1).all()
    states=read(D14/f"fold_{fold}/states.csv")
    assert len(states)==part.role.eq("test").sum()
    assert len(g2.groupby(KEY))==states.last_active.sum()
    for name, frame in (("fit_oof_predictions",oof),("oof_fit_log",fitlog),("fit_geometry",fit_geom),
                        ("fit_centroids",centers.reset_index()),("scale_constants",pd.DataFrame([constants])),
                        ("validation_disagreement",ref[KEY+["tree_range_kp","three_range_kp"]]),
                        ("candidate_components_blind",c),("states",states)):
        write(target,name,frame)
    print(f"fold={fold} models_fit={len(fitlog)} candidate_rows={len(c)} elapsed_seconds={time.perf_counter()-start:.2f}",flush=True)


def synthetic():
    v=effective(pd.DataFrame(dict(dT_norm=[0.,.03,.3],group_norm=[.01,.03,.2],
                                 ens_U3_norm=[.01,.03,.7],ens_U3_val2_norm=[.01,.03,.4],
                                 ens_U3_val3_norm=[.01,.03,.5])))
    np.testing.assert_allclose(v.U1,[.05,.05,.3])
    np.testing.assert_allclose(v.U2,[.05,.06,.5])
    np.testing.assert_allclose(v.U3,[.05,.09,1.2])
    batches=np.repeat(np.arange(14),2)
    scores=np.arange(28)
    for alpha, k, q in ((.1,14,27),(.2,12,23)):
        got=rank(scores[::-1],batches[::-1],alpha,"batch_max")
        assert got["rank"]==k and got["q"]==q
    assert np.isinf(rank(np.arange(4),np.arange(4),.1,"pooled")["q"])
    raw=v.U1_raw.to_numpy()
    quality=np.array([.5,.3,.1])
    assert np.argmin(quality+.9*raw)==np.argmin(quality+.9*(raw+.8))


def best(pool, objective):
    return (pool.sort_values([objective,"movement_mm","action_mm","candidate_id"])
            .drop_duplicates(KEY).set_index(KEY))


def scored(c, model, spec):
    g=c.copy()
    g["center_kp"]=g[CENTER[model]]
    g["quality_kp"]=abs(g.center_kp-14.5)
    g["cost_kp"]=g.quality_kp+.25*g.movement_scaled
    g["half_width_kp"]=spec.q*g[spec.scale]
    g["robust_kp"]=g.cost_kp+g.half_width_kp
    assert np.isfinite(g[["cost_kp","robust_kp"]]).all().all()
    return g


def original_choices(c, states, spec):
    g=scored(c,spec.model,spec)
    pool=g[g.eligible & g.candidate_id.gt(0)]
    state=states.set_index(KEY)
    result=[]
    obs=g.loc[g.candidate_id.eq(0)].set_index(KEY)
    assert obs.index.is_unique
    for strategy,score in (("nominal","cost_kp"),("robust","robust_kp")):
        w=best(pool,score).reindex(state.index)
        d=decorate(w,obs.loc[state.index])
        result.append(d.assign(strategy=strategy,variant="original",activity_rule="none",
                               status=np.where(w.candidate_id.notna(),"output","abstain"),
                               reason=np.where(w.candidate_id.notna(),"","no_original_pool")))
    n,r=result
    assert (r.robust_kp.fillna(0)<=n.robust_kp.fillna(0)+1e-10).all()
    if spec.scale=="U0":
        np.testing.assert_allclose(n.candidate_id,r.candidate_id,equal_nan=True)
    return pd.concat(result).reset_index()


def decorate(pick, obs):
    fields=["candidate_id","action_mm","center_kp","quality_kp","cost_kp","half_width_kp","robust_kp",
            "movement_mm","joint_distance"]
    return pick[fields].assign(quality_gain=obs.quality_kp-pick.quality_kp,
                               cost_gain=obs.cost_kp-pick.cost_kp,
                               worst_gain=obs.robust_kp-pick.robust_kp,
                               support_delta=pick.joint_distance-obs.joint_distance,
                               cross_band=pick.action_mm.notna() & pick.action_mm.ge(5).ne(obs.a_prev_mm.ge(5)))


def g2_choices(c, original, states, spec):
    g=scored(c,spec.model,spec)
    obs=scored(original.loc[original.candidate_id.eq(0)],spec.model,spec).set_index(KEY)
    state=states.set_index(KEY)
    hold=g.loc[g.candidate_id.eq(-1)].set_index(KEY).reindex(state.index)
    assert hold.index.is_unique and hold.eligible.notna().sum()==state.last_active.sum()
    pool=g.loc[g.eligible & g.candidate_id.ge(0)]
    result=[]
    for strategy,score in (("nominal","cost_kp"),("robust","robust_kp")):
        for rule in ("last","all14"):
            qualified=state.last_active & (True if rule=="last" else state.history.eq("all_active"))
            w=best(pool,score).reindex(state.index)
            available=w.candidate_id.notna() & qualified
            v=decorate(w.where(available), obs.loc[state.index])
            result.append(v.assign(strategy=strategy,variant="G2_pool",activity_rule=rule,
                                   status=np.where(available,"output","abstain"),
                                   reason=np.select([available,~qualified],["","ineligible_activity"],default="empty_pool")))
            d=best(pool[pool.movement_mm.gt(1e-10)],score).reindex(state.index)
            recommend=qualified & d[score].lt(hold[score]-1e-10)
            held=qualified & ~recommend & hold.eligible.eq(True)
            picked=d.where(recommend)
            picked.loc[held,hold.columns]=hold.loc[held]
            v=decorate(picked, obs.loc[state.index])
            h_reason=np.select([~state.last_valid,state.history.eq("incomplete"),state.history.eq("mixed")],
                               ["missing_last","incomplete_history","mixed_history"],default="inactive")
            result.append(v.assign(strategy=strategy,variant="G2_qualified",activity_rule=rule,
                                   status=np.select([recommend,held],["recommend","hold"],default="abstain"),
                                   reason=np.select([recommend,~qualified,d.candidate_id.notna(),held],
                                         ["",h_reason,"no_improvement_vs_hold","empty_distinct_pool"],
                                         default=hold.reject_reason.fillna("empty_distinct_pool"))))
    return pd.concat(result).reset_index()


def old_choices(fold):
    left=read(D12/"robust_comparison.csv").rename(columns={"nominal_id":"nominal_candidate_id","robust_id":"robust_candidate_id"})
    left=left.assign(model="d12_selected")
    right=read(P3/"choices_blind.csv")
    ids=["nominal_candidate_id","robust_candidate_id"]
    joined=pd.concat([a[KEY+SPEC+ids] for a in (left,right)],ignore_index=True)
    return joined.query("fold==@fold").melt(id_vars=KEY+SPEC,var_name="strategy",value_name="candidate_id").assign(
        strategy=lambda a:a.strategy.str.removesuffix("_candidate_id"))


def check_choices(choices, fold):
    ref=old_choices(fold)
    keys=KEY+SPEC+["strategy"]
    obtained=choices.query("variant=='original' and scale in ['U0','U1']")
    merged=ref.merge(obtained[keys+["candidate_id"]],on=keys,validate="one_to_one",suffixes=("_old",""))
    assert len(merged)==len(ref)==len(obtained)
    np.testing.assert_allclose(merged.candidate_id,merged.candidate_id_old,equal_nan=True)
    return len(merged)


def collect(out,name):
    return pd.concat([read(out/f"fold_{i}"/(name+".csv")) for i in range(1,6)],ignore_index=True)


def construct(tag, phase):
    check_protocol()
    target=OUT/tag
    roles,machine=d12.inputs()
    candidates=read(CAND)
    scales=read(D12/"fit_scales.csv").set_index("fold")
    if phase=="smoke":
        synthetic()
        target.mkdir(exist_ok=False)
        folder=target/"fold_1"
        folder.mkdir()
        fold_components(1,roles,machine,candidates.query("fold==1"),scales.loc[1],folder)
        old=read(folder/"candidate_components_blind.csv").query("pool=='original' and role=='test'")
        states=read(folder/"states.csv")
        choices=[]
        for row in baseline_thresholds().query("fold==1").itertuples():
            choices.append(original_choices(old,states,row).assign(**{k:getattr(row,k) for k in SPEC}))
        matches=check_choices(pd.concat(choices),1)
        n=check_old_scores(1)
        seal(target,"smoke",list(folder.glob("*.csv")),synthetic="pass",frozen_thresholds_replayed=n,
             frozen_choice_keys=matches,fit_models=24,new_calibration_truth_reads=0,test_truth_reads=0)
        print(f"smoke passed: thresholds={n} choice_keys={matches}",flush=True)
    else:
        d12.read_verified(target,"smoke.json")
        for f in range(2,6):
            folder=target/f"fold_{f}"
            folder.mkdir()
            fold_components(f,roles,machine,candidates.query("fold==@f"),scales.loc[f],folder)
        files=list(target.glob("fold_*/*.csv"))+[target/"smoke.json"]
        assert len(collect(target,"oof_fit_log"))==120
        assert len(collect(target,"fit_oof_predictions"))==781
        seal(target,"blind_scales",files,fit_models=120,new_calibration_truth_reads=0,test_truth_reads=0)


def attribution(test, t, fold):
    pairs=[]
    for settings,g in t.query("scale in ['U1','U2']").groupby(["model","aggregation","alpha"]):
        model,agg,alpha=settings
        q1=g.query("scale=='U1'").q.item()
        q2=g.query("scale=='U2'").q.item()
        candidates=test[test.eligible & test.candidate_id.gt(0)].copy()
        base=abs(candidates[CENTER[model]]-14.5)+.25*candidates.movement_scaled
        definitions={"u1":q1*candidates.U1, "u1_no_floor":q1*candidates.U1_raw,
                     "u2":q2*candidates.U2, "u2_no_floor":q2*candidates.U2_raw,
                     "u2_no_floor_no_group":q2*candidates.U1_raw,
                     "u2_fixed_q1":q1*candidates.U2, "u2_fixed_q1_no_floor":q1*candidates.U2_raw,
                     "u1_with_q2":q2*candidates.U1}
        out=[]
        for name,penalty in definitions.items():
            out.append(best(candidates.assign(total=base+penalty),"total").candidate_id.rename(name))
        measured=pd.concat(out,axis=1).reset_index()
        assert measured.u2_no_floor.eq(measured.u2_no_floor_no_group).all()
        assert measured.u1_no_floor.eq(measured.u2_fixed_q1_no_floor).all()
        pairs.append(measured.assign(model=model,aggregation=agg,alpha=alpha,q1=q1,q2=q2))
    return pd.concat(pairs,ignore_index=True)


def calibrate(tag):
    check_protocol()
    target=OUT/tag
    d12.read_verified(target,"blind_scales.json")
    centers=collect(target,"candidate_components_blind")
    states=collect(target,"states")
    assert len(states)==393 and states.Batch_ID.nunique()==67 and states.tablet_label_id.is_unique
    assert states.search_eligible.sum()==370 and states.hold_common.sum()==299 and states.last_active.sum()==340
    base=baseline_thresholds().set_index(["fold",*SPEC])
    tables,scores,choices,intervals,diagnostics=[],[],[],[],[]
    for fold, frame in centers.groupby("fold"):
        cal=frame.query("pool=='original' and role=='calibration' and candidate_id==0").copy()
        y=d12.get_labels(cal[KEY],("calibration",))
        assert cal.Batch_ID.nunique()==14 and cal.tablet_label_id.is_unique
        for model,scale in itertools.product(MODELS,SCALES):
            point=cal[CENTER[model]].to_numpy()
            e=abs(y-point)
            vals=e/cal[scale].to_numpy()
            scores.append(cal[KEY].assign(model=model,scale=scale,observed_kp=y,abs_error_kp=e,
                                           sigma=cal[scale].to_numpy(),score=vals))
            for alpha,agg in itertools.product((.1,.2),("pooled","batch_max")):
                v=rank(vals,cal.Batch_ID.to_numpy(),alpha,agg)
                other=d12.r2.conformal(e,cal[scale],cal.Batch_ID.to_numpy(),alpha,agg=="batch_max")
                np.testing.assert_allclose([v[k] for k in ("q","rank","n","maximum","second")],other,atol=1e-12,rtol=1e-12)
                assert np.isfinite(v["q"])
                if scale in ("U0","U1"):
                    frozen=base.loc[(fold,model,scale,agg,alpha)]
                    compare_quantile(v,frozen)
                    v["q"]=frozen.q
                ordering=cal[KEY].assign(score=vals)
                if agg=="batch_max":
                    ordering=ordering.sort_values(["score","tablet_label_id"]).drop_duplicates("Batch_ID",keep="last")
                ordering=ordering.sort_values(["score","Batch_ID","tablet_label_id"])
                attaining=ordering.iloc[v["rank"]-1]
                tables.append(dict(fold=fold,model=model,scale=scale,aggregation=agg,alpha=alpha,**v,
                                   rank_batch=int(attaining.Batch_ID),rank_measurement=int(attaining.tablet_label_id)))
        all_t=pd.DataFrame(tables).query("fold==@fold")
        test=frame.query("pool=='original' and role=='test'")
        g2=frame.query("pool=='same'")
        state=states.loc[states.fold.eq(fold)]
        diagnostics.append(attribution(test,all_t,fold))
        fold_choices=[]
        for spec in all_t.itertuples():
            props={k:getattr(spec,k) for k in SPEC}
            original=original_choices(test,state,spec).assign(**props)
            fold_choices.append(original)
            observed=scored(test.loc[test.candidate_id.eq(0)],spec.model,spec)
            use=["fold","role","tablet_label_id","Batch_ID","center_kp","half_width_kp","joint_distance",
                 "dT_norm","group_distance","group_norm","tree_range_kp","three_range_kp","joint_tail","joint_layer"]
            penalty=("ens_"+spec.scale+"_norm") if spec.scale.startswith("U3") else None
            intervals.append(observed[use].assign(sigma_eff=observed[spec.scale],q=spec.q,
                              group_component=observed.group_norm if spec.scale not in ("U0","U1") else 0.,
                              joint_component=observed.dT_norm if spec.scale!="U0" else 0.,
                              disagreement_component=observed[penalty] if penalty else 0.,**props))
            if spec.scale!="U3_val3":
                fold_choices.append(g2_choices(g2,test,state,spec).assign(**props))
        c=pd.concat(fold_choices,ignore_index=True)
        print(f"fold={fold} original_baseline_keys={check_choices(c,fold)}",flush=True)
        choices.append(c)
    result={"thresholds":pd.DataFrame(tables),"calibration_scores":pd.concat(scores),
            "choices_blind":pd.concat(choices),"observation_intervals_blind":pd.concat(intervals),
            "u2_attribution_blind":pd.concat(diagnostics)}
    assert len(result["thresholds"])==360 and len(result["calibration_scores"])==7200
    assert len(result["observation_intervals_blind"])==28296
    for name,frame in result.items():
        write(target,name,frame)
    seal(target,"pretruth",[target/(n+".csv") for n in result]+[target/"blind_scales.json"],
         calibration_role_rows=400,test_truth_reads=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("freeze","smoke","build","calibrate"))
    parser.add_argument("--tag",default="run_v1")
    args=parser.parse_args()
    with threadpool_limits(limits=1):
        if args.phase=="freeze":
            freeze()
        elif args.phase=="calibrate":
            calibrate(args.tag)
        else:
            construct(args.tag,args.phase)
