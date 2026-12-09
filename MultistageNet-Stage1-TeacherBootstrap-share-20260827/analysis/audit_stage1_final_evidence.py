"""Verify Stage I archives and recompute evidence without fitting or selecting models."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "save/analysis"
OUT = BASE / "stage1_final_evidence_audit_20261206"
EXPERIMENTS = {"X08": BASE / "stage1_physical_budget_time_axis_x08",
               "X10": BASE / "stage1_label_density_x10", "X11": BASE / "stage1_structure_long_budget_x11"}
OLD = BASE / "stage1_entered_floor_v02"
IDENTITY = ["fold", "Batch_ID", "tablet_label_id", "Target_Hardness"]
PAIR = ["fold", "Batch_ID"]
KEY = IDENTITY + ["seed", "cap", "rule"]
RANDOM = [f"random_{seed}" for seed in range(20260710, 20260715)]


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def config(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read(directory, name):
    return pd.read_csv(directory / (name+".csv"), low_memory=False, float_precision="round_trip")


def save(name, frame):
    frame.to_csv(OUT/(name+".csv"), index=False, mode="x")


def validate_archives():
    result = []
    for exp, folder in EXPERIMENTS.items():
        protocol = config(folder/"protocol.json")
        done = config(folder/"complete.json")
        assert done["protocol_sha256"] == digest(folder/"protocol.json")
        batches = [(ROOT, protocol["source_sha256"], "source")]
        for mark in sorted(folder.rglob("complete.json")):
            entries = config(mark).get("files_sha256", {})
            if entries:
                batches.append((mark.parent, entries, "completion"))
        for base, entries, kind in batches:
            for rel, expected in entries.items():
                p = base.joinpath(*rel.replace("\\","/").split("/"))
                actual = digest(p) if p.is_file() else None
                result.append(dict(experiment=exp, kind=kind, file=p.relative_to(ROOT).as_posix(),
                                   expected=expected, actual=actual, verified=actual==expected))
    return pd.DataFrame(result)


def activity():
    x08, x10, x11 = EXPERIMENTS.values()
    oldroles = read(OLD,"fold_assignment")
    oldp = read(OLD,"predictions")
    keys = oldp[IDENTITY].drop_duplicates().sort_values(IDENTITY).reset_index(drop=True)
    assert len(keys) == 393 and keys.Batch_ID.nunique() == 67
    assert oldroles.groupby(PAIR).role.nunique().eq(1).all()
    for folder in (x08,x10,x11):
        obskeys = read(folder,"predictions")[IDENTITY].drop_duplicates().sort_values(IDENTITY).reset_index(drop=True)
        pd.testing.assert_frame_equal(obskeys,keys)
    source = read(x10,"label_subsets").query("ratio==100 and subset_seed==-1")
    role_keys = ["fold","tablet_label_id","Batch_ID","crossfit_fold"]
    pd.testing.assert_frame_equal(source[role_keys].reset_index(drop=True),
                    oldroles.query("role=='fit'")[role_keys].reset_index(drop=True),check_dtype=False)

    p10 = read(x10,"predictions").query("ratio==100 and model=='physical'").copy()
    p11 = read(x11,"predictions")
    old_boot = p10.query("condition=='full_pseudo'").sort_values(KEY).reset_index(drop=True)
    new_boot = p11.query("model=='physical'").sort_values(KEY).reset_index(drop=True)
    pd.testing.assert_frame_equal(old_boot[KEY+["predicted"]],new_boot[KEY+["predicted"]])
    t = read(x11,"tree_predictions")
    a = t.sort_values(["model"]+IDENTITY)
    b = oldp[oldp.model.isin(t.model.unique())].sort_values(["model"]+IDENTITY)
    pd.testing.assert_frame_equal(a[["model",*IDENTITY,"predicted"]].reset_index(drop=True),
                                 b[["model",*IDENTITY,"predicted"]].reset_index(drop=True))

    r10 = read(x10,"runs").query("ratio==100 and model=='physical'")
    r11 = read(x11,"runs")
    base = ["fold","seed","cap","rule"]
    reuse_fields = ["updates","checkpoint_sha256","real_exposures","pseudo_exposures","pseudo_distinct","pseudo_cumulative_weight"]
    u = r10.query("condition=='full_pseudo'").sort_values(base).reset_index(drop=True)
    v = r11.query("model=='physical'").sort_values(base).reset_index(drop=True)
    pd.testing.assert_frame_equal(u[base+reuse_fields],v[base+reuse_fields],check_exact=False,atol=1e-12,rtol=1e-12)
    for row in v.itertuples():
        assert digest(ROOT/row.checkpoint)==row.checkpoint_sha256
    fold_manifest = []
    for fold in range(1,6):
        v02p = OLD/f"fold_{fold}"/"pseudo_manifest.csv"
        x10p = x10/f"f{fold}_s-1_r100"/"pseudo_manifest.csv"
        original = read(v02p.parent,"pseudo_manifest")
        frozen = read(x10p.parent,"pseudo_manifest")
        pd.testing.assert_frame_equal(original,frozen)
        fold_manifest.append(dict(fold=fold,fit_rows=len(source.query("fold==@fold")),candidates=len(original),
                                  retained=int(original.gate_retained.sum()),v02_sha256=digest(v02p),
                                  x10_sha256=digest(x10p)))
    xp = read(x10,"real_exposure").query("ratio==100 and model=='physical'")
    exposure_keys = ["fold","Batch_ID","tablet_label_id","seed","cap","rule"]
    aa = xp.query("condition=='real_only'").sort_values(exposure_keys)
    bb = xp.query("condition=='full_pseudo'").sort_values(exposure_keys)
    pd.testing.assert_frame_equal(aa[exposure_keys+["exposures"]].reset_index(drop=True),
                                 bb[exposure_keys+["exposures"]].reset_index(drop=True))
    # Fixed steps share the draw schedule; selected steps can have different exposure.
    y = read(x11,"real_exposure").query("rule=='fixed'")
    assert y.groupby(exposure_keys).exposures.nunique().eq(1).all()
    v8 = read(x08,"checkpoints").query("rule=='fixed' and budget==704")
    save("exposures",pd.concat([v8.assign(experiment="X08"),r10.query("rule=='fixed' and cap==704").assign(experiment="X10")],
                              ignore_index=True)[["experiment","fold","condition","seed","updates","real_exposures",
                                                   "pseudo_exposures","pseudo_cumulative_weight"]])
    save("pseudo_manifest_receipts",pd.DataFrame(fold_manifest))
    return p10,p11,t,len(new_boot),len(v)


def recompute(p10,p11,trees):
    a=p10[p10.condition.eq("real_only")].assign(model="physical_real",source="X10")
    b=p11.assign(source=np.where(p11.model.eq("physical"),"X10, reused in X11","X11"))
    tab=pd.concat([a,b,trees.assign(source="v0.2, reused in X11")],ignore_index=True)
    tab["error"]=abs(tab.Target_Hardness-tab.predicted)
    m=[]
    counts=tab[IDENTITY].drop_duplicates().groupby(PAIR).size().rename("measurements")
    for keys,g in tab.groupby(["cap","rule","model","source"]):
        z=g.groupby(PAIR).error.mean()
        worst=z.idxmax()
        assert len(z)==67
        m.append(dict(zip(["cap","rule","model","source"],keys),batch_mae=z.mean(),sample_mae=g.error.mean(),
                      pooled_r2=np.mean([r2_score(q.Target_Hardness,q.predicted) for _,q in g.groupby("seed")]),
                      worst_fold=worst[0],worst_batch=worst[1],worst_absolute_mae=z.max()))
    save("unified_model_metrics",pd.DataFrame(m))
    all_rows = []
    details = []
    draw=np.random.default_rng(20261124).integers(0,67,size=(10000,67))
    comparisons={"H1":("physical","physical_real"),"H2":("physical","random_mean"),
                 **{m:("physical",m) for m in [*RANDOM,"flat_mlp","single_stream"]}}
    for (cap,rule),frame in tab.query("cap>0").groupby(["cap","rule"]):
        wide=frame.groupby(PAIR+["model"]).error.mean().unstack("model")
        wide["random_mean"]=wide[RANDOM].mean(axis=1)
        for name,(left,right) in comparisons.items():
            d=wide[left]-wide[right]
            wr=d.idxmax()
            f=d.groupby("fold").mean()
            low,high=np.quantile(d.to_numpy()[draw].mean(axis=1),[.025,.975])
            all_rows.append(dict(cap=cap,rule=rule,contrast=name,left_mae=wide[left].mean(),right_mae=wide[right].mean(),
                             delta=d.mean(),relative_improvement=-d.mean()/wide[right].mean(),ci_low=low,ci_high=high,
                             improved_folds=f.lt(0).sum(),improved_batches=d.lt(0).sum(),
                             worst_fold=wr[0],worst_batch=wr[1],worst_delta=d.max(),worst_labels=counts[wr]))
            details.append(pd.DataFrame({"left_mae":wide[left],"right_mae":wide[right],"delta":d,
                                         "measurements":counts}).reset_index().assign(cap=cap,rule=rule,contrast=name))
    s=pd.DataFrame(all_rows)
    for label, exp, name in [("H1","X10","pseudo_100"),("H2","X11","H2_mean_random")]:
        old=read(EXPERIMENTS[exp],"contrasts").query("contrast==@name")
        check=s.query("contrast==@label").merge(old,on=["cap","rule"],validate="one_to_one")
        assert len(check)==4
        np.testing.assert_allclose(check[["delta_x","ci_low","ci_high"]],check[["delta_y","ci_l","ci_u"]],atol=1e-12)
    detail=pd.concat(details,ignore_index=True)
    save("paired_summary",s)
    save("paired_by_batch",detail)
    save("paired_by_fold",detail.groupby(["cap","rule","contrast","fold"],as_index=False).agg(delta=("delta","mean")))


def main():
    OUT.mkdir(exist_ok=False)
    checks = validate_archives()
    save("hash_verification",checks)
    assert checks.verified.all(),checks.loc[~checks.verified].to_string(index=False)
    a,b,t,n,checkpoints=activity()
    recompute(a,b,t)
    result={"verified_references":len(checks),"distinct_verified_files":checks.file.nunique(),
            "checked_checkpoint_files":checks.loc[checks.file.str.endswith(".pt"),"file"].nunique(),
            "x10_x11_exact_physical_predictions":n,"x10_reused_checkpoints_verified":checkpoints,
            "trees_exact_prediction_rows":len(t),"report_kind":"read-only replay of saved metrics and hashes"}
    (OUT/"audit_summary.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
