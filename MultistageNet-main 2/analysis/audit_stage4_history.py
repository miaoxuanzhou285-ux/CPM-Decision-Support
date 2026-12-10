"""Read-only joins and summaries of the frozen Stage IV qualification artifacts."""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"dataset_v5_60s"
BASE = ROOT/"save/analysis"
OUT = BASE/"stage4_history_audit_20261204"
A = "dataset_v5_60s_stage3_inverse_rationalization_formal"
B = "dataset_v5_60s_fill_change_event_io_formal"
SOURCE_A = "dataset_v5_60s_final_candidate_stage3_source"
SOURCE_B = "dataset_v5_60s_fill_change_event_formal"
FILL = "Compression cycle fill depth_p"
FORCE = "Main compression force_p"
SHOE = "Filling Shoe M20M13 speed_p"
HIST_ROLES = BASE/"exp03p_entered_floor_v1_r2/fold_roles.csv"
LOG = BASE/"msd_logbook_context_20261203"
COHORT = BASE/"press_strata_d12_d13_20261203/cohort_strata.csv"
INPUTS = set()


def read(path, **options):
    INPUTS.add(path)
    return pd.read_csv(path, low_memory=False, **options)


def dump(name, frame):
    frame.to_csv(OUT/(name+".csv"), index=False, mode="x", encoding="utf-8-sig")


def replay_a(machine, current):
    raw = read(DATA/"hardness_anchor_matched_cu.csv", parse_dates=["Matched_Machine_Time","Entered_Time"])
    raw = raw[raw.machine_match_ok & raw[["Batch_ID","Target_Hardness","row_idx","tablet_label_id"]].notna().all(axis=1)]
    valid = []
    for i in raw.itertuples():
        window = machine.loc[int(i.row_idx)-15:int(i.row_idx)-1]
        valid.append(len(window)==15 and window.Batch_ID.eq(i.Batch_ID).all())
    anchors = raw.loc[valid].reset_index(drop=True).rename_axis("sample_id").reset_index()
    assert len(anchors)==185 and anchors.Batch_ID.nunique()==61
    keys = ["sample_id","Batch_ID"]
    c = read(BASE/(SOURCE_A+"_stage3_handoff_candidates.csv")).query("grid=='q5'")
    obs = c.query("candidate_source=='observed' and split=='test'").copy()
    d = read(BASE/(A+"_test_record_details.csv")).query("grid=='q5' and gate=='base_support'")
    rec = obs.merge(d[["seed","fold",*keys,"regret","rank","n_candidates"]], on=["seed","fold",*keys],how="left",
                    validate="one_to_one")
    assert len(rec)==555 and rec.regret.notna().sum()==395
    rec["usable"] = rec.regret.notna()
    anchors = anchors[["sample_id","tablet_label_id","Batch_ID","row_idx","Entered_Time","Matched_Machine_Time","Target_Hardness"]].copy()
    anchors["old_event_time"] = machine.loc[anchors.row_idx-1,"TimeStamp"].to_numpy()
    anchors["old_prev_time"] = machine.loc[anchors.row_idx-2,"TimeStamp"].to_numpy()
    for name,k in (("obs",1),("prev",2)):
        lookup = machine.loc[anchors.row_idx-k]
        anchors["old_fill_"+name] = lookup[FILL].to_numpy()
        anchors["old_force_"+name] = lookup[FORCE].to_numpy()
        anchors["old_active_"+name] = lookup.active.to_numpy()
    by = rec.groupby(keys).agg(test_fold=("fold","first"),seed_records=("seed","size"),usable_seed_records=("usable","sum")).reset_index()
    anchors = anchors.merge(by,on=keys,validate="one_to_one")
    test = current.query("role=='test'")[["tablet_label_id","Batch_ID","T","tau","fold"]].rename(
        columns={"Batch_ID":"d12_batch","fold":"d12_fold","T":"d12_T","tau":"d12_tau"})
    anchors = anchors.merge(test,on="tablet_label_id",how="left",validate="one_to_one")
    anchors["d12_same_batch"] = anchors.Batch_ID.eq(anchors.d12_batch)
    anchors["d12_same_action_minute"] = anchors.d12_same_batch & anchors.old_event_time.eq(anchors.d12_tau)
    anchors["old_minus_d12_anchor_min"] = (anchors.Matched_Machine_Time-anchors.d12_T).dt.total_seconds()/60
    rec = rec.merge(anchors,on=keys,validate="many_to_one")
    np.testing.assert_allclose(rec.observed_fill_depth_proxy,rec.old_fill_obs,atol=1e-10)
    np.testing.assert_allclose(rec.previous_fill_depth_tminus120,rec.old_fill_prev,atol=1e-10)
    np.testing.assert_allclose(rec.observed_fill_depth_proxy,rec.candidate_fill_depth_proxy,atol=1e-10)
    dump("absolute_identities",anchors)
    dump("absolute_test_records",rec)
    usable = read(BASE/(A+"_usable_candidates.csv")).query("grid=='q5' and gate=='base_support'")
    pred = read(BASE/(SOURCE_A+"_predictions.csv")).query("split=='test'")
    return anchors,rec,usable,pred


def replay_b(machine, current, strata):
    source = read(BASE/(SOURCE_B+"_candidates.csv"), parse_dates=["event_time"]).query("spec=='clean_0p05'")
    key = ["seed","fold","split","decision_id","Batch_ID","decision_type"]
    assert not source.duplicated(key+["candidate_delta"]).any()
    obs = source.query("candidate_source=='observed'").copy()
    supported = source[source.base_support_pass].copy()
    count = supported.groupby(key).size().rename("eligible_candidates")
    obs = obs.merge(count,on=key,how="left",validate="one_to_one").fillna({"eligible_candidates":0})
    obs["usable"] = obs.base_support_pass & obs.eligible_candidates.ge(2)
    d = read(BASE/(B+"_details.csv")).query("spec=='clean_0p05' and subset=='all'").assign(split="test")
    rec = obs.merge(d[key+["regret","rank","n_candidates"]],on=key,how="left",validate="one_to_one")
    assert rec.query("split=='test'").usable.eq(rec.query("split=='test'").regret.notna()).all()
    ids = (rec[["decision_id","Batch_ID","decision_type","event_time","previous_fill","observed_fill","observed_delta"]]
           .drop_duplicates().sort_values("event_time"))
    assert ids.decision_id.is_unique
    assert not ids.duplicated(["Batch_ID","event_time"]).any()
    signal = machine.reset_index().rename(columns={"TimeStamp":"event_time"})
    signal["previous_time"] = signal.event_time.shift()
    for field in (FILL, FORCE, SHOE, "active"):
        signal[field+"_prev"] = signal[field].shift()
    ids = ids.merge(signal,on=["event_time","Batch_ID"],validate="one_to_one")
    for got,want in (("previous_fill",FILL+"_prev"),("observed_fill",FILL)):
        np.testing.assert_allclose(ids[got],ids[want],atol=1e-10)
    assert ids.event_time.sub(ids.previous_time).eq(pd.Timedelta(minutes=1)).all()
    assert ids.active.all() and ids.active_prev.all()
    ids["low_fill"] = ids.observed_fill.lt(5) | ids.previous_fill.lt(5)
    ids["cross_band"] = ids.observed_fill.lt(5).ne(ids.previous_fill.lt(5))
    is_test = rec.split.eq("test")
    avail = rec[is_test].groupby("decision_id").agg(test_seed_records=("seed","size"),usable_seed_records=("usable","sum"))
    ids = ids.merge(avail,on="decision_id",how="left",validate="one_to_one")
    current_test = current.query("role=='test'")
    d12eval = current_test[["tablet_label_id","Batch_ID","tau","fold"]].rename(columns={"tau":"event_time","fold":"d12_fold"})
    assert not d12eval.duplicated(["Batch_ID","event_time"]).any()
    d12eval = d12eval.merge(strata[["tablet_label_id","active_prev","regime_anchor"]],on="tablet_label_id",validate="one_to_one")
    ids = ids.merge(d12eval,on=["Batch_ID","event_time"],how="left",validate="one_to_one")
    times = read(DATA/"hardness_anchor_entered_shifted.csv",usecols=["Entered_Time","Anchor_Type"])
    clocks = np.sort(pd.to_datetime(times.Entered_Time.dropna().drop_duplicates()).to_numpy())
    idx = np.searchsorted(clocks,ids.event_time.to_numpy(),side="left")
    ids["previous_entered_time"] = pd.to_datetime([clocks[j-1] if j else np.datetime64("NaT","ns") for j in idx])
    ids["previous_entered_min"] = (ids.event_time-ids.previous_entered_time).dt.total_seconds()/60
    log = read(LOG/"standardized_events.csv",parse_dates=["effective_start","effective_end"])
    matches = []
    for row in ids.itertuples():
        t = row.event_time
        nearby = log[(log.effective_start<=t+pd.Timedelta("30min")) & (log.effective_end>=t-pd.Timedelta("30min"))]
        for e in nearby.itertuples():
            matches.append(dict(decision_id=row.decision_id,event_time=t,Batch_ID=row.Batch_ID,decision_type=row.decision_type,
                                event_id=e.event_id,slot_start=e.effective_start,slot_end=e.effective_end,
                                stage=e.stage,tags=e.tags,cell=e.cell,text_en=e.text_en))
    ids["has_log_context_30"] = ids.decision_id.isin([link["decision_id"] for link in matches])
    dump("event_identities",ids)
    dump("event_log_context",pd.DataFrame(matches))
    rec = rec.merge(ids[["decision_id","low_fill","cross_band","tablet_label_id","has_log_context_30","previous_entered_min"]],
                    on="decision_id",validate="many_to_one")
    dump("event_records",rec)
    role = current[["fold","role","Batch_ID"]].drop_duplicates()
    events = ids[(ids.decision_type=="change") & ids.usable_seed_records.gt(0)]
    tally = (role.merge(events[["decision_id","Batch_ID"]],on="Batch_ID",how="inner")
             .groupby(["fold","role"]).agg(change_events=("decision_id","size"),batches=("Batch_ID","nunique")).reset_index())
    dump("event_capacity_current_roles",tally)
    return ids,rec,supported


def diagnostics(source, id_col, action_col):
    groups = ["seed","fold","split",id_col,"Batch_ID"]
    return (source.groupby(groups).agg(
        n_actions=(action_col,"size"),action_range=(action_col,lambda x:x.max()-x.min()),
        ensemble_range=("ensemble_prediction",lambda x:x.max()-x.min()),
        student_range=("action_stage_prediction",lambda x:x.max()-x.min()),
        hgb_range=("hgb_prediction",lambda x:x.max()-x.min()),rf_range=("rf_prediction",lambda x:x.max()-x.min()),
        observed_n=("candidate_source",lambda x:x.eq("observed").sum())).reset_index())


def summarize(a,ar,ac,p,ids,br,bc):
    source_a = diagnostics(ac,"sample_id","candidate_fill_depth_proxy")
    source_b = diagnostics(bc,"decision_id","candidate_delta")
    error = (p.groupby(["seed","fold","sample_id","Batch_ID"]).agg(old_mean_abs_error_kp=("abs_error","mean"),
             actual_dev=("y_deviation","first"),mean_prediction=("prediction","mean")).reset_index())
    error["ensemble_abs_error_kp"] = abs(error.actual_dev-error.mean_prediction)
    ad = ar.merge(source_a,on=["seed","fold","split","sample_id","Batch_ID"],how="left",validate="one_to_one")
    ad = ad.merge(error,on=["seed","fold","sample_id","Batch_ID"],validate="one_to_one")
    bd = br.merge(source_b,on=["seed","fold","split","decision_id","Batch_ID"],how="left",validate="one_to_one")
    for label,g in (("absolute",ad),("event",bd)):
        test = g[g.usable & g.split.eq("test")].copy()
        test["top2"] = test["rank"].le(2)
        test["near_constant_student"] = test.student_range.le(.01)
        test["near_constant_ensemble"] = test.ensemble_range.le(.01)
        group = ["seed","fold","Batch_ID"]
        if label=="event":
            group += ["decision_type"]
        rows = test.groupby(group).agg(n=("regret","size"),regret=("regret","mean"),top2=("top2","mean"),
                                       near_constant_student=("near_constant_student","sum"),
                                       near_constant_ensemble=("near_constant_ensemble","sum"),
                                       student_span_median=("student_range","median"),
                                       ensemble_span_median=("ensemble_range","median")).reset_index()
        dump(label+"_per_seed_batch",rows)
        dump(label+"_supported_response",test)
    for label,table in (("absolute",read(BASE/(A+"_fold_metrics.csv")).query("grid=='q5' and gate=='base_support'")),
                        ("event", read(BASE/(B+"_fold_metrics.csv")).query("spec=='clean_0p05'"))):
        spec = ["fold","method"] if label=="absolute" else ["fold","subset","method"]
        out = table.groupby(spec)[["mean_regret","top2_rate"]].mean().reset_index()
        dump(label+"_fold_means",out)
    abs_seen = ar.groupby("sample_id").usable.sum()
    bv = br.query("split=='test' and usable")
    unique = ids[ids.usable_seed_records.gt(0)]
    change = unique.query("decision_type=='change'")
    hold = unique.query("decision_type=='hold'")
    print("A", len(a), len(ar), ar.usable.sum(), abs_seen.value_counts().sort_index().to_dict(),
          "usable batches", a.loc[a.usable_seed_records.gt(0),"Batch_ID"].nunique(),
          "ID overlap", a.d12_T.notna().sum(), "same batch", a.d12_same_batch.sum(), "same clock", a.d12_same_action_minute.sum())
    print("A offset",a.old_minus_d12_anchor_min.value_counts().sort_index().to_dict(),
          "activity",a.old_active_prev.sum(),a.old_active_obs.sum())
    print("B before support",len(ids),ids.decision_type.value_counts().to_dict(),ids.Batch_ID.nunique())
    print("B after support seed rows",bv.decision_type.value_counts().to_dict(),
          "unique",len(unique),len(change),len(hold),
          "batches",unique.Batch_ID.nunique(),change.Batch_ID.nunique(),hold.Batch_ID.nunique())
    print("B change signs",change.observed_delta.gt(0).sum(),change.observed_delta.lt(0).sum(),
          "exact tau",unique.tablet_label_id.notna().sum(),change.tablet_label_id.notna().sum(),
          "log30",change.has_log_context_30.sum(), "prior entered <=5",change.previous_entered_min.le(5).sum())
    print("B old vs latest roles",change.Batch_ID.isin(set(ar.Batch_ID)).sum())


def main():
    machine = read(DATA/"machine_60s_no_rtd.csv",usecols=["row_idx","TimeStamp","Batch_ID",FILL,FORCE,SHOE],
                   parse_dates=["TimeStamp"]).sort_values("row_idx").set_index("row_idx")
    machine["active"] = machine[FORCE].gt(5) & machine[FILL].gt(1) & machine[SHOE].gt(0)
    current = read(HIST_ROLES,parse_dates=["T","tau"])
    strata = read(COHORT)
    OUT.mkdir(exist_ok=False)
    ar = replay_a(machine,current)
    br = replay_b(machine,current,strata)
    summarize(*ar,*br)
    def hash_of(path):
        with path.open("rb") as handle:
            return hashlib.file_digest(handle,"sha256").hexdigest()
    manifest={"source_sha256":{str(p.relative_to(ROOT)):hash_of(p) for p in sorted(INPUTS)},
              "derived_sha256":{p.name:hash_of(p) for p in sorted(OUT.glob("*.csv"))},
              "audit_code_sha256":hash_of(Path(__file__)),
              "scope":"read-only joins and frozen metric summaries; no model, IO or calibration fitting"}
    (OUT/"audit_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()
