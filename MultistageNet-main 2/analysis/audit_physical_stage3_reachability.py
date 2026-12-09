"""Read-only reachability audit of the frozen candidate policies and raw Press log."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import run_physical_stage3_d13 as run
import run_stage23_d12 as d12
from build_dataset_v5 import parse_core_machine_time

RAW = d12.ROOT/"MSOM data external sharing/Machine data/Tablet Press.csv"
FIELDS = ["Compression cycle fill depth","Main compression force","Pre-compression force",
          "Ejection force tablet","Filling Shoe M20M13 speed","Filling Shoe M20M23 speed"]


def band(values):
    # Diagnostic partition in the observed gap. Never used to filter or rank candidates.
    return np.select([values.isna(),values.lt(5)],["missing","low"],default="high")


def main():
    d12.read_verified(run.OUT,"evaluated.json")
    roles, only_state = d12.inputs()
    stage12=pd.read_csv(run.D13/"full_replay/candidate_predictions_blind.csv").query("role=='test'").copy()
    choices=run.read("choices_blind")
    primary=choices.query("model=='physical_bootstrap' and scale=='U1' and aggregation=='batch_max' and alpha==.1")
    high=primary[primary.d13_high_movement].copy()
    assert len(high)==23 and high.available.all() and high.nominal_move_mm.gt(.5).all()
    cohort=roles.query("role=='test'").copy()
    metadata=cohort[["fold","tablet_label_id","Batch_ID","row_idx","T","tau","Entered_Time"]]
    machines=pd.read_csv(d12.r2.MACHINE,usecols=["row_idx","TimeStamp","Batch_ID",*[x+"_p" for x in FIELDS]],
                         parse_dates=["TimeStamp"]).sort_values("row_idx").set_index("row_idx")
    assert machines.index.is_unique
    raw=pd.read_csv(RAW,usecols=["TimeStamp",*FIELDS],low_memory=False)
    raw_count=len(raw)
    raw.insert(0,"source_line",np.arange(2,len(raw)+2))
    raw["minute"]=parse_core_machine_time(raw.TimeStamp).dt.floor("min")
    skipped=raw[raw.minute.isna()].copy()
    run.save("press_unparsed_timestamp_rows",skipped)
    raw=raw[raw.minute.notna()].copy()
    for field in FIELDS:
        raw[field]=pd.to_numeric(raw[field],errors="coerce")
    raw["active"]=raw[FIELDS[1]].gt(5)&raw[FIELDS[0]].gt(1)
    raw["shoe_on"]=raw[FIELDS[4]].gt(0)
    raw["band"]=band(raw[FIELDS[0]])
    raw_stats=raw.groupby("minute").agg(raw_count=("source_line","size"),first_raw_line=("source_line","min"),
                                      last_raw_line=("source_line","max"),active_share=("active","mean"),
                                      shoe_on_share=("shoe_on","mean"))
    rg=raw.groupby("minute")[FIELDS]
    for stat,tab in [("mean",rg.mean()),("min",rg.min()),("max",rg.max())]:
        raw_stats=raw_stats.join(tab.add_suffix("_raw_"+stat))
    m=machines.reset_index()
    m=m.merge(raw_stats.reset_index().rename(columns={"minute":"TimeStamp"}),on="TimeStamp",how="left",validate="one_to_one")
    m["active_minute"]=m[FIELDS[1]+"_p"].gt(5)&m[FIELDS[0]+"_p"].gt(1)
    m["shoe_on"]=m[FIELDS[4]+"_p"].gt(0)
    m["band"]=band(m[FIELDS[0]+"_p"])
    matched=m[FIELDS[0]+"_p"].notna()&m[FIELDS[0]+"_raw_mean"].notna()
    assert np.allclose(m.loc[matched,FIELDS[0]+"_p"],m.loc[matched,FIELDS[0]+"_raw_mean"],rtol=0,atol=1e-10)
    for name,data,col in [("raw",raw,FIELDS[0]),("minute",m,FIELDS[0]+"_p")]:
        base=data.groupby("band").agg(n=(col,"size"),minimum=(col,"min"),maximum=(col,"max"))
        base["active"]=data.groupby("band")["active" if name=="raw" else "active_minute"].sum()
        base["shoe_on"]=data.groupby("band").shoe_on.sum()
        run.save("press_regimes_"+name,base.reset_index())
    steps=m[FIELDS[0]+"_p"].diff()
    consecutive=m.TimeStamp.diff().eq(pd.Timedelta(minutes=1))
    same=m.Batch_ID.eq(m.Batch_ID.shift())
    eligible=consecutive&same&m.active_minute&m.active_minute.shift(fill_value=False)
    trans=m.loc[consecutive&m.band.ne(m.band.shift())&m.band.ne("missing")&m.band.shift().isin(["low","high"])].copy()
    trans["change_mm"]=steps.loc[trans.index]
    trans["same_batch"]=same.loc[trans.index]
    run.save("minute_cross_level_transitions",trans)
    h=high.merge(metadata,on=["fold","tablet_label_id","Batch_ID"],validate="one_to_one")
    windows=[]
    for item in h.itertuples():
        window=m[m.row_idx.between(item.row_idx-15,item.row_idx+1)].copy()
        window["offset_min"]=window.row_idx-item.row_idx
        windows.append(window.assign(tablet_label_id=item.tablet_label_id,fold=item.fold,anchor_batch=item.Batch_ID))
    w=pd.concat(windows,ignore_index=True)
    run.save("high_movement_press_windows",w)
    raw_subset=raw[raw.minute.isin(w.TimeStamp.unique())]
    run.save("high_movement_original_press_rows",raw_subset)
    audit=h.copy()
    for t,offset in [("previous",-2),("observed",-1)]:
        p=w[w.offset_min.eq(offset)][["tablet_label_id","band","active_minute","shoe_on","raw_count",
                                    *[x+"_p" for x in FIELDS]]]
        audit=audit.merge(p.add_prefix(t+"_"),left_on="tablet_label_id",right_on=t+"_tablet_label_id",validate="one_to_one")
    run.save("high_movement_cases",audit)
    neighbor_tables=[]
    for fold,cases in h.groupby("fold"):
        full=d12.ordered(roles,fold)
        prep=joblib.load(d12.DEFAULT/f"fold_{fold}"/"preprocessing.joblib")
        z,_,prev,obs,_=d12.design(full,only_state,prep=prep)
        index=pd.Series(np.arange(len(full)),index=full.tablet_label_id)
        fit=full[full.role.eq("fit")]
        for item in cases.itertuples():
            pool=stage12[stage12.tablet_label_id.eq(item.tablet_label_id)]
            hist=pool[pool.candidate_id.eq(0)].iloc[0]
            keys=[int(k) for k in hist.neighbor_ids.split(",")]
            neighbors=fit.set_index("tablet_label_id").loc[keys].reset_index()
            j=index.loc[neighbors.tablet_label_id].to_numpy()
            i=index.loc[item.tablet_label_id]
            distance=np.linalg.norm(z[j]-z[i],axis=1)/np.sqrt(z.shape[1])
            query_window=only_state.loc[item.row_idx-14:item.row_idx-2,d12.r2.BLENDER]
            query_feeder=only_state.loc[item.row_idx-15:item.row_idx-3,d12.r2.FEEDER]
            vals={}
            for col in [*d12.r2.FEEDER,*d12.r2.BLENDER]:
                qwin=query_feeder if col in d12.r2.FEEDER else query_window
                lag=3 if col in d12.r2.FEEDER else 2
                vals["query_"+col+"_mean"]=qwin[col].mean()
                vals["neighbor_"+col+"_mean"]=[
                    only_state.loc[r-lag-12:r-lag,col].mean() for r in neighbors.row_idx]
            neighbor_tables.append(neighbors[["tablet_label_id","Batch_ID","row_idx","T"]].assign(
                query_id=item.tablet_label_id,query_batch=item.Batch_ID,fold=fold,nn_rank=np.arange(1,31),
                state_distance=distance,neighbor_a_obs_mm=obs[j],neighbor_fill_band=band(pd.Series(obs[j])).tolist(),
                neighbor_press_force=machines.loc[neighbors.row_idx-1,FIELDS[1]+"_p"].to_numpy(),
                neighbor_press_shoe=machines.loc[neighbors.row_idx-1,FIELDS[4]+"_p"].to_numpy(),**vals))
    run.save("high_movement_neighbors",pd.concat(neighbor_tables,ignore_index=True))
    extremes=stage12[stage12.tablet_label_id.isin(h.tablet_label_id)]
    run.save("high_movement_candidate_distances",extremes)
    run.save("press_activity_pairs",m.loc[eligible,["TimeStamp","Batch_ID",FIELDS[0]+"_p"]].assign(abs_change_mm=steps[eligible].abs().to_numpy()))
    files=[run.OUT/(n+".csv") for n in ("press_regimes_raw","press_regimes_minute","minute_cross_level_transitions",
           "high_movement_press_windows","high_movement_original_press_rows","high_movement_cases",
           "high_movement_neighbors","high_movement_candidate_distances","press_activity_pairs","press_unparsed_timestamp_rows")]
    d12.r2.save_json(run.OUT/"reachability_audit.json",dict(
        files=run.signed(files),raw_source_sha256=d12.r2.digest(RAW),raw_count=raw_count,
        unparsed_timestamp_rows=len(skipped),minute_fill_checked=int(matched.sum()),
        active_pair_count=int(eligible.sum()),historical_abs_step_quantiles={
            str(q):float(steps[eligible].abs().quantile(q)) for q in (.5,.95,.99)},cross_level_transition_count=len(trans),
        high_movement_states=len(h),high_movement_batches=int(h.Batch_ID.nunique())))


if __name__=="__main__":
    main()
