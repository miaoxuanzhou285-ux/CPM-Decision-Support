"""Read source workbooks and frozen identity keys to audit MSD event context."""
from datetime import datetime, time
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from build_dataset_v5 import parse_core_machine_time
import run_stage23_d12 as d12

ROOT=d12.ROOT
RAW=ROOT/"MSOM data external sharing/Contextual quality data"
PRESS=ROOT/"MSOM data external sharing/Machine data/Tablet Press.csv"
PREV=ROOT/"save/analysis/physical_stage3_d13_v1"
OUT=ROOT/"save/analysis/msd_logbook_context_20261203"
LOG=RAW/"Logbook Long Run Days.xlsx"
TABLET=RAW/"RM Tablet Properties and Drum Change.xlsx"
CU=RAW/"RM Content Uniformity.xlsx"
MATERIAL=RAW/"RM Material Properties.xlsx"
STAGES={"B":"Feeding","E":"Blending","H":"Compression","K":"RTD/PAT","M":"Quality"}
SIGNALS=["Compression cycle fill depth_p","Main compression force_p","Pre-compression force_p",
         "Ejection force tablet_p","Filling Shoe M20M13 speed_p","Filling Shoe M20M23 speed_p",
         "Total_Massflow_f","Massflow PD 3_f","Screw RPM PD3_f","VolMode PD3_f",
         "RefAct PD3_f","Massflow Blender 1_b","Massflow Blender 2_b","Blend Potency Blender 1_b",
         "Blend Potency Blender 2_b"]
EXACT={(12,"M5"):("08:13","08:13","text: run start"),(12,"M6"):("08:43","08:43","text: restart"),
       (13,"B5"):("00:24","00:24","text: restart only; pause time unspecified"),
       (16,"B38"):("16:12","16:39","text: interval of refill failures")}


def save(stem,frame):
    frame.to_csv(OUT/(stem+".csv"),index=False,encoding="utf-8-sig",mode="x")


def logbook():
    zh=pd.read_csv(Path(__file__).with_name("msd_logbook_event_notes_zh.tsv"),sep="\t")
    keyed=zh.set_index(["day","cell"])
    rows, slots, sheets, ancillary, cells = [], [], [], [], []
    book=load_workbook(LOG,data_only=True)
    for idx,s in enumerate(book,12):
        token=re.search(r"(\d{2})Jan18",s.title)
        assert token and int(token.group(1))==idx
        day=pd.Timestamp(2018,1,idx)
        merged={s.cell(r.min_row,r.min_col).coordinate:str(r) for r in s.merged_cells.ranges}
        event_slot_count=0
        n_events=0
        date_cells=[]
        for row in s.iter_rows():
            for c in row:
                if c.value is not None:
                    cells.append(dict(sheet=s.title,cell=c.coordinate,row=c.row,value=str(c.value),
                                      type=c.data_type,number_format=c.number_format,merge_range=merged.get(c.coordinate,"")))
                    if isinstance(c.value,datetime):
                        date_cells.append(c.coordinate)
        for r in range(5,s.max_row+1):
            marker=s[f"A{r}"]
            assert isinstance(marker.value,time)
            slot=pd.Timestamp.combine(day.date(),marker.value)
            event_ids=[]
            for col,stage in STAGES.items():
                c=s[f"{col}{r}"]
                if c.value is None or not str(c.value).strip():
                    continue
                note=keyed.loc[(idx,c.coordinate)]
                emb=EXACT.get((idx,c.coordinate))
                start,end=slot,slot+pd.Timedelta(minutes=30)
                precision="30-minute log slot; endpoint conventions analytical"
                if emb:
                    start=pd.Timestamp(f"{day.date()} {emb[0]}")
                    end=pd.Timestamp(f"{day.date()} {emb[1]}")
                    precision=emb[2]
                event_id=f"Jan{idx}-{c.coordinate}"
                event_ids.append(event_id)
                rows.append(dict(event_id=event_id,date=str(day.date()),slot=slot,log_time_cell=marker.coordinate,
                                 embedded_event_start=start if emb else None,embedded_event_end=end if emb else None,
                                 effective_start=start,effective_end=end,time_precision=precision,
                                 sheet=s.title,cell=c.coordinate,merge_range=merged.get(c.coordinate,""),
                                 stage=stage,tags=note.tags,text_en=c.value,explanation_zh=note.chinese))
            n_events+=len(event_ids)
            event_slot_count+=bool(event_ids)
            extra=[]
            for j in range(24,s.max_column+1):
                c=s.cell(r,j)
                if c.value is not None and str(c.value).strip():
                    extra.append(c.coordinate)
                    ancillary.append(dict(sheet=s.title,date=str(day.date()),slot=slot,cell=c.coordinate,
                                          column_caption=str(s.cell(2,j).value or ""),text_en=c.value,
                                          linked_narrative=",".join(event_ids)))
            slots.append(dict(sheet=s.title,slot=slot,time_cell=marker.coordinate,
                              number_format=marker.number_format,narrative_count=len(event_ids),
                              narrative_ids=",".join(event_ids),tag_cells=",".join(extra)))
        sheets.append(dict(sheet=s.title,inferred_date=str(day.date()),template_D1=str(s["D1"].value),
                           date_cells=",".join(date_cells),max_row=s.max_row,max_column=s.max_column,
                           merges=len(merged),slots=s.max_row-4,nonempty_narrative_slots=event_slot_count,
                           narrative_cells=n_events,blank_narrative_slots=s.max_row-4-event_slot_count,
                           start_header=str(s["B3"].value),end_header=str(s["H3"].value)))
    assert len(rows)==len(zh)
    for name,content in [("standardized_events",rows),("raw_workbook_cells",cells),
                         ("logbook_structure",sheets),("logbook_slots",slots),("logbook_tag_cells",ancillary)]:
        save(name,pd.DataFrame(content))
    return pd.DataFrame(rows)


def quality(machine):
    sh=load_workbook(TABLET,data_only=True)["Tablet properties"]
    su=load_workbook(CU,data_only=True)["Content Uniformity"]
    raw=[dict(original_row=r,entered_time=sh.cell(r,1).value,hardness_kp=sh.cell(r,6).value)
         for r in range(3,sh.max_row+1) if isinstance(sh.cell(r,1).value,datetime) and sh.cell(r,6).value is not None]
    labels=pd.DataFrame(raw).assign(tablet_label_id=np.arange(len(raw)))
    cu=pd.DataFrame([dict(cu_label_id=i,cu_row=r,cu_time=su.cell(r,1).value,cu_sample=su.cell(r,2).value)
                     for i,r in enumerate(range(3,su.max_row+1))])
    assert len(labels)==460 and len(cu)==216
    roles=pd.read_csv(d12.r2.OUT/"fold_roles.csv",parse_dates=["Entered_Time","T","tau"]).query("role=='test'")
    all_labels=pd.read_csv(d12.r2.SOURCE/"cohort_audit.csv",parse_dates=["Entered_Time"])[
        ["tablet_label_id","Entered_Time","Target_Hardness","status"]]
    check=labels.merge(all_labels,on="tablet_label_id",validate="one_to_one")
    assert check.entered_time.eq(check.Entered_Time).all() and np.allclose(check.hardness_kp,check.Target_Hardness)
    pairs=pd.read_csv(ROOT/"dataset_v5_60s/tablet_cu_one_to_one_pairs.csv").merge(cu,on="cu_label_id",validate="one_to_one")
    labeled=labels.merge(pairs,on="tablet_label_id",how="left",validate="one_to_one")
    labeled["entered_minus_paired_cu_min"]=(labeled.entered_time-labeled.cu_time).dt.total_seconds()/60
    slot=labeled.entered_time.dt.floor("min")
    timestamps=machine.set_index("TimeStamp")
    for offset in (0,-1,-2):
        results=timestamps.reindex(slot+pd.Timedelta(minutes=offset))
        labeled[f"fill_mm_offset_{offset}"]=results[SIGNALS[0]].to_numpy()
        labeled[f"press_kN_offset_{offset}"]=results[SIGNALS[1]].to_numpy()
        labeled[f"band_offset_{offset}"]=results["band"].to_numpy()
    cu_state=timestamps.reindex(labeled.cu_time.dt.floor("min"))
    labeled["paired_cu_fill_mm"]=cu_state[SIGNALS[0]].to_numpy()
    labeled["paired_cu_band"]=cu_state.band.to_numpy()
    labeled=labeled.merge(all_labels[["tablet_label_id","status"]],on="tablet_label_id",
                          validate="one_to_one").merge(roles[["tablet_label_id","fold","Batch_ID","T","tau"]],
                          on="tablet_label_id",how="left",validate="one_to_one")
    save("hardness_timestamp_audit",labeled)
    return labeled


def interval_context(events,point,radius=60):
    diff=(events.slot-point).dt.total_seconds()/60
    embedded=(events.embedded_event_start.notna()&
              events.effective_start.le(point+pd.Timedelta(minutes=radius))&
              events.effective_end.ge(point-pd.Timedelta(minutes=radius)))
    return events.loc[diff.abs().le(radius)|embedded].assign(signed_slot_offset_min=diff.loc[diff.abs().le(radius)|embedded])


def machines():
    m=pd.read_csv(d12.r2.MACHINE,usecols=["row_idx","TimeStamp","Batch_ID",*SIGNALS],parse_dates=["TimeStamp"])
    pressfields=[x[:-2] for x in SIGNALS[:6]]
    raw=pd.read_csv(PRESS,usecols=["TimeStamp",*pressfields],low_memory=False)
    raw["minute"]=parse_core_machine_time(raw.TimeStamp).dt.floor("min")
    raw["source_line"]=np.arange(2,len(raw)+2)
    parsed=raw.dropna(subset=["minute"]).copy()
    for col in pressfields:
        parsed[col]=pd.to_numeric(parsed[col],errors="coerce")
    grouped=parsed.groupby("minute")
    grid=grouped[pressfields].mean()
    check=m.set_index("TimeStamp")[SIGNALS[:6]].join(grid)
    for processed,original in zip(SIGNALS[:6],pressfields):
        mask=check[processed].notna()&check[original].notna()
        assert np.allclose(check.loc[mask,processed],check.loc[mask,original],rtol=0,atol=1e-10)
    props=grouped.source_line.agg(raw_count="size",raw_first_line="min",raw_last_line="max")
    m=m.join(props,on="TimeStamp")
    m["active"]=m[SIGNALS[1]].gt(5)&m[SIGNALS[0]].gt(1)
    m["band"]=np.select([m[SIGNALS[0]].isna(),m[SIGNALS[0]].lt(5)],["missing","low"],default="high")
    return m, parsed


def event_mapping(e,m,labels):
    is_low=m.band.eq("low")
    runs=m.assign(interval=(is_low.ne(is_low.shift())|m.TimeStamp.diff().ne(pd.Timedelta(minutes=1))).cumsum())
    low=[]
    for i,(_,p) in enumerate(runs[is_low].groupby("interval"),1):
        a=p.TimeStamp.iloc[0]
        b=p.TimeStamp.iloc[-1]+pd.Timedelta(minutes=1)
        entries=labels[labels.entered_time.between(a,b,inclusive="left")]
        low.append(dict(low_interval=i,start=a,end_exclusive=b,minutes=len(p),
                        batches=",".join(map(str,p.Batch_ID.unique())),
                        n_entered=len(entries),n_d12=int(entries.status.eq("included").sum()),
                        n_cu_clock_pairs=int(entries.cu_time.notna().sum()),
                        start_log_ids=";".join(interval_context(e,a,60).event_id),
                        end_log_ids=";".join(interval_context(e,b,60).event_id)))
    low=pd.DataFrame(low)
    save("low_fill_intervals",low)
    trans=pd.read_csv(PREV/"minute_cross_level_transitions.csv",parse_dates=["TimeStamp"])
    assert len(trans)==6 and len(low)==3 and low.minutes.sum()==900
    details=[]
    match=[]
    for i,t in enumerate(trans.itertuples(),1):
        found=interval_context(e,t.TimeStamp)
        match.append(dict(transition=i,time=t.TimeStamp,new_band=t.band,Batch_ID=t.Batch_ID,change_mm=t.change_mm,
                          same_batch=t.same_batch,narrative_within_30=";".join(interval_context(e,t.TimeStamp,30).event_id),
                          narrative_within_60=";".join(found.event_id)))
        details.append(found.assign(transition=i,machine_time=t.TimeStamp))
    save("fill_transitions",pd.DataFrame(match))
    save("fill_transition_log_links",pd.concat(details,ignore_index=True))
    return trans,low


def cases(events,m,labels,trans,low):
    paths=[]
    points=[]
    affected=pd.read_csv(PREV/"high_movement_cases.csv",parse_dates=["T"])
    near=pd.read_csv(PREV/"high_movement_neighbors.csv")
    counts=near.groupby("query_id").neighbor_fill_band.agg(high_neighbors=lambda a:a.eq("high").sum())
    q=affected.merge(labels.drop(columns=["T","tau","fold","Batch_ID"]),on="tablet_label_id",validate="one_to_one")
    q=q.merge(counts,left_on="tablet_label_id",right_index=True,validate="one_to_one")
    assert len(q)==23 and q.robust_move_mm.gt(.5).sum()==14
    q["low_interval"]=0
    for a in low.itertuples():
        q.loc[q["T"].between(a.start,a.end_exclusive,inclusive="left"),"low_interval"]=a.low_interval
    q["persisted_high_movement"]=q.robust_move_mm.gt(.5)
    q["within_30min_log_ids"]=[";".join(interval_context(events,t,30).event_id) for t in q["T"]]
    q["within_60min_log_ids"]=[";".join(interval_context(events,t,60).event_id) for t in q["T"]]
    save("high_movement_case_evidence",q)
    g=[]
    for r in q.itertuples():
        g.append(interval_context(events,r.T).assign(tablet_label_id=r.tablet_label_id,Batch_ID=r.Batch_ID))
    save("high_movement_log_links",pd.concat(g,ignore_index=True))
    for t in trans.itertuples():
        points.append((f"fill_transition_{len(points)+1}",t.TimeStamp,True))
    for cid in (306,416):
        points.append((f"measurement_{cid}",q.loc[q.tablet_label_id.eq(cid),"T"].item(),True))
    points.extend([("batch5_measurement22",labels.loc[labels.tablet_label_id.eq(22),"entered_time"].item(),True),
                   ("batch50_measurement334",labels.loc[labels.tablet_label_id.eq(334),"entered_time"].item(),True)])
    points.extend((f"measurement_{r.tablet_label_id}",r.T,False) for r in q.itertuples() if r.tablet_label_id not in (306,416))
    for name,dt,plot in points:
        section=m[m.TimeStamp.between(dt-pd.Timedelta(minutes=60),dt+pd.Timedelta(minutes=60))].copy()
        assert not section.empty
        section=section.assign(context_id=name,center_time=dt,offset_min=(section.TimeStamp-dt).dt.total_seconds()/60)
        paths.append(section)
        if plot:
            make_plot(name,dt,section,interval_context(events,dt),labels)
    save("all_case_signal_context_60min",pd.concat(paths,ignore_index=True))
    focal=m[m.Batch_ID.isin([5,50])]
    summary=focal.groupby("Batch_ID").agg(start=("TimeStamp","min"),last=("TimeStamp","max"),minutes=("active","size"),
                                        active_minutes=("active","sum"),low_minutes=("band",lambda x:x.eq("low").sum()))
    save("failure_batches_context",summary.reset_index())
    return q


def make_plot(name,dt,p,e,labels):
    fig, ax=plt.subplots(4,1,sharex=True,figsize=(10,8))
    panes=[([SIGNALS[0]],["Fill"],"Fill (mm)"),
           (SIGNALS[1:4],["Main compression","Pre-compression","Ejection"],"Force (kN)"),
           (SIGNALS[4:6],["M20M13","M20M23"],"Shoe (rpm)"),
           ([SIGNALS[6],SIGNALS[7],SIGNALS[11],SIGNALS[12]],
            ["Feeder total","PD3","Blender 1","Blender 2"],"Flow (kg/h)")]
    for axis,(cols,names,unit) in zip(ax,panes):
        for col,caption in zip(cols,names):
            axis.plot(p.TimeStamp,p[col],lw=1.25,label=caption)
        axis.set_ylabel(unit)
        axis.legend(loc="upper right",ncol=len(cols),fontsize=8,frameon=True)
        axis.axvspan(dt-pd.Timedelta(minutes=30),dt+pd.Timedelta(minutes=30),color="#94abc0",alpha=.12)
        axis.axvline(dt,color="#232323",lw=1)
        for t in e.slot.unique():
            axis.axvline(t,color="#974411",lw=.8,ls=":",alpha=.65)
    entered=labels.loc[labels.entered_time.between(p.TimeStamp.min(),p.TimeStamp.max()),"entered_time"]
    ax[0].plot(entered,[.06]*len(entered),"|",color="#684477",ms=7,transform=ax[0].get_xaxis_transform())
    ax[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax[-1].set_xlabel("Machine clock  |  dotted: log slot  |  purple ticks: hardness entry")
    fig.suptitle(name.replace("_"," ")+"   "+str(dt))
    fig.tight_layout()
    fig.savefig(OUT/"figures"/(name+".png"),dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True,exist_ok=False)
    (OUT/"figures").mkdir()
    d12.read_verified(PREV,"reachability_audit.json")
    d12.read_verified(PREV,"pretruth.json")
    e=logbook()
    m,p=machines()
    labels=quality(m)
    t,l=event_mapping(e,m,labels)
    h=cases(e,m,labels,t,l)
    src=[LOG,TABLET,CU,MATERIAL,PRESS,d12.r2.MACHINE,d12.r2.OUT/"fold_roles.csv",
         PREV/"reachability_audit.json",PREV/"pretruth.json",Path(__file__),
         Path(__file__).with_name("msd_logbook_event_notes_zh.tsv")]
    d12.r2.save_json(OUT/"complete.json",dict(sheets=6,events=len(e),labels=len(labels),case_count=len(h),
       source_hashes=d12.files_under(ROOT.parent,src),
       files=d12.files_under(OUT,(x for x in OUT.rglob("*") if x.is_file()))))


if __name__=="__main__":
    main()
