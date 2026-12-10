"""Check highlighted control notes using machine windows, without identifying cause from proximity."""
import pandas as pd
import numpy as np

import audit_msd_logbook_context as audit


def main():
    audit.d12.read_verified(audit.OUT,"complete.json")
    events=pd.read_csv(audit.OUT/"standardized_events.csv",parse_dates=[
        "slot","embedded_event_start","embedded_event_end","effective_start","effective_end"])
    labels=pd.read_csv(audit.OUT/"hardness_timestamp_audit.csv",parse_dates=["entered_time"])
    m,raw=audit.machines()
    point_list=[
        ("control_jan12_hardness_compensation",pd.Timestamp("2018-01-12 15:00")),
        ("control_jan14_throughput_press_speed",pd.Timestamp("2018-01-14 08:00")),
        ("control_jan16_press_door_sensor",pd.Timestamp("2018-01-16 00:30")),
        ("control_jan16_compensator_setpoint",pd.Timestamp("2018-01-16 09:00"))]
    transitions=pd.read_csv(audit.OUT/"fill_transitions.csv",parse_dates=["time"])
    point_list.extend((f"fill_transition_{r.transition}",r.time) for r in transitions.itertuples())
    windows,summaries=[],[]
    for name,point in point_list:
        window=m[m.TimeStamp.between(point-pd.Timedelta(minutes=60),point+pd.Timedelta(minutes=60))].copy()
        window["offset_min"]=(window.TimeStamp-point).dt.total_seconds()/60
        windows.append(window.assign(context_id=name))
        for kind,block in [("pre30",window[window.offset_min.between(-30,0,inclusive="left")]),
                           ("post30",window[window.offset_min.between(0,30,inclusive="left")]),
                           ("post15to45",window[window.offset_min.between(15,45,inclusive="left")])]:
            summaries.append(dict(context_id=name,center=point,part=kind,minutes=len(block),
                active_minutes=int(block.active.sum()),batches=",".join(map(str,block.Batch_ID.unique())),
                **{name:float(block[name].median()) for name in audit.SIGNALS}))
        if name.startswith("control"):
            audit.make_plot(name,point,window,audit.interval_context(events,point),labels)
    audit.save("control_events_signal_context",pd.concat(windows,ignore_index=True))
    audit.save("event_before_after_signal_summary",pd.DataFrame(summaries))
    out=audit.OUT
    paths=[out/(n+".csv") for n in ("control_events_signal_context","event_before_after_signal_summary")]
    paths.extend((out/"figures").glob("control_*.png"))
    audit.d12.r2.save_json(out/"control_audit.json",dict(
        files=audit.d12.files_under(out,paths),
        script_sha256=audit.d12.r2.digest(audit.Path(__file__))))


if __name__=="__main__":
    main()
