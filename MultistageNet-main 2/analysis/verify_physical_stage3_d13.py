"""Check Physical results against sealed scores and plot the read-only audit."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import run_physical_stage3_d13 as run


def main():
    for name in ("pretruth","evaluated","reachability_audit"):
        run.d12.read_verified(run.OUT,name+".json")
    s=run.read("calibration_scores")
    t=run.read("thresholds")
    for row in t.itertuples():
        a=s[s.fold.eq(row.fold)&s.model.eq(row.model)&s.scale.eq(row.scale)]
        actual=np.sort(a.score if row.aggregation=="pooled" else a.groupby("Batch_ID").score.max())
        k=int(np.ceil((1-row.alpha)*(len(actual)+1)))
        assert (len(actual),k)==(row.n,row.rank)
        assert np.allclose([actual[k-1],actual[-1],actual[-2]],[row.q,row.maximum,row.second])
    obs=run.read("observation_intervals")
    assert len(t)==80 and len(obs)==6288
    assert np.array_equal(obs.covered,(abs(obs.observed_kp-obs.prediction_kp)<=obs.half_width_kp))
    assert np.allclose(obs.width_kp,obs.upper_kp-obs.lower_kp)
    opts=run.read("optimization_by_fold").query("fold==0 and subset=='all_states'")
    assert opts.available.eq(370).all()
    assert run.read("optimization_by_fold").query("fold==0 and subset=='common_hold'").available.eq(299).all()
    h=run.read("high_movement_cases")
    assert len(h)==23 and h.previous_band.eq("low").all() and h.observed_band.eq("low").all()
    assert not h.previous_active_minute.any() and not h.observed_active_minute.any()
    assert len(run.read("high_movement_neighbors"))==690
    p=run.OUT/"figures"
    p.mkdir(exist_ok=False)
    fig,axs=plt.subplots(1,2,figsize=(10,4.2))
    cov=run.read("coverage_by_fold").query("fold==0 and support=='all' and alpha==.1")
    for (model,mode),g in cov.groupby(["model","aggregation"]):
        name=model.replace("physical_","").title()+" / "+mode.replace("_","-")
        axs[0].plot(g.mean_width,g.batch_equal_coverage,"o-",label=name)
    axs[0].axhline(.9,c="#555555",lw=.8,ls="--")
    axs[0].set(xlabel="Mean total width (kp)",ylabel="Equal-batch coverage",title="Historical actions at nominal 90%")
    axs[0].legend(frameon=False,fontsize=8)
    xpos=np.arange(2)
    chosen=opts.query("scale=='U1' and aggregation=='batch_max' and alpha==.1").set_index("model").loc[run.MODELS]
    axs[1].bar(xpos-.17,chosen.nominal_large_move,width=.32,label="Nominal",color="#2b7191")
    axs[1].bar(xpos+.17,chosen.robust_large_move,width=.32,label="Robust",color="#ad5c3d")
    axs[1].set(xticks=xpos,xticklabels=["Physical-Real","Physical-Bootstrap"],
               ylabel="Selections with movement > 0.5 mm",title="Same 370 eligible states")
    axs[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(p/"coverage_and_high_movement.png",dpi=175)
    plt.close(fig)
    run.d12.r2.save_json(run.OUT/"verified.json",dict(files=run.signed(list(p.glob("*.png"))),
      verified_thresholds=len(t),verified_observation_intervals=len(obs),verified_case_neighbors=690,
      manifests={n:run.d12.r2.digest(run.OUT/(n+".json")) for n in ["pretruth","evaluated","reachability_audit"]}))


if __name__=="__main__":
    main()
