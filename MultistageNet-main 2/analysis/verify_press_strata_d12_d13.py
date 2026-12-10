"""Independently check frozen-stratum summaries and render paper figures."""
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import audit_press_strata_d12_d13 as audit


def main():
    p=audit.OUT
    verified=audit.d12.read_verified(p,"complete.json")
    audit.d12.verify(audit.BASE,verified["sources"])
    assert verified["script_sha256"]==audit.d12.r2.digest(audit.Path(audit.__file__))
    c=audit.read(p,"cohort_strata")
    n=c.groupby("regime_anchor")[["search_eligible","hold_common"]].agg(["sum","size"])
    assert tuple(n.loc["high"])==(320,340,271,340)
    assert tuple(n.loc["low"])==(50,53,28,53)
    e=audit.read(p,"prediction_errors")
    rec=audit.read(p,"prediction_paired").query("dimension=='anchor_fill' and fold==0")
    for r in rec.itertuples():
        z=e[e.regime_anchor.eq(r.stratum)]
        a,b=audit.CONTRASTS[r.contrast]
        assert np.isclose((z[a]-z[b]).groupby(z.Batch_ID).mean().mean(),r.batch_delta_kp)
    all_cov=audit.read(p,"h4_coverage_by_fold")
    for key,g in all_cov.query("dimension=='anchor_fill' and fold==0").groupby(["model","scale","aggregation","alpha"]):
        assert sorted(g.n)==[53,340] and sorted(g.full_batch_denominator)==[6,58]
        model,scale,agg,alpha=key
        ref=all_cov.query("dimension=='all' and fold==0 and model==@model and scale==@scale and aggregation==@agg and alpha==@alpha").iloc[0]
        assert np.isclose(np.average(g.sample_coverage,weights=g.n),ref.sample_coverage)
        assert np.isclose(np.average(g.mean_width_kp,weights=g.n),ref.mean_width_kp)
    out=p/"figures"
    out.mkdir(exist_ok=False)
    fig,ax=plt.subplots(1,2,figsize=(10,4.2))
    names=["RF: action minus state","HGB: action minus state","Physical: Bootstrap minus Real"]
    for i,(stratum,color,offset) in enumerate([("high","#256d91",-.12),("low","#b15e39",.12)]):
        y=rec[rec.stratum.eq(stratum)].set_index("contrast").loc[list(audit.CONTRASTS)]
        ax[0].errorbar(y.batch_delta_kp,np.arange(3)+offset,xerr=[y.batch_delta_kp-y.low,y.high-y.batch_delta_kp],
                       fmt="o",color=color,label=stratum.title())
    ax[0].axvline(0,color="#555555",lw=.8)
    ax[0].set(yticks=np.arange(3),yticklabels=names,xlabel="Paired equal-batch MAE difference (kp)",title="Prediction information")
    ax[0].legend(frameon=False)
    ax[0].invert_yaxis()
    opt=audit.read(p,"h4_optimization_by_fold").query(
        "dimension=='anchor_fill' and fold==0 and subset=='all393' and model=='physical_bootstrap' and scale=='U1' and aggregation=='batch_max' and alpha==.1")
    z=opt.set_index("stratum").loc[["high","low"]]
    x=np.arange(2)
    ax[1].bar(x-.17,z.nominal_cost_gain,width=.32,label="Nominal",color="#256d91")
    ax[1].bar(x+.17,z.robust_cost_gain,width=.32,label="Robust",color="#b15e39")
    ax[1].axhline(0,color="#555555",lw=.8)
    ax[1].set(xticks=x,xticklabels=["High Fill","Low Fill"],ylabel="Model-implied cost improvement (kp)",title="Physical-Bootstrap optimization")
    ax[1].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out/"press_strata_prediction_and_cost.png",dpi=180)
    plt.close(fig)
    audit.d12.r2.save_json(p/"verified.json",dict(
        main_manifest_sha256=hashlib.sha256((p/"complete.json").read_bytes()).hexdigest(),
        files=audit.d12.files_under(p,out.glob("*.png"))))


if __name__=="__main__":
    main()
