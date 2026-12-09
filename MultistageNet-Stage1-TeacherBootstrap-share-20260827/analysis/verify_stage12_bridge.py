"""Recompute sealed bridge artifacts and make figures from published measurements."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import run_stage12_bridge as b


def verify():
    root=b.OUT
    b.frozen()
    end=b.d12.read_verified(root,"complete.json")
    assert end["test_label_rows"]==393 and end["calibration_truth_rows"]==0
    roles=pd.read_csv(b.d12.r2.OUT/"fold_roles.csv")
    teacher_stats=[]
    student_stats=[]
    for fold in range(1,6):
        p=root/f"fold_{fold}"
        ids=roles.query("fold==@fold and role=='fit'").sort_values("tablet_label_id")
        bank=pd.read_csv(p/"teacher/pseudo_pool.csv")
        audit=b.d12.read_json(p/"teacher/teacher_audit.json")
        teach=pd.read_csv(p/"teacher/teacher_deployment_blind.csv")
        assert np.allclose(teach.teacher_kp,teach.filter(regex="^inner_").mean(axis=1))
        assert not set(bank.row_idx)&set(ids.row_idx) and set(bank.Batch_ID)<=set(ids.Batch_ID)
        assert bank.source.eq("same_batch_historical_minute").all()
        assert pd.to_datetime(bank["T"]).sub(pd.to_datetime(bank.tau)).dt.total_seconds().eq(60).all()
        assert len(audit["inner"])==4
        served=[]
        for inner in audit["inner"]:
            training=set(inner["training_batches"])
            targets=set(inner["target_batches"])
            served+=list(targets)
            assert not training&targets and training|targets==set(ids.Batch_ID)
            train_ids=set(ids[ids.Batch_ID.isin(training)].tablet_label_id)
            assert set(inner["training_ids"])==train_ids and len(inner["draws"])==30
            for draw in inner["draws"]:
                assert len(draw["sampled_batches"])==len(training) and set(draw["sampled_batches"])<=training
            assert set(bank[bank.inner.eq(inner["inner"])].Batch_ID)<=targets
        assert sorted(served)==sorted(set(ids.Batch_ID))
        s=bank.spread_kp.quantile(.75)
        d=bank.disagreement_kp.quantile(.75)
        assert np.allclose([s,d],[audit["thresholds"]["spread_q75"],audit["thresholds"]["disagreement_q75"]])
        retained=bank.spread_kp.le(s+1e-12)&bank.disagreement_kp.le(d+1e-12)
        assert retained.equals(bank.gate_retained)
        ww=(.5/(1+(bank.spread_kp/max(bank.loc[retained,"spread_kp"].median(),1e-8))**2)).where(retained,0)
        assert np.allclose(ww,bank.weight)
        t=pd.read_csv(p/"teacher/teacher_fit_oof.csv")
        loss=abs(t.y_kp-t.oof_prediction_kp)
        teacher_stats.append(dict(fold=fold,raw=len(bank),retained=int(retained.sum()),
            oof_batch_mae_kp=loss.groupby(t.Batch_ID).mean().mean(),average_kept_weight=bank.loc[retained,"weight"].mean(),
            teacher_seconds=audit["seconds"]))
        for seed in b.SEEDS:
            sd=p/f"seed_{seed}"
            runs=[]
            for arm in b.ARMS:
                loc=sd/arm
                run=b.d12.read_json(loc/"run.json")
                r=np.load(loc/"real_indices.npy",allow_pickle=False)
                u=np.load(loc/"pseudo_indices.npy",allow_pickle=False)
                curve=pd.read_csv(loc/"curve.csv")
                assert r.shape==(704,32) and len(curve)==88
                assert (r>=0).all() and (r<len(ids)).all()
                assert all(len(set(one))==32 for one in r)
                assert np.array_equal(np.bincount(r.ravel(),minlength=len(ids)),
                                      pd.read_csv(loc/"real_exposure.csv").exposures)
                assert curve.step.iloc[-1]==704 and curve.step.iloc[curve.val_batch_mae_scaled.argmin()]==run["validation_best_step"]
                if arm==b.ARMS[1]:
                    assert u.shape==r.shape and (u>=0).all() and (u<retained.sum()).all()
                    assert np.isclose(bank.loc[retained,"weight"].to_numpy()[u].sum(),run["pseudo_cumulative_weight"],atol=.002)
                else:
                    assert u.shape==(704,0)
                student_stats.append(dict(fold=fold,seed=seed,arm=arm,**{k:v for k,v in run.items() if isinstance(v,(int,float))}))
                runs.append((run,r))
            assert np.array_equal(runs[0][1],runs[1][1])
            assert runs[0][0]["initial"]==runs[1][0]["initial"]
            assert runs[0][0]["dropout_rng"]["initial"]==runs[1][0]["dropout_rng"]["initial"]
            assert runs[0][0]["dropout_rng"]["1"]!=runs[1][0]["dropout_rng"]["1"]
    frame=pd.read_csv(root/"observation_predictions.csv").query("role=='test'")
    assert len(frame)==393 and frame.tablet_label_id.is_unique
    score=pd.read_csv(root/"bootstrap_paired_effect.csv")
    for snap in ("fixed704","validation_best"):
        err=[abs(frame[arm+"__"+snap]-frame.observed_kp) for arm in b.ARMS]
        delta=(err[1]-err[0]).groupby(frame.Batch_ID).mean()
        row=score.query("role=='test' and fold==0 and snapshot==@snap").iloc[0]
        assert np.isclose(delta.mean(),row.delta_kp) and delta.idxmax()==row.worst_batch
    dest=root.with_name(root.name+"_verification")
    dest.mkdir(exist_ok=False)
    pd.DataFrame(teacher_stats).to_csv(dest/"teacher_statistics.csv",index=False)
    pd.DataFrame(student_stats).to_csv(dest/"training_statistics.csv",index=False)
    plot(root,dest)
    b.seal(dest,"verified.json",bridge_complete_sha256=b.d12.r2.digest(root/"complete.json"))
    print(f"Verified {len(end['files'])} files, 5 teachers and {len(student_stats)} trajectories.")


def plot(root,dest):
    data=pd.read_csv(root/"bootstrap_paired_effect.csv").query("role=='test' and snapshot=='fixed704'")
    pos=np.arange(len(data))
    fig,ax=plt.subplots(figsize=(6.5,3.7))
    ax.errorbar(data.delta_kp,pos,xerr=[data.delta_kp-data.low,data.high-data.delta_kp],fmt="o",color="#21647a")
    ax.axvline(0,c="#444444",lw=1,ls="--")
    ax.set(yticks=pos,yticklabels=[f"Fold {i}" if i else "Pooled" for i in data.fold],
           xlabel="Physical-Bootstrap minus Physical-Real MAE (kp)")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig(dest/"bootstrap_paired_mae.png",dpi=175)
    plt.close(fig)
    d=pd.read_csv(root/"optimization_by_fold.csv").query(
        "subset=='all' and fold==0 and strategy=='Penalized Nominal'")
    fig,ax=plt.subplots(figsize=(6.8,3.8))
    labels=["Physical Real","Physical Bootstrap","RF","HGB","Action Stage"]
    d=d.set_index("policy").loc[list(b.FAMILIES)]
    ax.barh(labels,d.other_recognizes_q_gain_share,color="#287675")
    ax.set(xlim=(0,1),xlabel="Share of other evaluators with positive predicted improvement")
    fig.tight_layout()
    fig.savefig(dest/"cross_proxy_recognition.png",dpi=175)
    plt.close(fig)


if __name__=="__main__":
    verify()
