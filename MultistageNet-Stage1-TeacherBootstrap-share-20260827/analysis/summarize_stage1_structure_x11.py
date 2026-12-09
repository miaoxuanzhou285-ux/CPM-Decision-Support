"""Verify and report the frozen X11 comparisons and X10 checkpoint diagnosis."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import run_stage1_structure_x11 as exp
from summarize_stage1_label_density_x10 import error_frame, metrics, paired_result, same_rows

OUT, x10, core, v = exp.OUT, exp.x10, exp.core, exp.v
read = exp.READ
KEYS = ['fold','model','seed']
PAIR = ['fold','Batch_ID']
PRED_KEYS = [*PAIR,'tablet_label_id','Target_Hardness']


def audit_curve(curve,runs):
    assert curve.updates.tolist()==list(range(8,705,8))
    assert np.isfinite(curve.validation_mse_scaled).all()
    incumbent=np.inf
    for r in curve.itertuples():
        if exp.b.validation_improved(r.validation_mse_scaled,incumbent):
            incumbent,selected=r.validation_mse_scaled,r.updates
        assert r.selected_step==selected
        assert r.real_exposures==r.pseudo_exposures==32*r.updates
        if r.updates in exp.CAPS:
            q=runs[runs.cap.eq(r.updates)].set_index('rule')
            assert q.at['fixed','updates']==r.updates and q.at['best','updates']==selected
            assert abs(q.at['fixed','validation_mse_scaled']-r.validation_mse_scaled)<=1e-12
            assert abs(q.at['best','validation_mse_scaled']-incumbent)<=1e-12


def load_all():
    p=exp.check()
    source=read(core.OLD/'predictions.csv')
    ref=source.query('model=="rf"')
    trees=source.query('model in @exp.TREES').assign(cap=0,rule='reused')
    assert len(trees)==1179
    arrays={name:[] for name in ('predictions','runs','curves','real_exposure')}
    receipt=[]
    for fold in core.FOLDS:
        a=exp.selected_source(fold)
        confirm=core.read_json(a/'complete.json')
        core.check_hashes(a,confirm['files_sha256'])
        diag=read(OUT/'physical_reuse_diagnostics.csv').query('fold==@fold')
        for name in arrays:
            frame=read(a/f'{name}.csv').query('model=="physical" and condition=="full_pseudo"').drop(
                columns=['ratio','subset_seed','condition'])
            if name=='runs':
                frame=frame.drop(columns='validation_mse_scaled').merge(diag,on=KEYS+['cap','rule'],validate='one_to_one')
                frame=frame.assign(parameter_count=83513,training_seconds=np.nan,
                                   checkpoint=frame.checkpoint.map(lambda n:(a/n).relative_to(core.ROOT).as_posix()))
            arrays[name].append(frame.assign(source='X10 reused'))
        for model in exp.NEW:
            for seed in v.SEEDS:
                parent=OUT/f'fold_{fold}'
                prefix=f'{model}_s{seed}'
                completed=sorted([f for f in [parent/prefix,*parent.glob(f'{prefix}_attempt_*')] if (f/'complete.json').is_file()])
                assert len(completed)==1,(fold,model,seed,completed)
                d=completed[0]
                done=core.read_json(d/'complete.json')
                assert (done['fold'],done['model'],done['seed'],done['updates'])==(fold,model,seed,704)
                assert done['protocol_sha256']==v.digest(OUT/'protocol.json')
                core.check_hashes(d,done['files_sha256'])
                receipt.append(d/'complete.json')
                f={n:read(d/f'{n}.csv') for n in arrays}
                assert len(f['runs'])==4
                for row in f['runs'].itertuples(index=False):
                    assert row.checkpoint_sha256==done['files_sha256'][row.checkpoint]
                f['runs']['checkpoint']=f['runs'].checkpoint.map(lambda n:(d/n).relative_to(core.ROOT).as_posix())
                for name,frame in f.items():
                    arrays[name].append(frame.assign(source='X11 new'))
    arrays={n:pd.concat(f,ignore_index=True) for n,f in arrays.items()}
    r,h,ex,pred=(arrays[k] for k in ('runs','curves','real_exposure','predictions'))
    assert len(receipt)==105 and len(r)==480 and len(h)==10560 and len(pred)==37728
    for key,curve in h.groupby(KEYS):
        f,m,s=key
        audit_curve(curve,r.query('fold==@f and model==@m and seed==@s'))
    for key,z in ex.groupby(KEYS+['cap']):
        assert z.exposures.sum()==32*key[-1] and z.tablet_label_id.is_unique
    exposure_keys=['fold','seed','cap','tablet_label_id']
    counts=ex.pivot(index=exposure_keys,columns='model',values='exposures')
    assert len(counts.columns)==len(exp.NEURAL) and counts.notna().all().all()
    assert counts.eq(counts['physical'],axis=0).all().all()
    pseudo_keys=['fold','seed','updates']
    for name in ('pseudo_distinct','pseudo_cumulative_weight'):
        coverage=h.pivot(index=pseudo_keys,columns='model',values=name)
        assert coverage.notna().all().all() and coverage.eq(coverage['physical'],axis=0).all().all()
    for (cap,rule,model,seed),z in pred.groupby(['cap','rule','model','seed']):
        same_rows(z,ref,PRED_KEYS)
    for _,z in trees.groupby('model'):
        same_rows(z,ref,PRED_KEYS)
    arrays['tree_predictions']=trees
    return arrays,receipt


def analyze_structure(pred,trees):
    forecasts=error_frame(pred.assign(subset_seed=-1))
    ref=error_frame(trees.assign(subset_seed=-1))
    all_metrics=[metrics(ref,['cap','rule','model'])]
    pairs,stats,absolute=[],[],[]
    vectors={}
    for (cap,rule),p in forecasts.groupby(['cap','rule']):
        meta={'cap':int(cap),'rule':rule}
        all_metrics.append(metrics(p,['cap','rule','model']))
        batch=p.groupby(PAIR+['model']).error.mean().unstack()
        assert len(batch)==67 and batch.notna().all().all()
        counts=p.drop_duplicates(PRED_KEYS).groupby(PAIR).size()
        delta={'H2_mean_random':batch.physical-batch[list(exp.RANDOM)].mean(axis=1)}
        delta.update({f'physical_minus_{k}':batch.physical-batch[k] for k in exp.NEW})
        vectors[cap,rule]=delta
        s,r=paired_result(delta,counts,meta)
        stats.extend(s);pairs.extend(r)
        for model in exp.NEURAL:
            absolute.append(batch[model].rename('batch_mae').reset_index().assign(model=model,**meta))
    for rule in ('fixed','best'):
        long,short=vectors[704,rule],vectors[80,rule]
        delta={f'budget_change_{name}':long[name]-short[name] for name in long}
        s,r=paired_result(delta,counts,{'cap':704,'rule':f'{rule}_704_minus_80'})
        stats.extend(s);pairs.extend(r)
    detail=pd.concat(pairs,ignore_index=True)
    fs=detail.groupby(['cap','rule','contrast','fold'],as_index=False).agg(delta=('delta','mean'),n_batches=('Batch_ID','size'))
    return {'metrics':pd.concat(all_metrics,ignore_index=True),'contrasts':pd.DataFrame(stats),'paired_batches':detail,
            'paired_folds':fs,'neural_batch_errors':pd.concat(absolute,ignore_index=True)}


def x10_diagnosis():
    r=read(x10.OUT/'runs.csv').query('model=="physical" and ratio in [25,100] and cap==704').copy()
    r['fit_mae_kp']=r.fit_mae_scaled*r.target_std_kp
    r['validation_mae_kp']=r.validation_mae_scaled*r.target_std_kp
    idx=['fold','subset_seed','ratio','condition','seed']
    cols=['updates','fit_mae_kp','validation_mae_kp','validation_mse_scaled']
    z=r.pivot(index=idx,columns='rule',values=cols)
    p=read(x10.OUT/'predictions.csv').query('model=="physical" and ratio in [25,100] and cap==704')
    p=error_frame(p)
    # Per-trajectory test diagnostic uses equal weights for the observed outer-fold batches.
    q=p.groupby(idx+['rule','Batch_ID']).error.mean().groupby(level=idx+['rule']).mean().unstack('rule')
    per_run=pd.DataFrame(index=z.index)
    for name in cols:
        per_run[f'{name}_best']=z[name,'best']
        per_run[f'{name}_fixed']=z[name,'fixed']
        per_run[f'{name}_fixed_minus_best']=z[name,'fixed']-z[name,'best']
    per_run['test_mae_fixed_minus_best']=q.fixed-q.best
    records=[]
    for key,g in per_run.reset_index().groupby(['ratio','condition']):
        fit_improves=g.fit_mae_kp_fixed_minus_best.lt(0)
        val_worsens=g.validation_mse_scaled_fixed_minus_best.gt(1e-4)
        records.append(dict(ratio=key[0],condition=key[1],trajectories=len(g),
            selected_step_median=g.updates_best.median(),selected_step_min=g.updates_best.min(),selected_step_max=g.updates_best.max(),
            before_end=int(g.updates_best.lt(704).sum()),fit_improves_val_worsens=int((fit_improves&val_worsens).sum()),
            fit_delta_median=g.fit_mae_kp_fixed_minus_best.median(),val_delta_median=g.validation_mae_kp_fixed_minus_best.median(),
            val_mse_delta_median=g.validation_mse_scaled_fixed_minus_best.median(),
            test_worsens_runs=int(g.test_mae_fixed_minus_best.gt(0).sum())))
    wide=p.groupby(PAIR+['ratio','condition','rule']).error.mean().unstack(['ratio','condition','rule'])
    counts=p.drop_duplicates(PRED_KEYS).groupby(PAIR).size()
    effects={f'{ratio}_{condition}_fixed_minus_best':wide[ratio,condition,'fixed']-wide[ratio,condition,'best']
             for ratio in (25,100) for condition in ('real_only','full_pseudo')}
    s,d=paired_result(effects,counts,{'cap':704})
    h=read(x10.OUT/'curves.csv').query('model=="physical" and ratio in [25,100]').copy()
    h['fit_mae_kp']=h.fit_mae_scaled*h.target_std_kp
    h['validation_mae_kp']=h.validation_mae_scaled*h.target_std_kp
    curves=h.groupby(['ratio','condition','updates'],as_index=False).agg(
        fit_mae_kp=('fit_mae_kp','median'),validation_mae_kp=('validation_mae_kp','median'),
        validation_mse_scaled=('validation_mse_scaled','median'),runs=('seed','size'))
    return {'x10_trajectory_retrospective':per_run.reset_index(),'x10_selection_summary':pd.DataFrame(records),
            'x10_checkpoint_paired_contrasts':pd.DataFrame(s),'x10_checkpoint_paired_batches':pd.concat(d,ignore_index=True),
            'x10_validation_curves':curves}


def replay_new(frames):
    pred,runs=frames['predictions'],frames['runs']
    data=v.machine_and_labels()
    protocol,parts=exp.b.formal_evidence(data)
    rows=[]
    for part in parts:
        fold=part[0]
        base,tx,_,center,scale,_,_=exp.inputs(data,part,True)
        subset=runs.query('fold==@fold and source=="X11 new"')
        arrays_by_model={name:exp.model_arrays(base,tx,protocol['model_design'][name]) for name in exp.NEW}
        for r in subset.itertuples(index=False):
            name,seed,cap,rule=r.model,r.seed,r.cap,r.rule
            spec=protocol['model_design'][name]
            arrays,query=arrays_by_model[name]
            model=core.fix.new_model(name,spec,query.shape[2])
            model.load_state_dict(torch.load(core.ROOT/r.checkpoint,weights_only=True,map_location='cpu'))
            pp,diag=exp.predict_checkpoint(model,arrays,query,center,scale)
            target=pred.query('fold==@fold and model==@name and seed==@seed and cap==@cap and rule==@rule')
            diff=float(np.max(abs(pp-target.predicted.to_numpy())))
            vmse=abs(diag['validation_mse_scaled']-r.validation_mse_scaled)
            assert diff<=1e-6 and vmse<=1e-6
            rows.append(dict(fold=fold,model=name,seed=seed,cap=cap,rule=rule,
                             prediction_difference_kp=diff,validation_mse_difference=vmse))
        print('All four checkpoints replayed for fold',fold,flush=True)
    assert len(rows)==420
    return pd.DataFrame(rows)


def plots(frames):
    con=frames['contrasts']
    cc=con.query('cap==704 and rule=="fixed"')
    fig,ax=plt.subplots(1,2,figsize=(11,4.8))
    label=['H2: mean of five Random-groups',*[f'Random {m[-2:]}' for m in exp.RANDOM],'Flat MLP','Single-stream']
    for i,r in enumerate(cc.itertuples()):
        ax[0].errorbar(r.delta,i,xerr=[[r.delta-r.ci_l],[r.ci_u-r.delta]],fmt='o',capsize=4,color='#8e3a2e')
    ax[0].set_yticks(range(8),label);ax[0].invert_yaxis()
    main=con.query('contrast=="H2_mean_random"')
    for i,(cap,rule) in enumerate([(80,'fixed'),(704,'fixed'),(80,'best'),(704,'best')]):
        r=main.query('cap==@cap and rule==@rule').iloc[0]
        ax[1].errorbar(r.delta,i,xerr=[[r.delta-r.ci_l],[r.ci_u-r.delta]],fmt='o',capsize=4,color='#276586')
    ax[1].set_yticks(range(4),['Fixed 80','Fixed 704','Selected ≤80','Selected ≤704']);ax[1].invert_yaxis()
    for axis,title in zip(ax,['Physical contrasts · fixed 704','Main H2 across checkpoint rules'],strict=True):
        axis.axvline(0,color='#888888',linestyle='--')
        axis.grid(axis='x',alpha=.2)
        axis.set(xlabel='Paired ΔMAE (kp), descriptive 95% interval',title=title)
    fig.suptitle('EXP-X11 · exploratory comparison on previously viewed outer tests',fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT/'h2_structure_comparisons.png',dpi=180)
    plt.close(fig)
    data=frames['x10_validation_curves']
    fig,axes=plt.subplots(2,2,figsize=(9,6),sharex=True)
    for i,ratio in enumerate([25,100]):
        q=data.query('ratio==@ratio')
        for cond,g in q.groupby('condition'):
            title='Real only' if cond=='real_only' else 'Full pseudo'
            axes[i,0].plot(g.updates,g.fit_mae_kp,label=title)
            axes[i,1].plot(g.updates,g.validation_mae_kp,label=title)
        for j,role in enumerate(['Fit','Validation']):
            ax=axes[i,j]
            ax.axvline(80,color='#999999',linestyle=':')
            ax.set(title=f'{ratio}% labels · {role}',ylabel='MAE (kp)')
            ax.grid(alpha=.15)
            ax.legend(frameon=False,fontsize=8)
    for ax in axes[-1,:]: ax.set_xlabel('Optimizer updates')
    fig.suptitle('EXP-X10 · retrospective diagnostics from saved checkpoints and curves',fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT/'x10_checkpoint_diagnostics.png',dpi=180)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        frames,seals=load_all()
        frames.update(analyze_structure(frames['predictions'],frames['tree_predictions']))
        frames.update(x10_diagnosis())
        frames['independent_replay']=replay_new(frames)
    for name,df in frames.items():
        with (OUT/f'{name}.csv').open('x',encoding='utf-8',newline='') as fp:
            df.to_csv(fp,index=False)
    plots(frames)
    v.write_json(OUT/'complete.json',{'experiment':'EXP-X11','new_trajectories':105,'reused_physical_trajectories':15,
          'new_checkpoints':420,'new_updates':73920,'neural_prediction_rows':37728,'tree_predictions':1179,
          'training_seconds':float(frames['runs'].query('source=="X11 new" and cap==704 and rule=="fixed"').training_seconds.sum()),
          'protocol_sha256':v.digest(OUT/'protocol.json'),'summarizer_sha256':v.digest(Path(__file__)),
          'files_sha256':core.seal_files([*seals,*[OUT/f'{n}.csv' for n in frames],
                                        OUT/'h2_structure_comparisons.png',OUT/'x10_checkpoint_diagnostics.png'],OUT)})
    print(frames['contrasts'].query('contrast=="H2_mean_random" or contrast=="budget_change_H2_mean_random"').to_string(index=False))
    print(frames['x10_selection_summary'].to_string(index=False))


if __name__=='__main__':
    main()
