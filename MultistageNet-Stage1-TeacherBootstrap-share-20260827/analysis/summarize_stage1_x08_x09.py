"""Verify and compare EXP-X08 and EXP-X09 on their frozen shared outer test keys."""

import argparse
import itertools

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

import run_stage1_x08_x09 as run

core, v02 = run.core, run.v02
RF_CONTRASTS = [
    ('blender_press', 'press'), ('full', 'blender_press'), ('full', 'press'),
    ('full', 'feeder_blender'), ('blender_press', 'feeder_blender'), ('press', 'feeder_blender'),
]


def load(out, names):
    arrays=[[] for _ in names]
    for fold in core.FOLDS:
        folder=out/f'fold_{fold}'
        seal=core.read_json(folder/'complete.json')
        assert seal['protocol_sha256']==v02.digest(out/'protocol.json')
        core.check_hashes(folder,seal['files_sha256'])
        for name, rows in zip(names,arrays,strict=True):
            rows.append(core.read_csv(folder/f'{name}.csv'))
    return [pd.concat(rows,ignore_index=True) for rows in arrays]


def verify_budget(checkpoints, curves, losses):
    assert len(checkpoints)==120 and len(curves)==2640 and len(losses)==21120
    assert checkpoints.prefix_max_delta.max()<=core.MSE_ATOL
    for key,group in curves.groupby(['fold','condition','seed']):
        f,c,s=key
        steps=losses.query('fold == @f and condition == @c and seed == @s')
        rows=checkpoints.query('fold == @f and condition == @c and seed == @s')
        assert steps.updates.tolist()==list(range(1,705))
        assert group.updates.tolist()==list(range(8,705,8))
        best=np.inf
        for e in group.itertuples():
            if e.validation_mse_scaled<best-1e-4:
                best,selected=e.validation_mse_scaled,e.updates
            assert e.selected_updates==selected
            assert steps.real_count.iloc[:e.updates].sum()==e.real_exposures
            assert steps.pseudo_count.iloc[:e.updates].sum()==e.pseudo_exposures
            assert abs(steps.pseudo_weight.iloc[:e.updates].sum()-e.pseudo_cumulative_weight)<=1e-9
            if e.updates in run.CAPS:
                r=rows[rows.budget.eq(e.updates)].set_index('rule')
                assert r.at['fixed','updates']==e.updates and r.at['validation_best','updates']==selected
                assert abs(r.at['validation_best','validation_mse_scaled']-best)<1e-12
    np.testing.assert_allclose(losses.objective,losses.loss_real+losses.loss_pseudo,atol=2e-6)


def diagnostics_plot(out, curves, losses):
    fig, axes=plt.subplots(2,2,figsize=(10,7))
    colors={'real_only':'#226580','gate_and_downweight':'#a6382b'}
    for condition,color in colors.items():
        q=curves[curves.condition.eq(condition)].copy()
        q['fit_kp']=q.fit_diag_mae_scaled*q.target_scale_kp
        q['teacher_kp']=q.teacher_diag_mae_scaled*q.target_scale_kp
        points=q.groupby('updates').median(numeric_only=True)
        label='Real only' if condition=='real_only' else 'Full pseudo'
        axes[0,0].plot(points.index,points.validation_mse_scaled,color=color,label=label)
        axes[0,1].plot(points.index,points.fit_kp,color=color,label=label)
        axes[1,0].plot(points.index,points.teacher_kp,color=color,label=label)
        g=losses[losses.condition.eq(condition)].groupby(['fold','seed','epoch'])[['loss_real','loss_pseudo']].mean()
        med=g.groupby('epoch').median()
        axes[1,1].plot(8*med.index,med.loss_real,color=color,label=f'{label} · real term')
        if condition=='gate_and_downweight':
            axes[1,1].plot(8*med.index,med.loss_pseudo,color=color,linestyle='--',label='Full pseudo · pseudo term')
    labels=[('Validation','Standardized MSE'),('Real fit diagnostics','MAE (kp)'),
            ('Fixed pseudo windows vs Teacher','MAE (kp)'),('Training objective components','Weighted standardized MSE')]
    for ax,(title,y) in zip(axes.flat,labels,strict=True):
        ax.axvline(80,color='#969696',lw=1,ls=':')
        ax.set(title=title,ylabel=y,xlabel='Optimizer updates')
        ax.grid(alpha=.15)
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle('EXP-X08 · training and validation trajectories',fontweight='bold')
    fig.tight_layout()
    fig.savefig(out/'diagnostic_curves.png',dpi=180)
    plt.close(fig)


def metrics_and_contrasts(pred, budget):
    reference=core.read_csv(core.OLD/'predictions.csv').query('model=="rf"')[core.TEST_KEYS+['Target_Hardness']]
    reference=reference.sort_values(core.TEST_KEYS).reset_index(drop=True)
    scores,pairs,stats,folds=[],[],[],[]
    for rule,p in pred.groupby('rule',sort=False):
        for _,g in p.groupby(['cell','seed']):
            pd.testing.assert_frame_equal(g[reference.columns].sort_values(core.TEST_KEYS).reset_index(drop=True),reference)
        p=p.assign(error=abs(p.predicted-p.Target_Hardness))
        assert np.isfinite(p.error).all()
        batch=p.groupby(['fold','Batch_ID','cell']).error.mean().unstack()
        n=p.drop_duplicates(core.TEST_KEYS).groupby(['fold','Batch_ID']).size()
        assert len(batch)==67 and batch.notna().all().all()
        for cell,g in p.groupby('cell'):
            w=batch[cell].idxmax()
            scores.append(dict(rule=rule,cell=cell,batch_equal_mae=batch[cell].mean(),sample_mae=g.error.mean(),
                               r2=np.mean([r2_score(s.Target_Hardness,s.predicted) for _,s in g.groupby('seed')]),
                               worst_absolute_mae=batch.at[w,cell],worst_fold=w[0],worst_batch=w[1],worst_labels=n.loc[w]))
        contrasts=bridge_contrasts(batch) if budget else {f'{a}_minus_{b}':batch[a]-batch[b] for a,b in RF_CONTRASTS}
        for name,d in contrasts.items():
            w=d.idxmax()
            lo,hi=v02.interval(d)
            folds_d=d.groupby('fold').mean()
            stats.append(dict(rule=rule,contrast=name,delta=d.mean(),ci_l=lo,ci_u=hi,batches_improved=int((d<0).sum()),
                              batches_worsened=int((d>0).sum()),folds_improved=int((folds_d<0).sum()),
                              folds_worsened=int((folds_d>0).sum()),worst_delta=d.loc[w],
                              worst_fold=w[0],worst_batch=w[1],worst_labels=n.loc[w]))
            pairs.append(d.rename('delta').reset_index().assign(rule=rule,contrast=name))
            for fold,g in d.groupby('fold'):
                folds.append(dict(rule=rule,contrast=name,fold=fold,delta=g.mean(),n_batches=len(g)))
    return [pd.DataFrame(scores),pd.DataFrame(stats),pd.concat(pairs,ignore_index=True),pd.DataFrame(folds)]


def bridge_contrasts(batch):
    return {name:series for name,series in run.bridge.batch_contrasts(batch).items()}


def summarize(budget):
    out=run.X08 if budget else run.X09
    run.check(out)
    if budget:
        p,c,h,l=load(out,['predictions','checkpoints','validation_and_diagnostics','step_losses'])
        assert len(p)==9432
        verify_budget(c,h,l)
        frames={'checkpoints':c,'validation_and_diagnostics':h,'step_losses':l}
        z=h.set_index(['fold','condition','seed','updates']).sort_index()
        fields=['fit_diag_mse_scaled','validation_mse_scaled','fit_diag_mae_scaled','validation_mae_scaled','teacher_diag_mae_scaled']
        short=z.xs(80,level='updates')
        long=z.xs(704,level='updates')
        movement=(long[fields]-short[fields]).add_suffix('_704_minus_80')
        best=(h.set_index(['fold','condition','seed','updates'])
              .loc[[(*key,step) for key,step in long.selected_updates.items()],fields])
        best.index=best.index.droplevel('updates')
        movement=movement.join((long[fields]-best).add_suffix('_704_minus_best'))
        frames['diagnostic_changes']=movement.reset_index()
    else:
        p,r=load(out,['predictions','runs'])
        assert len(r)==20 and len(p)==1572 and r.reused.sum()==5
        assert r.full_refit_max_abs_delta.dropna().max()<=1e-12
        p=p.assign(rule='rf')
        frames={'runs':r}
    metrics,contrasts,pairs,folds=metrics_and_contrasts(p,budget)
    frames.update(predictions=p,metrics=metrics,contrasts=contrasts,paired_batch_differences=pairs,paired_fold_differences=folds)
    for name,df in frames.items():
        with (out/f'{name}.csv').open('x',encoding='utf-8',newline='') as handle:
            df.to_csv(handle,index=False)
    if budget:
        diagnostics_plot(out,h,l)
    v02.write_json(out/'complete.json',{'experiment':'EXP-X08' if budget else 'EXP-X09','predictions':len(p),
        'protocol_sha256':v02.digest(out/'protocol.json'),
        'files_sha256':core.seal_files([*list(out.glob('*.csv')),*list(out.glob('*.png')),
                                       *[out/f'fold_{f}'/'complete.json' for f in core.FOLDS]],out)})
    print(metrics.to_string(index=False))
    print(contrasts.to_string(index=False))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('budget','rf'))
    summarize(cli.parse_args().mode=='budget')
