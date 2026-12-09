"""Verify EXP-X10 outputs and summarize paired density, model, and teacher contrasts."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

import run_stage1_label_density_x10 as run

OUT, core, v = run.OUT, run.core, run.v
read = run.read_csv
RUN_KEY = ['fold','subset_seed','ratio','model','condition','seed']
PRED_KEY = ['fold','Batch_ID','tablet_label_id']
REF_KEY = PRED_KEY+['Target_Hardness']
BOOT_KEYS = ['fold','Batch_ID']


def same_rows(a,b,key):
    pd.testing.assert_frame_equal(a[key].sort_values(key).reset_index(drop=True),b[key].sort_values(key).reset_index(drop=True))


def load():
    p=run.check()
    labels=read(OUT/'label_subsets.csv')
    pools=read(OUT/'candidate_pools.csv')
    folds=read(core.OLD/'fold_assignment.csv')
    refs=read(core.OLD/'predictions.csv').query('model=="rf"')
    arrays={n:[] for n in ('predictions','runs','curves','real_exposure','teacher_diagnostics')}
    teacher_stats=[]
    dirs=[]
    for (fold,seed,ratio),group in labels.groupby(['fold','subset_seed','ratio']):
        dest=OUT/f'f{fold}_s{seed}_r{ratio}'
        seal=core.read_json(dest/'complete.json')
        dirs.append(dest/'complete.json')
        assert seal['protocol_sha256']==v.digest(OUT/'protocol.json')
        core.check_hashes(dest,seal['files_sha256'])
        assert seal['labels']==len(group) and seal['rf_reused']==(ratio==100)
        count=6 if ratio==50 else 9
        assert seal['neural_runs']==count
        files={name:read(dest/f'{name}.csv') for name in arrays}
        pred=files['predictions']
        ref=refs.query('fold==@fold')
        assert len(pred)==(1+4*count)*len(ref)
        for _,g in pred.groupby(['model','condition','seed','cap','rule']):
            same_rows(g,ref,REF_KEY)
        r,h,e=files['runs'],files['curves'],files['real_exposure']
        assert len(r)==4*count and len(h)==88*count
        for key,c in h.groupby(RUN_KEY):
            obs=r.loc[(r[RUN_KEY]==pd.Series(dict(zip(RUN_KEY,key)))).all(axis=1)]
            best=np.inf
            for row in c.itertuples():
                if row.validation_mse_scaled<best-1e-4:
                    best,at=row.validation_mse_scaled,row.updates
                assert at==row.selected_step and row.real_exposures==row.updates*32
                assert row.pseudo_exposures==(row.updates*32 if row.condition=='full_pseudo' else 0)
                if row.updates in (80,704):
                    z=obs.loc[obs.cap.eq(row.updates)].set_index('rule')
                    assert z.at['best','updates']==at and z.at['fixed','updates']==row.updates
                    assert abs(z.at['best','validation_mse_scaled']-best)<=1e-12
                    assert abs(z.at['fixed','validation_mse_scaled']-row.validation_mse_scaled)<=1e-12
        for key,g in e.groupby(RUN_KEY+['cap']):
            assert set(g.tablet_label_id)==set(group.tablet_label_id) and g.exposures.sum()==32*key[-1]
        ps=read(dest/'pseudo_manifest.csv')
        expected=pools.query('fold==@fold')
        pd.testing.assert_frame_equal(ps[expected.columns],expected.reset_index(drop=True))
        audit=core.read_json(dest/'teacher_audit.json')
        assert set(audit['all_visible_label_ids'])==set(group.tablet_label_id)
        assert len(audit['all_visible_draws'])==30
        assert all(set(row['sampled_batches'])<=set(group.Batch_ID) for row in audit['all_visible_draws'])
        for split in audit['inner']:
            inner=split['crossfit_fold']
            active=group.query('crossfit_fold!=@inner')
            assert len(split['draws'])==30
            assert all(set(row['sampled_batches'])<=set(active.Batch_ID) for row in split['draws'])
            if ratio!=100:
                assert set(split['train_label_ids'])==set(active.tablet_label_id)
                assert set(split['query_batches']).isdisjoint(active.Batch_ID)
        fixed=folds.query('fold==@fold and role!="fit"')
        assert not ps.Batch_ID.isin(fixed.Batch_ID).any()
        d=files['teacher_diagnostics']
        assert set(d.query('role=="visible_fit_crossfit"').tablet_label_id)==set(group.tablet_label_id)
        for role in ('validation','test'):
            same_rows(d.query('role==@role'),fixed.query('role==@role'),['tablet_label_id','Batch_ID'])
        files['teacher_diagnostics']=d.assign(fold=fold,subset_seed=seed,ratio=ratio)
        teacher_stats.append(dict(fold=fold,subset_seed=seed,ratio=ratio,visible_n=len(group),
                                  fit_batches=group.Batch_ID.nunique(),retained=int(ps.gate_retained.sum()),
                                  weight_sum=ps.full_weight.sum(),retained_weight_mean=ps.loc[ps.gate_retained,'full_weight'].mean(),
                                  disagreement_q75=ps.disagreement.quantile(.75),spread_q75=ps.spread.quantile(.75)))
        for name, df in files.items():
            arrays[name].append(df)
    arrays={name:pd.concat(parts,ignore_index=True) for name,parts in arrays.items()}
    assert len(dirs)==35 and len(arrays['runs'])==1080 and len(arrays['curves'])==23760
    assert len(arrays['predictions'])==87639
    arrays['teacher_pool_summary']=pd.DataFrame(teacher_stats)
    return arrays,dirs


def error_frame(p):
    assert np.isfinite(p[['predicted','Target_Hardness']]).all().all()
    return p.assign(error=abs(p.predicted-p.Target_Hardness))


def metrics(p, grouping):
    rows=[]
    for key,g in p.groupby(grouping):
        b=g.groupby(BOOT_KEYS).error.mean()
        worst=b.idxmax()
        w=g.loc[g.fold.eq(worst[0]) & g.Batch_ID.eq(worst[1])]
        r2=np.mean([r2_score(z.Target_Hardness,z.predicted) for _,z in g.groupby(['subset_seed','seed'])])
        rows.append(dict(zip(grouping,key)) | dict(batch_mae=b.mean(),sample_mae=g.error.mean(),r2=r2,
                    batches=len(b),worst_mae=b.max(),worst_fold=worst[0],worst_batch=worst[1],
                    worst_labels=w.tablet_label_id.nunique(),prediction_rows=len(g),
                    fold_measurements=g[PRED_KEY].drop_duplicates().shape[0]))
    return pd.DataFrame(rows)


def learning_estimands(p):
    wide=p.groupby(BOOT_KEYS+['model','condition','ratio']).error.mean().unstack(['model','condition','ratio'])
    assert len(wide)==67 and wide.notna().all().all()
    queries={}
    for m in ('physical','flat_mlp','rf'):
        for a,b in ((50,25),(100,50),(100,25)):
            queries[f'{m}_{a}_minus_{b}']=wide[m,'real_only',a]-wide[m,'real_only',b]
    for m in ('rf','flat_mlp'):
        for ratio in run.RATIOS:
            queries[f'physical_minus_{m}_{ratio}']=wide['physical','real_only',ratio]-wide[m,'real_only',ratio]
        queries[f'physical_gap_vs_{m}_100_minus_25']=queries[f'physical_minus_{m}_100']-queries[f'physical_minus_{m}_25']
    for ratio in (25,100):
        queries[f'pseudo_{ratio}']=wide['physical','full_pseudo',ratio]-wide['physical','real_only',ratio]
    queries['pseudo_density_interaction']=queries['pseudo_25']-queries['pseudo_100']
    return queries


def paired_result(queries,labels,meta,cluster_repeated_batches=False):
    stats,rows=[],[]
    for name,d in queries.items():
        assert d.notna().all()
        values=d.groupby(level='Batch_ID').mean() if cluster_repeated_batches else d
        lo,hi=v.interval(values)
        worst=d.idxmax()
        by_fold=d.groupby(level='fold').mean()
        stats.append(dict(**meta,contrast=name,delta=values.mean(),ci_l=lo,ci_u=hi,batches=len(values),
                          batches_improved=int(values.lt(0).sum()),batches_worsened=int(values.gt(0).sum()),
                          folds_improved=int(by_fold.lt(0).sum()),folds_worsened=int(by_fold.gt(0).sum()),
                          worst_delta=d.max(),worst_fold=worst[0],worst_batch=worst[1],
                          worst_labels=int(labels.loc[worst])))
        rows.append(d.rename('delta').reset_index().assign(**meta,contrast=name))
    return stats,rows


def student_analysis(pred):
    pred=error_frame(pred)
    rf=pred.query('model=="rf"')
    ss=pred.query('model!="rf"')
    all_metrics,stats,pair_rows,sub_stats=[],[],[],[]
    for (cap,rule),p in ss.groupby(['cap','rule']):
        joined=pd.concat([p,rf.assign(cap=cap,rule=rule)],ignore_index=True)
        all_metrics.append(metrics(joined,['cap','rule','model','condition','ratio']))
        labels=joined.drop_duplicates(PRED_KEY).groupby(BOOT_KEYS).size()
        meta={'cap':int(cap),'rule':rule}
        s,r=paired_result(learning_estimands(joined),labels,meta)
        stats.extend(s)
        pair_rows.extend(r)
        for seed in run.SUBSET_SEEDS:
            cell=joined.loc[joined.subset_seed.isin([-1,seed])]
            s,_=paired_result(learning_estimands(cell),labels,{**meta,'subset_seed':seed})
            sub_stats.extend(s)
    details=pd.concat(pair_rows,ignore_index=True)
    folds=details.groupby(['cap','rule','contrast','fold'],as_index=False).agg(delta=('delta','mean'),n_batches=('Batch_ID','size'))
    return {'metrics':pd.concat(all_metrics,ignore_index=True),'contrasts':pd.DataFrame(stats),
            'paired_batch_differences':details,'paired_fold_differences':folds,
            'subset_seed_contrasts':pd.DataFrame(sub_stats)}


def teacher_analysis(d):
    d=error_frame(d.assign(seed=-1))
    rows=metrics(d,['role','ratio'])
    for (role,ratio),g in d.groupby(['role','ratio']):
        cluster=g.groupby(BOOT_KEYS).error.mean().groupby(level='Batch_ID').mean()
        mask=rows.role.eq(role)&rows.ratio.eq(ratio)
        rows.loc[mask,['batch_mae','batches']]=[cluster.mean(),len(cluster)]
    stats,pairs=[],[]
    for role,g in d.query('role!="visible_fit_crossfit"').groupby('role'):
        wide=g.groupby(BOOT_KEYS+['ratio']).error.mean().unstack()
        counts=g.drop_duplicates(PRED_KEY).groupby(BOOT_KEYS).size()
        s,p=paired_result({f'teacher_{a}_minus_{b}':wide[a]-wide[b] for a,b in [(50,25),(100,50),(100,25)]},
                          counts,{'role':role},cluster_repeated_batches=True)
        stats.extend(s);pairs.extend(p)
    detail=pd.concat(pairs,ignore_index=True)
    return {'teacher_metrics':rows,'teacher_contrasts':pd.DataFrame(stats),'teacher_paired_batches':detail,
            'teacher_paired_folds':detail.groupby(['role','contrast','fold'],as_index=False).delta.mean()}


def rf_diagnostics(labels, predictions):
    dataset=v.machine_and_labels()
    _,cohort,x,*_=dataset
    _,parts=run.b.formal_evidence(dataset)
    out=[]
    for (fold,seed,ratio),g in labels.groupby(['fold','subset_seed','ratio']):
        _,_,va,te,_=parts[fold-1]
        idx=g.cohort_index.to_numpy()
        y=cohort.Target_Hardness.to_numpy()
        tx,cx,_=v.BASE.preprocess_fold(x[idx],x[np.r_[va,te]],x[va])
        model=v.legacy.rf_teacher(v.TEACHER_SEED+1000*fold+1).set_params(n_jobs=1).fit(tx,y[idx])
        p=model.predict(cx)
        prior=predictions.query('fold==@fold and subset_seed==@seed and ratio==@ratio and model=="rf"')
        np.testing.assert_allclose(p[len(va):],prior.predicted,atol=1e-12,rtol=0)
        out.append(dict(fold=fold,subset_seed=seed,ratio=ratio,fit_n=len(idx),validation_n=len(va),
                        fit_mae_kp=np.mean(abs(model.predict(tx)-y[idx])),
                        validation_mae_kp=np.mean(abs(p[:len(va)]-y[va])),
                        test_replay_max_abs_kp=np.max(abs(p[len(va):]-prior.predicted))))
    return pd.DataFrame(out)


def plots(m,c):
    p=m.query('cap==704 and rule=="fixed"')
    fig,ax=plt.subplots(1,2,figsize=(10,4))
    labels={'physical':'Physical','flat_mlp':'Flat MLP','rf':'RF'}
    for model,g in p.query('condition=="real_only"').groupby('model'):
        ax[0].plot(g.ratio,g.batch_mae,'o-',label=labels[model])
    ax[0].set(xlabel='Visible real labels (%)',ylabel='Batch-equal MAE (kp)',title='Real-only learning curves')
    ax[0].set_xticks([25,50,100]);ax[0].legend(frameon=False)
    s=c.query('cap==704 and rule=="fixed" and contrast in ["pseudo_25","pseudo_100","pseudo_density_interaction"]')
    for i,row in enumerate(s.itertuples()):
        ax[1].errorbar(row.delta,i,xerr=[[row.delta-row.ci_l],[row.ci_u-row.delta]],fmt='o',capsize=4,color='#a6382b')
    ax[1].set_yticks(range(3),['25% pseudo effect','100% pseudo effect','25% minus 100% effect'])
    ax[1].axvline(0,linestyle='--',color='#888888')
    ax[1].set(xlabel='Paired ΔMAE (kp), descriptive 95% interval',title='Pseudo supervision at the endpoints')
    for axis in ax:
        axis.grid(alpha=.15)
    fig.suptitle('EXP-X10 · fixed step 704 · previously viewed outer tests',fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUT/'learning_curves.png',dpi=180)
    plt.close(fig)


def main():
    frames,seals=load()
    frames.update(student_analysis(frames['predictions']))
    frames.update(teacher_analysis(frames['teacher_diagnostics']))
    with threadpool_limits(limits=1):
        frames['rf_fit_validation']=rf_diagnostics(read(OUT/'label_subsets.csv'),frames['predictions'])
    for name,frame in frames.items():
        with (OUT/f'{name}.csv').open('x',encoding='utf-8',newline='') as fp:
            frame.to_csv(fp,index=False)
    plots(frames['metrics'],frames['contrasts'])
    v.write_json(OUT/'complete.json',{'experiment':'EXP-X10','neural_runs':270,'checkpoints':1080,'predictions':87639,
                 'rf_new':30,'rf_reused':5,'protocol_sha256':v.digest(OUT/'protocol.json'),
                 'summarizer_sha256':v.digest(Path(__file__)),
                 'files_sha256':core.seal_files([*seals,*[OUT/f'{n}.csv' for n in frames],OUT/'learning_curves.png'],OUT)})
    print(frames['metrics'].query('cap==704 and rule=="fixed"').to_string(index=False))
    print(frames['contrasts'].query('cap==704 and rule=="fixed"').to_string(index=False))
    print(frames['teacher_metrics'].to_string(index=False))


if __name__=='__main__':
    main()
