"""EXP-X11 structural comparison with the frozen X10 full-label training loop."""

import argparse
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import run_stage1_label_density_x10 as x10

core, v, b = x10.core, x10.v, x10.b
OUT = core.OLD.with_name('stage1_structure_long_budget_x11')
RANDOM = tuple(f'random_{s}' for s in v.GROUP_SEEDS)
NEW = (*RANDOM, 'flat_mlp', 'single_stream')
NEURAL = ('physical', *NEW)
TREES = ('hgb', 'rf', 'bootstrap_teacher')
CAPS = x10.SAVE_AT
READ = x10.read_csv


def selected_source(fold):
    return x10.OUT/f'f{fold}_s-1_r100'


def same(a,b,columns):
    pd.testing.assert_frame_equal(a[columns].reset_index(drop=True),b[columns].reset_index(drop=True))


def inputs(dataset, part, from_report=False):
    machine,cohort,x,stages,slices,widths,_=dataset
    fold,fit,val,test,_=part
    source=selected_source(fold)
    src=READ(source/'pseudo_manifest.csv')
    old=READ(core.OLD/f'fold_{fold}'/'pseudo_manifest.csv')
    same(src,old,old.columns)
    meta,px,sha=b.load_pseudo(machine,cohort,stages,part)
    y=cohort.Target_Hardness.to_numpy()
    if from_report:
        # Independent fit-only transform for checkpoint replay.
        from sklearn.impute import SimpleImputer
        from sklearn.preprocessing import StandardScaler
        imputer=SimpleImputer(keep_empty_features=True).fit(x[fit])
        train=imputer.transform(x[fit])
        scaler=StandardScaler().fit(train)
        fx,joined,px=map(scaler.transform,(train,imputer.transform(x[np.r_[val,test]]),imputer.transform(px)))
    else:
        fx,joined,px=v.BASE.preprocess_fold(x[fit],x[np.r_[val,test]],px)
    def seq(a):
        return torch.tensor(v.BASE.to_multistage(a,slices,widths,v.SEQ),dtype=torch.float32)
    fx,vx,tx,px=map(seq,(fx,joined[:len(val)],joined[len(val):],px))
    center,scale=y[fit].mean(),max(y[fit].std(),1e-6)
    fy,vy,py=[torch.tensor((a-center)/scale,dtype=torch.float32)
              for a in (y[fit],y[val],meta.y_pseudo.to_numpy())]
    pw=torch.tensor(meta.reliability_weight.to_numpy(),dtype=torch.float32)
    rows=cohort.iloc[test][['tablet_label_id','Batch_ID','Target_Hardness']]
    return (fx,fy,vx,vy,px,py,pw),tx,meta,center,scale,rows,sha


def model_arrays(base,tx,spec):
    fx,fy,vx,vy,px,py,pw=base
    if 'permutation' not in spec:
        return base,tx
    perm=spec['permutation']
    return (fx[:,:,perm],fy,vx[:,:,perm],vy,px[:,:,perm],py,pw),tx[:,:,perm]


def predict_checkpoint(model, base, tx, center, scale):
    fx,fy,vx,vy,px,py,pw=base
    model.eval()
    with torch.inference_mode():
        pred=model(tx).reshape(-1).numpy()*scale+center
        ve=model(vx).reshape(-1)-vy
        fe=model(fx).reshape(-1)-fy
        pe=torch.cat([model(x).reshape(-1) for x in px.split(128)])-py
        stats={'validation_mse_scaled':float(ve.square().mean()),
               'fit_mae_kp':float(fe.abs().mean())*scale,'validation_mae_kp':float(ve.abs().mean())*scale,
               'teacher_mae_kp':float(pe.abs().mean())*scale,
               'teacher_weighted_mae_kp':float((pe.abs()*pw).sum()/pw.sum())*scale}
    assert np.isfinite(pred).all() and np.isfinite(list(stats.values())).all()
    return pred,stats


def verify_source(dataset,spec,parts):
    previous=x10.check()
    n=previous['neural']
    assert n['updates']==704 and n['checkpoints']==[80,704] and n['real_rows_per_step']==n['pseudo_rows_per_step']==32
    assert n['validation_interval']==8 and not n['early_stop'] and n['selection_atol']==1e-4
    assert previous['optimization_seeds']==list(v.SEEDS) and previous['folds']==list(core.FOLDS)
    assert x10.N_STEPS==704 and x10.SUB_BATCH==32 and x10.VALID_EVERY==8
    assert len(RANDOM)==5 and all(spec['model_design'][m]['parameter_count']==83513 for m in NEURAL[:6])
    seal=core.read_json(x10.OUT/'complete.json')
    core.check_hashes(x10.OUT,seal['files_sha256'])
    independent=core.read_json(x10.OUT/'independent_verification.json')
    assert independent['fixed704_checkpoints_replayed']==270 and seal['neural_runs']==270
    assert seal['protocol_sha256']==v.digest(x10.OUT/'protocol.json')
    labels=READ(x10.OUT/'label_subsets.csv')
    references=READ(core.OLD/'predictions.csv').query('model in @TREES')
    assert len(references)==1179
    receipt,diag=[],[]
    for part in parts:
        fold,fit,_,test,_=part
        full=labels.query('fold==@fold and ratio==100 and subset_seed==-1')
        np.testing.assert_array_equal(full.cohort_index,fit)
        dest=selected_source(fold)
        done=core.read_json(dest/'complete.json')
        assert done['protocol_sha256']==seal['protocol_sha256'] and done['labels']==len(fit)
        core.check_hashes(dest,done['files_sha256'])
        raw,tx,meta,center,scale,rows,pseudo_hash=inputs(dataset,part,True)
        full_ps=READ(dest/'predictions.csv').query('model=="physical" and condition=="full_pseudo"')
        runs=READ(dest/'runs.csv').query('model=="physical" and condition=="full_pseudo"')
        assert len(runs)==12 and len(full_ps)==12*len(rows)
        mx=mv=0.
        model=core.fix.new_model('physical',spec['model_design']['physical'],tx.shape[2])
        for r in runs.itertuples(index=False):
            key=full_ps.query('cap==@r.cap and rule==@r.rule and seed==@r.seed')
            same(key,rows,rows.columns)
            model.load_state_dict(torch.load(dest/r.checkpoint,map_location='cpu',weights_only=True))
            pred,diag_stats=predict_checkpoint(model,raw,tx,center,scale)
            mx=max(mx,float(np.max(abs(pred-key.predicted.to_numpy()))))
            mv=max(mv,abs(diag_stats['validation_mse_scaled']-r.validation_mse_scaled))
            assert r.real_exposures==r.pseudo_exposures==32*r.updates
            diag.append({'fold':fold,'model':'physical','seed':r.seed,'cap':r.cap,'rule':r.rule,**diag_stats})
        assert mx<=1e-6 and mv<=1e-6
        for _,tree in references.query('fold==@fold').groupby('model'):
            same(tree,rows,rows.columns)
            assert tree.seed.eq(-1).all()
        teacher=READ(dest/'teacher_diagnostics.csv').query('role=="test"')
        rf=READ(dest/'predictions.csv').query('model=="rf"')
        cols=[*rows.columns,'predicted']
        same(teacher,references.query('fold==@fold and model=="bootstrap_teacher"'),cols)
        same(rf,references.query('fold==@fold and model=="rf"'),cols)
        receipt.append(dict(fold=fold,fit=len(fit),test=len(test),retained=len(meta),pseudo_sha256=pseudo_hash,
                            physical_prediction_difference_kp=mx,physical_validation_difference=mv))
        v.note(f'X11 fold {fold} reuse verified: Physical max prediction Δ={mx:.3g}, validation Δ={mv:.3g}')
    return previous,receipt,pd.DataFrame(diag)


def freeze(dataset,spec,parts):
    previous,receipt,diag=verify_source(dataset,spec,parts)
    sources=dict(previous['source_sha256'])
    paths=[Path(__file__),x10.OUT/'protocol.json',x10.OUT/'complete.json',x10.OUT/'independent_verification.json',
           x10.OUT/'label_subsets.csv',x10.OUT/'candidate_pools.csv',x10.OUT/'runs.csv',
           x10.OUT/'curves.csv',x10.OUT/'predictions.csv',x10.OUT/'contrasts.csv']
    paths += [selected_source(f)/'complete.json' for f in core.FOLDS]
    sources.update(core.seal_files(paths,core.ROOT))
    OUT.mkdir(exist_ok=False)
    diag.to_csv(OUT/'physical_reuse_diagnostics.csv',index=False)
    p={'experiment':'EXP-X11','decision':'D11','date':'2026-11-30 Asia/Shanghai',
       'scope':'exploratory structural sensitivity on previously viewed tests',
       'training':'unchanged X10 trajectory function; 100% labels, full pseudo 1x',
       'neural':previous['neural'],'folds':core.FOLDS,'seeds':v.SEEDS,'random_group_seeds':v.GROUP_SEEDS,
       'new_arms':NEW,'reused_arms':['physical',*TREES],'workers':5,
       'primary':'fixed 704; Physical minus mean of the five separate Random-group absolute errors per Batch',
       'secondary':'fixed 80 and both validation caps; same-rule long minus short H2 differences, paired on Batch',
       'ci':'10000 paired Batch bootstrap draws, seed 20261124','diagnostics':'eval, all visible fit, all retained pseudo windows with frozen weights, and validation',
       'reuse_receipt':receipt,'source_sha256':sources,'artifact_sha256':core.seal_files([OUT/'physical_reuse_diagnostics.csv'],OUT)}
    v.write_json(OUT/'protocol.json',p)
    (OUT/'protocol.sha256').write_text(v.digest(OUT/'protocol.json')+'\n',encoding='ascii')
    v.note('X11 frozen; 105 new trajectories, 15 Physical trajectories and three tree baselines eligible for reuse')


def check():
    assert v.digest(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text(encoding='ascii').strip()
    p=core.read_json(OUT/'protocol.json')
    core.check_hashes(core.ROOT,p['source_sha256'])
    core.check_hashes(OUT,p['artifact_sha256'])
    return p


def run_fold(dataset,spec,part,attempt=1):
    p=check()
    fold=part[0]
    out=OUT/f'fold_{fold}'
    out.mkdir(exist_ok=True)
    raw,tx,meta,center,scale,rows,_=inputs(dataset,part)
    for name in NEW:
        design=spec['model_design'][name]
        base,query=model_arrays(raw,tx,design)
        for seed in v.SEEDS:
            dest=out/f'{name}_s{seed}'
            if (dest/'complete.json').exists():
                core.check_hashes(dest,core.read_json(dest/'complete.json')['files_sha256'])
                continue
            if dest.exists():
                # Partial attempts remain addressable without overwriting their artifacts.
                dest=out/f'{name}_s{seed}_attempt_{attempt}'
            dest.mkdir(exist_ok=False)
            v.BASE.set_seed(seed)
            model=core.fix.new_model(name,design,query.shape[2])
            assert v.legacy.count_parameters(model)==design['parameter_count']
            started=time.perf_counter()
            history,snap=x10.trajectory(model,base,True,seed)
            elapsed=time.perf_counter()-started
            key={'fold':fold,'model':name,'seed':seed}
            predictions,runs,exposures=[],[],[]
            for (cap,rule),(stat,state,counts) in snap.items():
                ck=dest/f'{cap}_{rule}.pt'
                torch.save(state,ck)
                model.load_state_dict(state)
                pred,observed=predict_checkpoint(model,base,query,center,scale)
                assert abs(observed['validation_mse_scaled']-stat['validation_mse_scaled'])<=core.MSE_ATOL
                ident={**key,'cap':cap,'rule':rule}
                predictions.append(rows.assign(**ident,predicted=pred))
                runs.append({**ident,**stat,**observed,'parameter_count':design['parameter_count'],
                             'training_seconds':elapsed,'target_std_kp':scale,'checkpoint':ck.name,'checkpoint_sha256':v.digest(ck)})
                if counts is not None:
                    fit=part[1]
                    fit_rows=dataset[1].iloc[fit][['tablet_label_id','Batch_ID']]
                    exposures.append(fit_rows.assign(**ident,exposures=counts))
            for file,frame in [('runs',pd.DataFrame(runs)),('predictions',pd.concat(predictions)),
                               ('curves',pd.DataFrame(history).assign(**key,target_std_kp=scale)),
                               ('real_exposure',pd.concat(exposures))]:
                frame.to_csv(dest/f'{file}.csv',index=False)
            v.write_json(dest/'complete.json',{'fold':fold,'model':name,'seed':seed,'updates':704,
                         'parameter_count':design['parameter_count'],'protocol_sha256':v.digest(OUT/'protocol.json'),
                         'files_sha256':core.seal_files(sorted(dest.iterdir()),dest)})
            v.note(f'X11 fold={fold} {name} seed={seed} 704 complete in {elapsed:.1f}s')


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument('mode',choices=('freeze','fold'))
    a.add_argument('--fold',type=int,choices=core.FOLDS,default=1)
    a.add_argument('--attempt',type=int,default=1)
    args=a.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        dataset=v.machine_and_labels()
        protocol,parts=b.formal_evidence(dataset)
        if args.mode=='freeze':
            freeze(dataset,protocol,parts)
        else:
            run_fold(dataset,protocol,parts[args.fold-1],args.attempt)


if __name__=='__main__':
    main()
