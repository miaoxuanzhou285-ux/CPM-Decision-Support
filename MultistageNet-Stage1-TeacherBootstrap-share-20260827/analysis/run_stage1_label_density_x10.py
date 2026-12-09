"""EXP-X10 nested label-density learning curve and endpoint Bootstrap comparison."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import run_stage1_exp_x07 as core

v, b = core.v02, core.bridge
OUT = core.OLD.with_name('stage1_label_density_x10')
SUBSET_SEEDS = (202611301, 202611302, 202611303)
RATIOS = (25, 50, 100)
N_STEPS, SUB_BATCH, VALID_EVERY = 704, 32, 8
SAVE_AT = (80, 704)


def write_json(path, obj):
    v.write_json(path, obj)


def read_csv(path):
    return core.read_csv(path)


def group_prefix(cohort, fit, fold, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, fold]))
    groups = cohort.iloc[fit].groupby('Batch_ID').groups
    first, remaining = [], []
    for ids in groups.values():
        perm = rng.permutation(ids.to_numpy())
        first.append(int(perm[0]))
        remaining.extend(((j+.5)/max(1,len(perm)-1), rng.random(), int(ix)) for j,ix in enumerate(perm[1:]))
    order = first + [ix for _,_,ix in sorted(remaining)]
    subsets = {}
    for ratio in (25,50):
        n = (ratio*len(fit)+50)//100
        assert n>=len(first) and n>=SUB_BATCH
        subsets[ratio] = np.sort(order[:n])
    assert set(subsets[25]) < set(subsets[50]) < set(fit)
    return subsets


def make_manifests(dataset, parts):
    machine,cohort,_,stages,*_=dataset
    subsets, pools = [], []
    for fold,fit,val,test,cross in parts:
        ref=read_csv(core.OLD/f'fold_{fold}/pseudo_manifest.csv')
        b.validate_manifest(ref,cohort,fit,cross,machine,fold)
        assert len(ref)==3000 and not ref.Batch_ID.isin(cohort.Batch_ID.iloc[np.r_[val,test]]).any()
        pools.append(ref[['fold','row_idx','Batch_ID','crossfit_fold']])
        for seed in (-1,*SUBSET_SEEDS):
            portions={100:fit} if seed==-1 else group_prefix(cohort,fit,fold,seed)
            for ratio,idx in portions.items():
                chosen=cohort.iloc[idx][['tablet_label_id','row_idx','Batch_ID']].assign(
                    fold=fold,subset_seed=seed,ratio=ratio,cohort_index=idx,crossfit_fold=cross[idx])
                assert set(chosen.Batch_ID)==set(cohort.Batch_ID.iloc[fit])
                assert not chosen.tablet_label_id.isin(cohort.tablet_label_id.iloc[np.r_[val,test]]).any()
                assert set(chosen.crossfit_fold)=={1,2,3,4}
                subsets.append(chosen)
    return pd.concat(subsets,ignore_index=True),pd.concat(pools,ignore_index=True)


def freeze(dataset, parts):
    core.check_frozen()
    for folder in (core.OUT, core.OLD.with_name('stage1_physical_budget_time_axis_x08'),
                   core.OLD.with_name('stage1_rf_stage_inputs_x09')):
        seal=core.read_json(folder/'complete.json')
        core.check_hashes(folder,seal['files_sha256'])
    chosen,pools=make_manifests(dataset,parts)
    OUT.mkdir(exist_ok=False)
    chosen.to_csv(OUT/'label_subsets.csv',index=False)
    pools.to_csv(OUT/'candidate_pools.csv',index=False)
    sources=dict(core.read_json(core.OUT/'protocol.json')['source_sha256'])
    sources.update(core.seal_files([Path(__file__),core.OUT/'protocol.json',
                    core.OLD.with_name('stage1_physical_budget_time_axis_x08')/'protocol.json',
                    core.OLD.with_name('stage1_rf_stage_inputs_x09')/'complete.json'],core.ROOT))
    protocol={
        'experiment':'EXP-X10','scope':'exploratory on previously viewed outer test',
        'folds':core.FOLDS,'subset_seeds':SUBSET_SEEDS,'optimization_seeds':v.SEEDS,
        'label_ratios':RATIOS,'common_batch_coverage':'one random label per Batch, then seeded stratified priority',
        'label_count':'round half up within each fold',
        'neural':{'updates':N_STEPS,'real_rows_per_step':SUB_BATCH,'pseudo_rows_per_step':SUB_BATCH,
                  'sampling':'independent uniform draws without replacement within each step, may repeat across steps',
                  'validation_interval':VALID_EVERY,'early_stop':False,'selection_atol':1e-4,
                  'checkpoints':SAVE_AT,'optimizer':'Adam lr=.0015 wd=.0001',
                  'models':['physical','flat_mlp'],'pseudo_physical_ratios':[25,100]},
        'teacher':'30 Batch bootstrap draws, HGB/RF x2, median; fixed four inner folds, dual q75 and original 1x weight',
        'diagnostics':'visible fit cross-fit, common validation and test from separate all-visible bootstrap; '
                      'full pseudo manifest and full cross-fit fit predictions reused; full benchmark recomputed to verify test',
        'reuse':'full RF from v0.2/X09 after exact source/key checks; all neural refit for fixed real minibatch size',
        'planned':{'neural_runs':270,'rf_new':30,'rf_reused':5,'workers':12,
                   'estimated_single_thread_minutes':[160,260]},
        'vote':'100% shared across all three label-subset repetitions; no duplicate training',
        'primary':'fixed 704 steps; equal Batch MAE; paired Batch bootstrap 10000 seed 20261124; '
                  'sample MAE and seed-and-subset mean pooled R2; other snapshots separate',
        'source_sha256':sources,
        'manifest_sha256':core.seal_files([OUT/'label_subsets.csv',OUT/'candidate_pools.csv'],OUT),
    }
    write_json(OUT/'protocol.json',protocol)
    (OUT/'protocol.sha256').write_text(v.digest(OUT/'protocol.json')+'\n',encoding='ascii')
    print('EXP-X10 frozen; 270 neural / 30 new RF / 5 reused RF',flush=True)


def check():
    assert v.digest(OUT/'protocol.json')==(OUT/'protocol.sha256').read_text().strip()
    p=core.read_json(OUT/'protocol.json')
    core.check_hashes(core.ROOT,p['source_sha256'])
    core.check_hashes(OUT,p['manifest_sha256'])
    return p


def teacher(dataset, part, idx, ratio, dest, pool, px):
    _,cohort,x,*_=dataset
    fold,fit,val,test,cross=part
    y=cohort.Target_Hardness.to_numpy()
    groups=cohort.Batch_ID.to_numpy()
    assert set(idx)<=set(fit) and not set(groups[idx]) & set(groups[np.r_[val,test]])
    old=core.OLD/f'fold_{fold}'
    meta=pool.copy()
    records, provenance = [], []
    if ratio==100:
        legacy=read_csv(old/'pseudo_manifest.csv')
        pd.testing.assert_frame_equal(meta,legacy[meta.columns])
        meta=legacy
        honest=read_csv(old/'crossfit_real_predictions.csv')
        assert set(honest.tablet_label_id)==set(cohort.tablet_label_id.iloc[idx])
        records.append(honest.assign(role='visible_fit_crossfit'))
        provenance=core.read_json(old/'teacher_audit.json')['splits'][:4]
    else:
        for inner in range(1,5):
            fit_idx=idx[cross[idx]!=inner]
            held=idx[cross[idx]==inner]
            pool_at=np.flatnonzero(meta.crossfit_fold.to_numpy()==inner)
            assert not set(groups[fit_idx])&set(groups[held])
            assert not set(groups[fit_idx])&set(meta.Batch_ID.iloc[pool_at])
            seed=v.TEACHER_SEED+1000*fold+100*inner
            qx=np.concatenate([px[pool_at],x[held]])
            med,spread,disagree,draws=v.bootstrap(x[fit_idx],y[fit_idx],groups[fit_idx],qx,seed)
            k=len(pool_at)
            for col,array in [('y_pseudo',med),('spread',spread),('disagreement',disagree)]:
                meta.loc[pool_at,col]=array[:k]
            records.append(cohort.iloc[held][['tablet_label_id','Batch_ID','Target_Hardness']].assign(
                predicted=med[k:],spread=spread[k:],disagreement=disagree[k:],crossfit_fold=inner,role='visible_fit_crossfit'))
            provenance.append({'crossfit_fold':inner,'train_label_ids':cohort.tablet_label_id.iloc[fit_idx].tolist(),
                               'query_batches':sorted(set(groups[held].tolist())),'draws':draws})
        gate=meta.disagreement.le(meta.disagreement.quantile(.75))&meta.spread.le(meta.spread.quantile(.75))
        scale=max(meta.loc[gate,'spread'].median(),1e-8)
        meta['gate_retained']=gate
        meta['reliability_weight']=.5/(1+(meta.spread/scale)**2)
        meta['full_weight']=meta.reliability_weight.where(gate,0)
        meta['teacher_members']=60
    benchmark=np.r_[val,test]
    pred,spread,disagree,draws=v.bootstrap(x[idx],y[idx],groups[idx],x[benchmark],v.TEACHER_SEED+1000*fold)
    if ratio==100:
        prior=read_csv(core.OLD/'predictions.csv').query('fold==@fold and model=="bootstrap_teacher"')
        pd.testing.assert_frame_equal(cohort.iloc[test][['tablet_label_id','Batch_ID']].reset_index(drop=True),
                                      prior[['tablet_label_id','Batch_ID']].reset_index(drop=True))
        np.testing.assert_allclose(pred[len(val):],prior.predicted,rtol=0,atol=1e-12)
        pred[len(val):]=prior.predicted.to_numpy()
    records.append(cohort.iloc[benchmark][['tablet_label_id','Batch_ID','Target_Hardness']].assign(
        predicted=pred,spread=spread,disagreement=disagree,role=np.repeat(['validation','test'],[len(val),len(test)])))
    assert np.isfinite(meta[['y_pseudo','spread','disagreement','full_weight']]).all().all()
    assert meta.gate_retained.sum()>=32
    meta.to_csv(dest/'pseudo_manifest.csv',index=False)
    pd.concat(records,ignore_index=True).to_csv(dest/'teacher_diagnostics.csv',index=False)
    write_json(dest/'teacher_audit.json',{'inner':provenance,'all_visible_label_ids':cohort.tablet_label_id.iloc[idx].tolist(),
                                         'all_visible_draws':draws,'reused_full_pool':ratio==100})
    print(f'{dest}: Teacher complete, kept={meta.gate_retained.sum()}',flush=True)
    return meta


def trajectory(model, arrays, full, seed):
    fx,fy,vx,vy,px,py,pw=arrays
    rng=np.random.default_rng(seed)
    p_rng=np.random.default_rng(10000+seed)
    opt=torch.optim.Adam(model.parameters(),lr=.0015,weight_decay=1e-4)
    best=np.inf
    r_count=np.zeros(len(fx),dtype=np.int64)
    p_count=np.zeros(len(px),dtype=np.int64)
    weight=0.
    history,snapshots=[],{}
    terms=np.zeros(2)
    for step in range(1,N_STEPS+1):
        model.train()
        ri=rng.choice(len(fx),SUB_BATCH,replace=False)
        bx,by=fx[ri],fy[ri]
        w=torch.ones(SUB_BATCH)
        r_count[ri]+=1
        if full:
            pi=p_rng.choice(len(px),SUB_BATCH,replace=False)
            p_count[pi]+=1
            bx,by,w=torch.cat((bx,px[pi])),torch.cat((by,py[pi])),torch.cat((w,pw[pi]))
            weight+=float(pw[pi].sum())
        opt.zero_grad()
        residual=(model(bx).reshape(-1)-by).square()*w
        denom=w.sum()
        loss=residual.sum()/denom
        loss.backward()
        opt.step()
        parts=residual.detach()
        terms+=np.array([float(parts[:SUB_BATCH].sum()/denom),float(parts[SUB_BATCH:].sum()/denom)])
        if step%VALID_EVERY:
            continue
        model.eval()
        with torch.inference_mode():
            ve=model(vx).reshape(-1)-vy
            fe=model(fx).reshape(-1)-fy
            vmse=float(ve.square().mean())
            record={'updates':step,'validation_mse_scaled':vmse,'validation_mae_scaled':float(ve.abs().mean()),
                    'fit_mae_scaled':float(fe.abs().mean()),'training_loss_real':terms[0]/VALID_EVERY,
                    'training_loss_pseudo':terms[1]/VALID_EVERY,'visible_n':len(fx),
                    'real_exposures':int(r_count.sum()),'real_min_exposures':int(r_count.min()),
                    'real_max_exposures':int(r_count.max()),'real_distinct':int(np.count_nonzero(r_count)),
                    'pseudo_exposures':int(p_count.sum()),'pseudo_distinct':int(np.count_nonzero(p_count)),
                    'pseudo_cumulative_weight':weight}
        assert np.isfinite(list(record.values())).all()
        terms.fill(0)
        if b.validation_improved(vmse,best):
            best=vmse
            best_record=record
            best_state={k:t.detach().clone() for k,t in model.state_dict().items()}
        history.append({**record,'selected_step':best_record['updates']})
        if step in SAVE_AT:
            snapshots[step,'fixed']=record,{k:t.detach().clone() for k,t in model.state_dict().items()},r_count.copy()
            snapshots[step,'best']=best_record,best_state,None
    assert r_count.sum()==N_STEPS*SUB_BATCH and p_count.sum()==(N_STEPS*SUB_BATCH if full else 0)
    return history,snapshots


def run_ratio(dataset, spec, part, subset_seed, ratio, idx, pool, px, dest):
    _,cohort,x,_,slices,widths,_=dataset
    fold,_,val,test,_=part
    y=cohort.Target_Hardness.to_numpy()
    dest.mkdir(exist_ok=False)
    ps=teacher(dataset,part,idx,ratio,dest,pool,px)
    keep=ps.gate_retained.to_numpy()
    y_rows=cohort.iloc[test][['tablet_label_id','Batch_ID','Target_Hardness']]
    tx,query,pu=v.BASE.preprocess_fold(x[idx],x[np.r_[val,test]],px[keep])
    rf_seed=v.TEACHER_SEED+1000*fold+1
    if ratio==100:
        ref=read_csv(core.OLD/'predictions.csv').query('fold==@fold and model=="rf"').reset_index(drop=True)
        audited=read_csv(core.OLD.with_name('stage1_rf_stage_inputs_x09')/f'fold_{fold}'/'predictions.csv').query('cell=="full"').reset_index(drop=True)
        fields=['tablet_label_id','Batch_ID','Target_Hardness','predicted']
        pd.testing.assert_frame_equal(ref[fields],audited[fields])
        pd.testing.assert_frame_equal(ref[y_rows.columns],y_rows.reset_index(drop=True))
        rf_pred=ref.predicted.to_numpy()
    else:
        rf=v.legacy.rf_teacher(rf_seed).set_params(n_jobs=1).fit(tx,y[idx])
        rf_pred=rf.predict(query[len(val):])
    common={'fold':fold,'subset_seed':subset_seed,'ratio':ratio}
    preds=[y_rows.assign(**common,model='rf',condition='real_only',seed=-1,cap=0,rule='rf',predicted=rf_pred)]
    center,scale=y[idx].mean(),max(y[idx].std(),1e-6)
    def seq(a):
        return torch.tensor(v.BASE.to_multistage(a,slices,widths,v.SEQ),dtype=torch.float32)
    fx,vx,ex,pux=map(seq,(tx,query[:len(val)],query[len(val):],pu))
    fy,vy,py=[torch.tensor((a-center)/scale,dtype=torch.float32) for a in
              (y[idx],y[val],ps.loc[keep,'y_pseudo'].to_numpy())]
    pw=torch.tensor(ps.loc[keep,'reliability_weight'].to_numpy(),dtype=torch.float32)
    runs,curves,exposures=[],[],[]
    variants=[('physical',False),('flat_mlp',False)]+([('physical',True)] if ratio in (25,100) else [])
    for name,full in variants:
        for seed in v.SEEDS:
            v.BASE.set_seed(seed)
            model=core.fix.new_model(name,spec['model_design'][name],fx.shape[2])
            cond='full_pseudo' if full else 'real_only'
            meta={**common,'model':name,'condition':cond,'seed':seed}
            curve,snap=trajectory(model,(fx,fy,vx,vy,pux,py,pw),full,seed)
            curves.extend({**meta,**row,'target_std_kp':scale} for row in curve)
            for (cap,rule),(row,state,counts) in snap.items():
                path=dest/f'{name}_{int(full)}_{seed}_{cap}_{rule}.pt'
                torch.save(state,path)
                model.load_state_dict(state)
                model.eval()
                with torch.inference_mode():
                    pred=model(ex).reshape(-1).numpy()*scale+center
                    vmse=float((model(vx).reshape(-1)-vy).square().mean())
                assert abs(vmse-row['validation_mse_scaled'])<=1e-6
                key={**meta,'cap':cap,'rule':rule}
                preds.append(y_rows.assign(**key,predicted=pred))
                runs.append({**key,**row,'checkpoint':path.name,'checkpoint_sha256':v.digest(path),'target_std_kp':scale})
                if counts is not None:
                    exposures.append(cohort.iloc[idx][['tablet_label_id','Batch_ID']].assign(**key,exposures=counts))
            print(f'{dest}: {name}/{cond} optimization seed={seed} 704 steps complete',flush=True)
    for name,df in [('predictions',pd.concat(preds,ignore_index=True)),('runs',pd.DataFrame(runs)),
                    ('curves',pd.DataFrame(curves)),('real_exposure',pd.concat(exposures,ignore_index=True))]:
        df.to_csv(dest/f'{name}.csv',index=False)
    write_json(dest/'complete.json',{'neural_runs':len(variants)*len(v.SEEDS),'labels':len(idx),'rf_reused':ratio==100,
                                     'protocol_sha256':v.digest(OUT/'protocol.json'),
                                     'files_sha256':core.seal_files(sorted(dest.iterdir()),dest)})


def work(fold, seed):
    check()
    dataset=v.machine_and_labels()
    spec,parts=b.formal_evidence(dataset)
    part=parts[fold-1]
    machine,cohort,_,stages,*_=dataset
    pool=read_csv(OUT/'candidate_pools.csv').query('fold==@fold').reset_index(drop=True)
    built,px,*_=v.BASE.build_windows(pool,machine,stages,v.SEQ)
    pd.testing.assert_frame_equal(pool,built)
    assert not pool.row_idx.isin(cohort.row_idx.iloc[part[1]]).any()
    chosen=read_csv(OUT/'label_subsets.csv').query('fold==@fold and subset_seed==@seed')
    for ratio,group in chosen.groupby('ratio'):
        dest=OUT/f'f{fold}_s{seed}_r{ratio}'
        if (dest/'complete.json').is_file():
            core.check_hashes(dest,core.read_json(dest/'complete.json')['files_sha256'])
            continue
        idx=group.cohort_index.to_numpy()
        np.testing.assert_array_equal(group.tablet_label_id,cohort.tablet_label_id.iloc[idx])
        run_ratio(dataset,spec,part,seed,ratio,idx,pool,px,dest)


def run_all():
    p=check()
    jobs=[(f,s) for f in core.FOLDS for s in (*SUBSET_SEEDS,-1)]
    def launch(job):
        fold,seed=job
        with (OUT/f'worker_f{fold}_s{seed}.log').open('x',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,'-B','-u',str(Path(__file__).resolve()),'worker',
                                  '--fold',str(fold),'--subset-seed',str(seed)],stdout=log,stderr=subprocess.STDOUT,
                                  creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        print(f'fold={fold} subset={seed} exit={result.returncode}',flush=True)
        return result.returncode
    with ThreadPoolExecutor(max_workers=p['planned']['workers']) as executor:
        status=list(executor.map(launch,jobs))
    if any(status):
        raise SystemExit(1)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','run','worker'))
    cli.add_argument('--fold',type=int,choices=core.FOLDS)
    cli.add_argument('--subset-seed',type=int,choices=(*SUBSET_SEEDS,-1))
    args=cli.parse_args()
    if args.mode=='run':
        run_all()
        return
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if args.mode=='worker':
            work(args.fold,args.subset_seed)
        else:
            dataset=v.machine_and_labels()
            _,parts=b.formal_evidence(dataset)
            freeze(dataset,parts)


if __name__=='__main__':
    main()
