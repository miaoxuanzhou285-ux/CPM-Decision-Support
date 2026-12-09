"""EXP-X08 corrected Physical budget bridge and EXP-X09 RF input ablation."""

import argparse
import platform
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import run_stage1_exp_x07 as core

v02, bridge, root = core.v02, core.bridge, core.ROOT
X08 = core.OLD.with_name('stage1_physical_budget_time_axis_x08')
X09 = core.OLD.with_name('stage1_rf_stage_inputs_x09')
CAPS = bridge.CAPS
RF_ARMS = {
    'press': ('Stage3',),
    'blender_press': ('Stage2', 'Stage3'),
    'full': ('Stage1', 'Stage2', 'Stage3'),
    'feeder_blender': ('Stage1', 'Stage2'),
}


def freeze(dataset, protocol, parts):
    core.check_frozen()
    seal = core.read_json(core.OUT / 'complete.json')
    core.check_hashes(core.OUT, seal['files_sha256'])
    sources = dict(core.read_json(core.OUT / 'protocol.json')['source_sha256'])
    extra = [Path(__file__), Path(__file__).with_name('summarize_stage1_x08_x09.py'),
             core.OUT / 'protocol.json', core.OUT / 'complete.json', core.OUT / 'validation_curves.csv',
             core.OUT / 'independent_verification.json', bridge.OUT / 'protocol.json']
    sources.update(core.seal_files(extra, root))
    machine, cohort, _, stages, _, _, _ = dataset
    diag = []
    for part in parts:
        fold, fit, *_ = part
        pseudo, _, _ = bridge.load_pseudo(machine, cohort, stages, part)
        diag.extend(cohort.iloc[fit][['row_idx','Batch_ID','tablet_label_id']].assign(fold=fold, role='fit').to_dict('records'))
        take = np.linspace(0, len(pseudo) - 1, 256, dtype=int)
        diag.extend(pseudo.iloc[take][['row_idx','Batch_ID']].assign(fold=fold, role='pseudo').to_dict('records'))
    pd_diag = pd.DataFrame(diag)
    pd_diag['tablet_label_id'] = pd_diag.tablet_label_id.astype('Int64')
    for out, exp, design in [
        (X08, 'EXP-X08', {'cells': bridge.CELLS, 'checkpoint_rules': ['fixed', 'validation_best'],
                          'seeds': v02.SEEDS, 'caps': CAPS, 'validation_interval': 8, 'early_stopping': False,
                          'validation_replacement_tolerance': bridge.TOLERANCE, 'pseudo_multiplier': 1,
                          'diagnostics': 'all ordered fit; 256 equally spaced rows of ordered retained pool per fold'}),
        (X09, 'EXP-X09', {'inputs': RF_ARMS, 'variable_order': stages, 'validation_tuning': False,
                          'rf': v02.legacy.rf_teacher(0).set_params(n_jobs=1).get_params(),
                          'seed_rule': 'TEACHER_SEED + 1000*fold + 1', 'full_baseline': 'verify refit then reuse v0.2 rows'}),
    ]:
        out.mkdir(exist_ok=False)
        if out == X08:
            pd_diag.to_csv(out/'diagnostic_windows.csv', index=False)
        config = {'experiment':exp, 'scope':'exploratory on previously viewed outer tests', 'source_sha256':sources,
                  'v02_protocol':str((core.OLD/'protocol.json').relative_to(root)), 'design':design,
                  'environment':{'python':platform.python_version(),'torch':str(torch.__version__),
                                 'numpy':np.__version__, 'sklearn':core.sklearn.__version__, 'pandas':pd.__version__,
                                 'threads':1},
                  'evaluation':'batch equal MAE, sample MAE, pooled by seed R2; paired 10000 Batch bootstrap seed 20261124'}
        if out == X08:
            config['diagnostic_sha256'] = v02.digest(out/'diagnostic_windows.csv')
        v02.write_json(out/'protocol.json',config)
        (out/'protocol.sha256').write_text(v02.digest(out/'protocol.json')+'\n',encoding='ascii')
    v02.note('EXP-X08 and EXP-X09 frozen')


def check(out):
    assert v02.digest(out/'protocol.json') == (out/'protocol.sha256').read_text().strip()
    spec=core.read_json(out/'protocol.json')
    core.check_hashes(root,spec['source_sha256'])
    if out == X08:
        assert v02.digest(out/'diagnostic_windows.csv') == spec['diagnostic_sha256']
    return spec


def trajectory(model, fx, fy, vx, vy, px, py, pw, diag_x, diag_y, diag_w, seed):
    """X03 optimizer and selection with read-only observations and endpoint snapshots."""
    real_rng, pseudo_rng = np.random.default_rng(seed), np.random.default_rng(10000+seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0015, weight_decay=1e-4)
    count = np.zeros(len(pw),dtype=int)
    weight_total, step, real_total = 0., 0, 0
    best_loss = np.inf
    batch_rows, epochs, checkpoints = [], [], {}
    for epoch in range(1,89):
        model.train()
        order=real_rng.permutation(len(fx))
        for start in range(0,len(order),v02.BATCH_SIZE):
            ri=order[start:start+v02.BATCH_SIZE]
            bx,by,w=fx[ri],fy[ri],torch.ones(len(ri))
            if len(pw):
                pi=pseudo_rng.choice(len(pw),min(32,len(pw)),replace=False)
                bx,by,w=torch.cat((bx,px[pi])),torch.cat((by,py[pi])),torch.cat((w,pw[pi]))
                count[pi]+=1
                weight_total+=float(pw[pi].sum())
            optimizer.zero_grad()
            weighted=(model(bx).reshape(-1)-by).square()*w
            denom=w.sum()
            loss=weighted.sum()/denom
            assert torch.isfinite(loss)
            loss.backward()
            optimizer.step()
            step+=1
            real_total+=len(ri)
            real_sq,pseudo_sq=weighted.detach().split([len(ri),len(w)-len(ri)])
            batch_rows.append(dict(updates=step,epoch=epoch,real_count=len(ri),pseudo_count=len(pseudo_sq),
                                   real_weight=len(ri),pseudo_weight=float(w[len(ri):].sum()),
                                   real_weighted_sse=float(real_sq.sum()),pseudo_weighted_sse=float(pseudo_sq.sum()),
                                   loss_real=float(real_sq.sum()/denom),loss_pseudo=float(pseudo_sq.sum()/denom),
                                   objective=float(loss.detach())))
        model.eval()
        with torch.inference_mode():
            ve=model(vx).reshape(-1)-vy
            fe=model(fx).reshape(-1)-fy
            de=model(diag_x).reshape(-1)-diag_y
            vmse=float(ve.square().mean())
            stats=dict(epoch=epoch,updates=step,validation_mse_scaled=vmse,
                       validation_mae_scaled=float(ve.abs().mean()),fit_diag_mse_scaled=float(fe.square().mean()),
                       fit_diag_mae_scaled=float(fe.abs().mean()),teacher_diag_mse_scaled=float(de.square().mean()),
                       teacher_diag_mae_scaled=float(de.abs().mean()),
                       teacher_diag_weighted_mae_scaled=float((de.abs()*diag_w).sum()/diag_w.sum()),
                       real_exposures=real_total,pseudo_exposures=int(count.sum()),
                       pseudo_distinct_exposed=int(np.count_nonzero(count)),pseudo_cumulative_weight=weight_total)
        assert np.isfinite(list(stats.values())).all()
        if bridge.validation_improved(vmse,best_loss):
            best_loss=vmse
            best_stats=stats.copy()
            best_state={key: value.detach().clone() for key,value in model.state_dict().items()}
        epochs.append({**stats,'selected_updates':best_stats['updates']})
        if step in CAPS:
            checkpoints[step,'fixed']=(stats,{k:t.detach().clone() for k,t in model.state_dict().items()})
            checkpoints[step,'validation_best']=(best_stats,best_state)
    assert step==704
    assert np.array_equal(count,core.exposure_replay(seed,len(pw),step))
    return checkpoints,epochs,batch_rows


def budget_fold(dataset, protocol, part):
    machine, cohort, x, stages, slices, widths, _=dataset
    fold,fit,val,test,_=part
    pseudo, px, _=bridge.load_pseudo(machine,cohort,stages,part)
    diag=core.read_csv(X08/'diagnostic_windows.csv').query('fold == @fold')
    np.testing.assert_array_equal(diag.query('role == "fit"').row_idx,cohort.row_idx.iloc[fit])
    take=pseudo.reset_index().set_index('row_idx').loc[diag.query('role == "pseudo"').row_idx,'index'].to_numpy()
    y=cohort.Target_Hardness.to_numpy()
    center,scale=y[fit].mean(),y[fit].std()
    fx,qx,px=v02.BASE.preprocess_fold(x[fit],x[np.r_[val,test]],px)
    def seq(a):
        return torch.tensor(v02.BASE.to_multistage(a,slices,widths,v02.SEQ),dtype=torch.float32)
    fx,vx,tx,px=map(seq,(fx,qx[:len(val)],qx[len(val):],px))
    fy,vy,py=map(lambda a:torch.tensor((a-center)/scale,dtype=torch.float32),(y[fit],y[val],pseudo.y_pseudo.to_numpy()))
    pw=torch.tensor(pseudo.reliability_weight.to_numpy(),dtype=torch.float32)
    original=core.read_csv(core.OUT/'validation_curves.csv').query('fold == @fold and model == "physical"')
    out=X08/f'fold_{fold}'
    out.mkdir(exist_ok=False)
    pred, rows, curves, losses = [], [], [], []
    for cond in v02.PRIMARY:
        selection=slice(None) if cond==v02.PRIMARY[1] else slice(0,0)
        for seed in v02.SEEDS:
            start=time.perf_counter()
            v02.BASE.set_seed(seed)
            model=core.fix.new_model('physical',protocol['model_design']['physical'],fx.shape[2])
            snapshots, history, steps=trajectory(model,fx,fy,vx,vy,px[selection],py[selection],pw[selection],
                                                  px[take],py[take],pw[take],seed)
            old=original.query('condition == @cond and seed == @seed').sort_values('epoch').validation_mse_scaled.to_numpy()
            max_delta=float(np.max(abs(np.array([a['validation_mse_scaled'] for a in history[:len(old)]])-old)))
            assert max_delta <= core.MSE_ATOL,(fold,cond,seed,max_delta)
            key=dict(fold=fold,condition=cond,seed=seed)
            curves.extend({**key,'target_scale_kp':scale,**rec} for rec in history)
            losses.extend({**key,**rec} for rec in steps)
            assert np.allclose([r['objective'] for r in steps],[r['loss_real']+r['loss_pseudo'] for r in steps],atol=2e-6)
            for (budget,rule),(stats,state) in snapshots.items():
                cell=next(c for c,d in bridge.CELLS.items() if d==(cond,budget))
                meta={**key,'cell':cell,'budget':budget,'rule':rule}
                path=out/f'{cell}_{rule}_s{seed}.pt'
                torch.save(state,path)
                model.load_state_dict(state)
                model.eval()
                with torch.inference_mode():
                    replay_mse=float((model(vx).reshape(-1)-vy).square().mean())
                    assert abs(replay_mse-stats['validation_mse_scaled'])<=core.MSE_ATOL
                    p=model(tx).reshape(-1).numpy()*scale+center
                rows.append({**meta,**stats,'train_updates':704,'prefix_rows':len(old),'prefix_max_delta':max_delta,
                             'checkpoint':path.name,'checkpoint_sha256':v02.digest(path)})
                pred.append(cohort.iloc[test][['tablet_label_id','Batch_ID','Target_Hardness']].assign(**meta,predicted=p))
            v02.note(f'X08 fold={fold} {cond} seed={seed} 704 steps complete in {time.perf_counter()-start:.1f}s; X07 prefix diff={max_delta:.2g}')
    for name,data in [('predictions',pd.concat(pred,ignore_index=True)),('checkpoints',pd.DataFrame(rows)),
                      ('validation_and_diagnostics',pd.DataFrame(curves)),('step_losses',pd.DataFrame(losses))]:
        data.to_csv(out/f'{name}.csv',index=False)
    finish(out,dict(trajectories=6,checkpoints=24,predictions=sum(map(len,pred)),updates=6*704),X08)


def finish(out, counts, parent):
    v02.write_json(out/'complete.json',{**counts,'protocol_sha256':v02.digest(parent/'protocol.json'),
                                       'files_sha256':core.seal_files(sorted(out.iterdir()),out)})


def rf_fold(dataset, part):
    _,cohort,x,_,slices,_,_=dataset
    fold,fit,_,test,_=part
    y=cohort.Target_Hardness.to_numpy()
    y_test=cohort.iloc[test][['tablet_label_id','Batch_ID','Target_Hardness']]
    ref=core.read_csv(core.OLD/'predictions.csv').query('model == "rf" and fold == @fold').reset_index(drop=True)
    pd.testing.assert_frame_equal(ref[y_test.columns],y_test.reset_index(drop=True))
    boundaries=dict(zip(v02.STAGES,slices,strict=True))
    seed=v02.TEACHER_SEED+1000*fold+1
    records,predictions=[],[]
    for arm,stages in RF_ARMS.items():
        cols=np.concatenate([np.arange(*boundaries[s]) for s in stages])
        tx,qx,_=v02.BASE.preprocess_fold(x[fit][:,cols],x[test][:,cols],x[test][:,cols])
        model=v02.legacy.rf_teacher(seed).set_params(n_jobs=1).fit(tx,y[fit])
        p=model.predict(qx)
        replay_max=None
        if arm=='full':
            replay_max=float(np.max(abs(p-ref.predicted.to_numpy())))
            assert replay_max <= 1e-12
            p=ref.predicted.to_numpy()
        records.append(dict(fold=fold,cell=arm,features=len(cols),fit_rows=len(fit),rf_seed=seed,
                            mtry=max(1,int(.7*len(cols))),reused=arm=='full',full_refit_max_abs_delta=replay_max))
        predictions.append(y_test.assign(fold=fold,cell=arm,seed=-1,predicted=p))
    out=X09/f'fold_{fold}'
    out.mkdir(exist_ok=False)
    pd.DataFrame(records).to_csv(out/'runs.csv',index=False)
    pd.concat(predictions,ignore_index=True).to_csv(out/'predictions.csv',index=False)
    finish(out,dict(new_models=3,reference_refits=1,predictions=sum(map(len,predictions))),X09)
    v02.note(f'X09 fold {fold} complete, full RF replay max {next(r["full_refit_max_abs_delta"] for r in records if r["reused"]):.3g}')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode',choices=('freeze','budget','rf'))
    cli.add_argument('--fold',type=int,choices=core.FOLDS,default=1)
    args=cli.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        if args.mode!='freeze':
            check(X08 if args.mode=='budget' else X09)
        dataset=v02.machine_and_labels()
        protocol,parts=bridge.formal_evidence(dataset)
        if args.mode=='freeze':
            freeze(dataset,protocol,parts)
        elif args.mode=='budget':
            budget_fold(dataset,protocol,parts[args.fold-1])
        else:
            for part in parts:
                rf_fold(dataset,part)


if __name__=='__main__':
    main()
