"""Frozen D12 Physical bridge. First-fold artifacts are reused after independent smoke acceptance."""
import argparse
import hashlib
import itertools
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score
from threadpoolctl import threadpool_limits

from action_conditional_physical import ActionConditionalPhysicalMultistageNet, call_flat, v02

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT.parent / "MultistageNet-main 2"
sys.path.append(str(MAIN/"analysis"))
import run_stage23_d12 as d12

OUT = MAIN/"save/analysis/stage12_physical_bridge_v1"
KEY = d12.KEY
CKEY = KEY+["candidate_id"]
ARMS = ("physical_real","physical_bootstrap")
REFS = ("rf","hgb","action_stage")
FAMILIES = ARMS+REFS
SEEDS = (0,1,2)
STEPS, BATCH = 704,32


def seal(path, name, **extra):
    files = d12.files_under(path, (p for p in path.rglob("*") if p.is_file()))
    d12.r2.save_json(path/name, {"files":files, **extra})


def frozen():
    p = d12.read_json(OUT/"protocol.json")
    d12.verify(ROOT.parent,p["source_hashes"])
    return p


def freeze():
    d12.inputs()
    d12.read_verified(d12.DEFAULT,"complete.json")
    d12.read_verified(d12.DEFAULT,"trained.json")
    src = [Path(__file__),Path(__file__).with_name("action_conditional_physical.py"),
           Path(__file__).with_name("summarize_stage12_bridge.py"),
           Path(__file__).with_name("stage1_time_axis_model.py"),
           Path(__file__).with_name("run_stage1_entered_floor.py"),
           Path(__file__).with_name("evaluate_dataset_v5_60s_weak_supervision.py"),
           Path(__file__).with_name("evaluate_dataset_v5_60s_student_structure_decision.py"),
           *sorted((ROOT/"model").rglob("*.py")), Path(d12.__file__),Path(d12.r2.__file__),
           d12.r2.OUT/"protocol.json",d12.r2.OUT/"fold_roles.csv",
           d12.DEFAULT/"complete.json",d12.DEFAULT/"candidates_blind.csv",
           d12.DEFAULT/"predictions_blind.csv",d12.DEFAULT/"h3_strategies.csv"]
    OUT.mkdir(parents=True,exist_ok=False)
    for p in src[:3]:
        (OUT/p.name).write_bytes(p.read_bytes())
    d12.r2.save_json(OUT/"protocol.json",{
        "version":"stage12_physical_bridge_v1","decision":"D13 / D12 roles","scope":"same-source exploratory",
        "structure":"time-axis corrected 2-stage Physical; Linear(1,32) Fill added after fusion before original regressor",
        "parameters_registered_expected":46777,"parameters_forward_expected":42553,
        "fit":"same fresh state/RNG and real indices within fold/seed; 704 updates; 32 true + 32 pseudo in augmented only",
        "optimizer":{"class":"Adam","lr":.0015,"weight_decay":1e-4},
        "checkpoint":"fixed704 primary; every 8 validation earliest min batch MAE secondary",
        "teacher":"four nonoverlapping Batch crossfit targets; 30 Batch resamples per inner fold; median 60 member predictions",
        "teacher_deployment":"arithmetic average of four inner ensembles' 60-member medians; train on corresponding inner complement only",
        "pseudo_gate":"pooled Fit-only out-of-fold disagreement q75 and spread q75; w=.5/(1+(spread/median_kept_spread)^2)",
        "folds":[1,2,3,4,5],"seeds":list(SEEDS),"fit_label_roles":["fit","validation"],
        "test_order":"independent replay and immutable candidate scoring/selection manifest precede Test truth",
        "candidate":"unchanged D12 keys, movement/support/objective and tie order; independently optimized per family",
        "cross_score":"each evaluator relative to its own historical action; positive direction >0 kp; report both Q and penalized cost",
        "descriptive":{"bootstrap_draws":10000,"batch_seed":1203,"strata":"D12 joint tail; realized move and grid span strata from Fit or predeclared engineering diagnostic cutoffs (.05,.5) and (.25,1) mm",
                       "case_limit":10},
        "synthetic":"CPU float32; interaction over 160 synthetic Adam steps only; loss ratio <.65; tolerance 1e-5 kp",
        "D03":"practical improvement / worst deterioration thresholds unconfirmed",
        "StageIII":"model-specific Calibration residuals required; this run does not read Calibration truth",
        "source_hashes":d12.files_under(ROOT.parent,src)})


def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32)


def predict(model,x):
    model.eval()
    with torch.inference_mode():
        return torch.cat([call_flat(model,v) for v in tensor(x).split(128)]).numpy()


def object_hash(state):
    h=hashlib.sha256()
    for name,value in state.items():
        h.update(name.encode())
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


def synthetic():
    frozen()
    torch.manual_seed(425)
    model=ActionConditionalPhysicalMultistageNet()
    data=torch.randn(7,118)
    att=model.multistage_layers[0].stagemix[0].attention
    seen={}
    handle=att.register_forward_hook(lambda _,args,out:seen.update({"att":out[1].detach()}))
    initial=call_flat(model,data)
    handle.remove()
    pattern=torch.triu(torch.ones(13,13,dtype=torch.bool),diagonal=1)
    assert seen["att"].shape==(7,4,13,13) and torch.equal(att.mask,pattern)
    assert torch.count_nonzero(seen["att"][...,pattern])==0
    assert torch.allclose(seen["att"].sum(-1),torch.ones(7,4,13),atol=1e-6)
    model.eval()
    zero=torch.zeros(7,13,32)
    assert torch.equal(model.PE(zero),model.PE.pe[:13].transpose(0,1).expand_as(zero))
    f,b=data[:,:65].reshape(-1,13,5),data[:,65:117].reshape(-1,13,4)
    seen={}
    hook=model.regressor_layers.register_forward_pre_hook(lambda _,arg:seen.setdefault("reg",[]).append(arg[0].detach()))
    model(f,b,data[:,-1:])
    model(f,b,data[:,-1:]+.5)
    hook.remove()
    expected=model.fill_projection(data[:,-1:]+.5)-model.fill_projection(data[:,-1:])
    assert torch.allclose(seen["reg"][1]-seen["reg"][0],expected[:,None],atol=1e-6)
    assert torch.equal(model.encode_state(f,b),model.encode_state(f,b))
    model.train()
    initial.square().mean().backward()
    disabled=[name for name,p in model.named_parameters() if p.grad is None]
    assert set(disabled)=={"multistage_layers.0.stagemix.0.stagemix.action_w.weight",
                           "multistage_layers.0.stagemix.0.stagemix.action_w.bias"}
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.fill_projection.weight.grad.abs().max()>0
    registered=sum(p.numel() for p in model.parameters())
    active=sum(p.numel() for p in model.parameters() if p.grad is not None)
    assert (registered,active)==(46777,42553)
    train=torch.randn(48,118)
    target=.45*train[:,0]+.5*train[:,-1]+.55*train[:,0]*train[:,-1]
    opt=torch.optim.Adam(model.parameters(),lr=.003)
    initial_mse=float(np.mean((predict(model,train)-target.numpy())**2))
    for _ in range(160):
        model.train()
        opt.zero_grad()
        torch.mean((call_flat(model,train)-target)**2).backward()
        opt.step()
    last_mse=float(np.mean((predict(model,train)-target.numpy())**2))
    # Difference in Fill responses at two states tests interaction, independently of an additive action term.
    probe=train[[0,0,1,1]].clone()
    probe[:,-1]=torch.tensor([-1.,1.,-1.,1.])
    phat=predict(model,probe)
    contrast=float((phat[1]-phat[0])-(phat[3]-phat[2]))
    target_contrast=float(1.1*(train[0,0]-train[1,0]))
    assert last_mse<.65*initial_mse and abs(contrast)>1e-4
    d12.r2.save_json(OUT/"synthetic.json",dict(passed=True,registered=registered,forward=active,
                                             inactive=disabled,attention_shape=[7,4,13,13],
                                             mse_before=initial_mse,mse_after=last_mse,
                                             learned_interaction=contrast,target_interaction=target_contrast))


def inputs(fold):
    roles,machine=d12.inputs()
    part=d12.ordered(roles,fold)
    raw,prev,obs=d12.r2.features(part,machine)
    return part,machine,np.column_stack((raw,obs))


def pseudo_inputs(part,machine):
    f=part.query("role=='fit'")
    b=machine.Batch_ID.to_numpy()
    times=machine.TimeStamp.to_numpy()
    fill=machine[d12.r2.FILL].to_numpy()
    i=np.arange(15,len(b))
    offsets=np.arange(16)
    dense=i[:,None]-offsets
    valid=(np.isin(b[i],f.Batch_ID)&np.all(b[dense]==b[i,None],axis=1)
           &np.all(times[i,None]-times[dense]==offsets*np.timedelta64(1,"m"),axis=1)
           &np.isfinite(fill[i-1])&np.isfinite(fill[i-2]))
    rows=machine.iloc[i[valid]].reset_index()
    rows=rows.loc[~rows.row_idx.isin(f.row_idx),["row_idx","Batch_ID","TimeStamp"]].rename(columns={"TimeStamp":"T"})
    rows=rows.sort_values("row_idx").reset_index(drop=True)
    if len(rows)>3000:
        take=np.sort(np.random.default_rng(v02.TEACHER_SEED+int(f.fold.iloc[0])).choice(len(rows),3000,replace=False))
        rows=rows.iloc[take].reset_index(drop=True)
    rows["tau"]=rows["T"]-pd.Timedelta(minutes=1)
    z,p,a=d12.r2.features(rows,machine)
    rows=rows.assign(a_prev_mm=p,a_obs_mm=a,source="same_batch_historical_minute")
    return rows,np.column_stack((z,a))


def teacher(fold,part,machine,x,yf,folder):
    start=time.perf_counter()
    f=part.query("role=='fit'").reset_index(drop=True)
    bank,px=pseudo_inputs(part,machine)
    xfit=x[part.role.eq("fit")]
    prediction=np.empty(len(f))
    deploy=np.zeros((4,len(part)))
    truth_groups=f.Batch_ID.to_numpy()
    logs=[]
    for inner,(train,held) in enumerate(GroupKFold(4).split(f,groups=truth_groups),1):
        target_batches=np.unique(truth_groups[held])
        mask=bank.Batch_ID.isin(target_batches).to_numpy()
        assert not set(truth_groups[train])&set(target_batches)
        assert set(bank.loc[mask,"Batch_ID"])<=set(target_batches)
        query=np.concatenate((px[mask],xfit[held],x))
        med,spread,disagree,draws=v02.bootstrap(xfit[train],yf[train],truth_groups[train],query,
                                               v02.TEACHER_SEED+1000*fold+100*inner)
        assert all(set(draw["sampled_batches"])<=set(truth_groups[train]) for draw in draws)
        n=int(mask.sum())
        bank.loc[mask,["inner","pseudo_kp","spread_kp","disagreement_kp"]]=np.column_stack(
            (np.full(n,inner),med[:n],spread[:n],disagree[:n]))
        prediction[held]=med[n:n+len(held)]
        deploy[inner-1]=med[n+len(held):]
        logs.append(dict(inner=inner,training_ids=f.tablet_label_id.iloc[train].tolist(),
                         training_batches=np.unique(truth_groups[train]).tolist(),
                         target_batches=target_batches.tolist(),pseudo_windows=n,draws=draws))
        print(f"fold {fold}: Teacher {inner}/4",flush=True)
    assert np.isfinite(bank[["inner","pseudo_kp","spread_kp","disagreement_kp"]]).all().all()
    spread_cut=bank.spread_kp.quantile(.75)
    dis_cut=bank.disagreement_kp.quantile(.75)
    keep=bank.spread_kp.le(spread_cut)&bank.disagreement_kp.le(dis_cut)
    assert keep.sum()>=BATCH,"fewer than 32 retained pseudo windows, protocol review required"
    scale=max(bank.loc[keep,"spread_kp"].median(),1e-8)
    w=.5/(1+(bank.spread_kp/scale)**2)
    bank=bank.assign(gate_retained=keep,reliability_weight=w,weight=w.where(keep,0))
    assert np.isfinite(w).all() and (w>0).all() and (w<=.5).all()
    bank.to_csv(folder/"pseudo_pool.csv",index=False)
    f[KEY].assign(y_kp=yf,oof_prediction_kp=prediction).to_csv(folder/"teacher_fit_oof.csv",index=False)
    part[KEY].assign(teacher_kp=deploy.mean(axis=0),**{f"inner_{i+1}_median_kp":p for i,p in enumerate(deploy)}).to_csv(
        folder/"teacher_deployment_blind.csv",index=False)
    d12.r2.save_json(folder/"teacher_audit.json",dict(fold=fold,inner=logs,
        thresholds=dict(spread_q75=spread_cut,disagreement_q75=dis_cut,spread_reference=scale),
        pool=len(bank),kept=int(keep.sum()),seconds=time.perf_counter()-start))
    joblib.dump((bank,px),folder/"pseudo_arrays.joblib")
    seal(folder,"teacher_complete.json",fold=fold,pool=len(bank),kept=int(keep.sum()))


def paired_trajectory(xf,yf,xv,yv,vg,px,py,pw,seed,full,folder):
    start=time.perf_counter()
    torch.manual_seed(seed)
    model=ActionConditionalPhysicalMultistageNet()
    initial=object_hash(model.state_dict())
    opt=torch.optim.Adam(model.parameters(),lr=.0015,weight_decay=1e-4)
    rr=np.random.default_rng(seed)
    pr=np.random.default_rng(10000+seed)
    real_order=np.stack([rr.choice(len(xf),BATCH,replace=False) for _ in range(STEPS)])
    pseudo_order=(np.stack([pr.choice(len(px),BATCH,replace=False) for _ in range(STEPS)])
                  if full else np.empty((STEPS,0),dtype=int))
    real_hash=hashlib.sha256(real_order.tobytes()).hexdigest()
    drop_hashes={"initial":hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()}
    count_r=np.bincount(real_order.ravel(),minlength=len(xf))
    count_p=np.bincount(pseudo_order.ravel(),minlength=len(px))
    best=np.inf
    best_step=0
    history=[]
    terms=np.zeros(2)
    weights=0.
    for step,(ri,pi) in enumerate(zip(real_order,pseudo_order),1):
        model.train()
        batch,target=xf[ri],yf[ri]
        w=torch.ones(BATCH)
        if full:
            batch,target,w=torch.cat([batch,px[pi]]),torch.cat([target,py[pi]]),torch.cat([w,pw[pi]])
            weights+=float(pw[pi].sum())
        opt.zero_grad()
        losses=(call_flat(model,batch)-target).square()*w/w.sum()
        loss=losses.sum()
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
        terms+=float(losses[:BATCH].detach().sum()),float(losses[BATCH:].detach().sum())
        if step in (1,8,STEPS):
            drop_hashes[str(step)]=hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
        if step%8==0:
            fitted=predict(model,xv)
            mae=d12.r2.batch_mae(yv,fitted,vg)
            mse=float(np.mean((fitted-yv)**2))
            if mae<best:
                best,best_step,best_state=mae,step,deepcopy(model.state_dict())
            history.append(dict(step=step,val_batch_mae_scaled=mae,val_mse_scaled=mse,best_step=best_step,
                                weighted_real_loss=float(terms[0]/8),weighted_pseudo_loss=float(terms[1]/8),
                                cumulative_weight=weights))
            terms.fill(0.)
    torch.save({"state":model.state_dict(),"step":STEPS},folder/"fixed704.pt")
    torch.save({"state":best_state,"step":best_step},folder/"validation_best.pt")
    np.save(folder/"real_indices.npy",real_order,allow_pickle=False)
    np.save(folder/"pseudo_indices.npy",pseudo_order,allow_pickle=False)
    pd.DataFrame(history).to_csv(folder/"curve.csv",index=False)
    pd.DataFrame(dict(fit_index=np.arange(len(xf)),exposures=count_r)).to_csv(folder/"real_exposure.csv",index=False)
    pd.DataFrame(dict(pseudo_index=np.arange(len(px)),exposures=count_p,
                      weighted_exposures=count_p*pw.numpy())).to_csv(folder/"pseudo_exposure.csv",index=False)
    d12.r2.save_json(folder/"run.json",dict(initial=initial,real_indices_hash=real_hash,dropout_rng=drop_hashes,
        steps=STEPS,validation_best_step=best_step,real_exposures=int(count_r.sum()),pseudo_exposures=int(count_p.sum()),
        total_forward_training_windows=int(count_r.sum()+count_p.sum()),
        pseudo_distinct=int((count_p>0).sum()),pseudo_cumulative_weight=weights,seconds=time.perf_counter()-start))


def inference_checks(model,x,ids,scale):
    ref=predict(model,x)
    rng=np.random.default_rng(412)
    options={}
    for label,idx in [("reverse",np.arange(len(x))[::-1]),("permutation",rng.permutation(len(x))),
                      ("slot",np.roll(np.arange(len(x)),1))]:
        options[label]=predict(model,x[idx])[np.argsort(idx)]
    for chunk in (1,3,16,128):
        options[f"chunk_{chunk}"]=np.concatenate([predict(model,x[i:i+chunk]) for i in range(0,len(x),chunk)])
    rows=[]
    for name,y in options.items():
        delta=abs(y-ref)*scale
        bad=np.flatnonzero(delta>1e-5)
        rows.append(dict(check=name,max_abs_kp=float(delta.max()),worst_id=int(ids[delta.argmax()]),
                         above_tolerance=",".join(str(ids[i]) for i in bad),n_errors=len(bad)))
    return rows


def fold_run(fold,seeds):
    frozen()
    assert d12.read_json(OUT/"synthetic.json")["passed"]
    tic=time.perf_counter()
    part,machine,x=inputs(fold)
    folder=OUT/f"fold_{fold}"
    folder.mkdir(exist_ok=True)
    fit,val=part.role.eq("fit").to_numpy(),part.role.eq("validation").to_numpy()
    allowed=part.loc[fit|val,KEY]
    truth=d12.get_labels(allowed,("fit","validation"))
    yf,yv=truth[allowed.role.eq("fit")],truth[allowed.role.eq("validation")]
    teacher_dir=folder/"teacher"
    if not teacher_dir.exists():
        teacher_dir.mkdir()
        teacher(fold,part,machine,x,yf,teacher_dir)
    else:
        d12.read_verified(teacher_dir,"teacher_complete.json")
    bank,px=joblib.load(teacher_dir/"pseudo_arrays.joblib")
    assert set(bank.Batch_ID)<=set(part.loc[fit,"Batch_ID"])
    assert not set(bank.row_idx)&set(part.loc[fit,"row_idx"])
    keep=bank.gate_retained
    px,py,pw=px[keep],bank.loc[keep,"pseudo_kp"].to_numpy(),tensor(bank.loc[keep,"weight"].to_numpy())
    imputer=d12.SimpleImputer(keep_empty_features=True).fit(x[fit])
    scaler=d12.StandardScaler().fit(imputer.transform(x[fit]))
    mu,s=float(yf.mean()),float(yf.std())
    assert s>0
    z=scaler.transform(imputer.transform(x))
    pz=scaler.transform(imputer.transform(px))
    prep=folder/"preprocessing.joblib"
    if prep.exists():
        prior=joblib.load(prep)
        assert np.array_equal(prior["scaler"].transform(prior["imputer"].transform(x)),z)
    else:
        joblib.dump(dict(imputer=imputer,scaler=scaler,center=mu,scale=s),prep)
    for seed in seeds:
        seed_dir=folder/f"seed_{seed}"
        seed_dir.mkdir()
        rows=[]
        checks=[]
        for arm in ARMS:
            dest=seed_dir/arm
            dest.mkdir()
            paired_trajectory(tensor(z[fit]),tensor((yf-mu)/s),z[val],(yv-mu)/s,part.Batch_ID[val].to_numpy(),
                              tensor(pz),tensor((py-mu)/s),pw,seed,arm==ARMS[1],dest)
            for snap in ("fixed704","validation_best"):
                model=ActionConditionalPhysicalMultistageNet()
                data=torch.load(dest/(snap+".pt"),weights_only=True)
                model.load_state_dict(data["state"])
                estimate=predict(model,z).astype(np.float64)*s+mu
                rows.append(part[KEY].assign(arm=arm,seed=seed,snapshot=snap,prediction_kp=estimate))
                if snap=="fixed704":
                    for label,array,ids in [("fit",z[fit],part.tablet_label_id[fit].to_numpy()),
                                            ("synthetic",np.random.default_rng(22).normal(size=(7,118)),np.arange(7))]:
                        checks.extend(dict(arm=arm,input=label,**r) for r in inference_checks(model,array,ids,s))
        first,second=[d12.read_json(seed_dir/arm/"run.json") for arm in ARMS]
        assert first["initial"]==second["initial"] and first["real_indices_hash"]==second["real_indices_hash"]
        assert first["real_exposures"]==second["real_exposures"]==704*32
        assert first["pseudo_exposures"]==0 and second["pseudo_exposures"]==704*32
        assert first["dropout_rng"]["initial"]==second["dropout_rng"]["initial"]
        assert all(p["n_errors"]==0 for p in checks)
        pd.concat(rows).to_csv(seed_dir/"blind_predictions.csv",index=False)
        pd.DataFrame(checks).to_csv(seed_dir/"inference_checks.csv",index=False)
        seal(seed_dir,"student_complete.json",fold=fold,seed=seed,label_access={"fit":int(fit.sum()),
             "validation":int(val.sum()),"calibration":0,"test":0})
        print(f"fold {fold} seed {seed}: paired 704-step trajectories complete",flush=True)
    d12.r2.save_json(folder/f"timing_{seeds[0]}_{seeds[-1]}.json",dict(seconds=time.perf_counter()-tic,seeds=list(seeds)))


def replay(folds,seeds,tag):
    frozen()
    baseline=pd.read_csv(d12.DEFAULT/"candidates_blind.csv")
    replay_rows=[]
    scored=[]
    for f in folds:
        part,machine,x=inputs(f)
        folder=OUT/f"fold_{f}"
        teacher_seal=d12.read_verified(folder/"teacher","teacher_complete.json")
        prep=joblib.load(folder/"preprocessing.joblib")
        zz=prep["scaler"].transform(prep["imputer"].transform(x))
        c=baseline[baseline.fold.eq(f)].copy()
        index=pd.Series(np.arange(len(part)),index=part.tablet_label_id)
        loc=index.loc[c.tablet_label_id].to_numpy()
        assert np.array_equal(part.Batch_ID.to_numpy()[loc],c.Batch_ID)
        assert np.array_equal(part.role.to_numpy()[loc],c.role)
        cx=x[loc].copy()
        cx[:,-1]=c.action_mm
        zc=prep["scaler"].transform(prep["imputer"].transform(cx))
        assert np.array_equal(zc[:,:-1],zz[loc,:-1])
        assert not c.duplicated(CKEY).any() and not c.loc[c.candidate_id.eq(0),"eligible"].any()
        assert not c.source.eq("observed").ne(c.candidate_id.eq(0)).any()
        value={name:[] for name in ARMS}
        for seed in seeds:
            sd=folder/f"seed_{seed}"
            d12.read_verified(sd,"student_complete.json")
            old=pd.read_csv(sd/"blind_predictions.csv")
            for name,snap in itertools.product(ARMS,("fixed704","validation_best")):
                model=ActionConditionalPhysicalMultistageNet()
                chk=torch.load(sd/name/(snap+".pt"),weights_only=True)
                model.load_state_dict(chk["state"])
                ref=old.query("arm==@name and snapshot==@snap")
                assert np.array_equal(ref.tablet_label_id,part.tablet_label_id)
                current=predict(model,zz).astype(np.float64)*prep["scale"]+prep["center"]
                diff=abs(current-ref.prediction_kp.to_numpy())
                assert diff.max()<=1e-5
                replay_rows.append(dict(fold=f,seed=seed,arm=name,snapshot=snap,step=chk["step"],
                                        max_abs_kp=float(diff.max()),worst_id=int(part.tablet_label_id.iloc[diff.argmax()])))
                if snap=="fixed704":
                    value[name].append(predict(model,zc).astype(np.float64)*prep["scale"]+prep["center"])
        for name,items in value.items():
            c[name+"_kp"]=np.stack(items).mean(axis=0)
        scored.append(c)
    dest=OUT/tag
    dest.mkdir(exist_ok=False)
    pd.DataFrame(replay_rows).to_csv(dest/"independent_replay.csv",index=False)
    c=pd.concat(scored,ignore_index=True)
    assert not c.duplicated(CKEY).any()
    c.to_csv(dest/"candidate_predictions_blind.csv",index=False)
    src=d12.r2.digest(d12.DEFAULT/"candidates_blind.csv")
    seal(dest,"replayed.json",folds=list(folds),seeds=list(seeds),d12_candidate_hash=src,
         label_access={"fit":0,"validation":0,"calibration":0,"test":0})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["freeze","synthetic","smoke","smoke_replay","fold","replay"])
    p.add_argument("--fold",type=int,choices=range(1,6))
    a=p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        if a.stage=="freeze":
            freeze()
        elif a.stage=="synthetic":
            synthetic()
        elif a.stage=="smoke":
            fold_run(1,(0,))
        elif a.stage=="smoke_replay":
            replay((1,),(0,),"smoke_replay")
        elif a.stage=="fold":
            d12.read_verified(OUT/"smoke_replay","replayed.json")
            fold_run(a.fold,(1,2) if a.fold==1 else SEEDS)
        else:
            replay(range(1,6),SEEDS,"full_replay")
