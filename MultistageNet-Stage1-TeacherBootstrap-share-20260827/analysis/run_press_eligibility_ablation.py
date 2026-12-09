"""Frozen D12/D13 eligibility sensitivity and tree-only information ablation."""
import argparse
import itertools
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

import run_stage12_bridge as bridge
import run_physical_stage3_d13 as physical
from build_dataset_v5 import parse_core_machine_time

d12 = bridge.d12
KEY = d12.KEY
BASE = d12.DEFAULT.parent
OUT = BASE / "press_eligibility_ablation_20261204"
P3, D13, D12 = physical.OUT, bridge.OUT, d12.DEFAULT
FORCE = "Main compression force_p"
FILL = d12.r2.FILL
MODELS = ("physical_real", "physical_bootstrap", "rf", "hgb")
RAW = d12.ROOT / "MSOM data external sharing/Machine data/Tablet Press.csv"
COHORT = BASE / "press_strata_d12_d13_20261203/cohort_strata.csv"
RAW_FIELDS = ["TimeStamp", "Compression cycle fill depth", "Main compression force"]
SOURCE = [RAW, COHORT, d12.r2.MACHINE, d12.r2.OUT / "fold_roles.csv",
          D12 / "predictions_blind.csv", D12 / "seed_predictions_blind.csv",
          D12 / "test_observed.csv", D12 / "fit_scales.csv",
          D13 / "full_replay/candidate_predictions_blind.csv",
          P3 / "thresholds.csv", P3 / "choices_blind.csv", P3 / "high_movement_cases.csv"]
for fold, seed in itertools.product(range(1, 6), d12.SEEDS):
    SOURCE.append(D12 / f"fold_{fold}/seed_{seed}/trees.joblib")
    SOURCE.extend(D13 / f"fold_{fold}/seed_{seed}/{m}/fixed704.pt" for m in MODELS[:2])
    if seed == 0:
        SOURCE.extend(p / f"fold_{fold}/preprocessing.joblib" for p in (D12, D13))


def read(path):
    return pd.read_csv(path, low_memory=False)


def save(out, name, frame):
    frame.to_csv(out / (name + ".csv"), mode="x", index=False)


def seal(out, name, **details):
    d12.r2.save_json(out / (name + ".json"),
                     dict(files=d12.files_under(out, [p for p in out.rglob("*") if p.is_file()]), **details))


def activity(fill, force):
    return (fill > 1) & (force > 5)


def machine_press():
    return pd.read_csv(d12.r2.MACHINE, usecols=["row_idx", "TimeStamp", "Batch_ID", FILL, FORCE],
                       parse_dates=["TimeStamp"]).set_index("row_idx").sort_index()


def freeze():
    roles, _ = d12.inputs()
    d12.read_verified(D12, "complete.json")
    d12.read_verified(D13 / "full_replay", "replayed.json")
    d12.read_verified(P3, "pretruth.json")
    assert len(roles) == 1965
    m = machine_press()
    raw = pd.read_csv(RAW, usecols=RAW_FIELDS, low_memory=False)
    stamp = parse_core_machine_time(raw.TimeStamp)
    assert raw.loc[stamp.isna(), "TimeStamp"].eq("TimeStamp").all()
    assert stamp.dropna().eq(stamp.dropna().dt.floor("min")).all()
    values = raw[RAW_FIELDS[1:]].apply(pd.to_numeric, errors="coerce")
    minute = values.groupby(stamp).mean().reindex(m.TimeStamp)
    diff = np.abs(minute.to_numpy() - m[[FILL, FORCE]].to_numpy())
    assert np.array_equal(minute.isna().to_numpy(), m[[FILL, FORCE]].isna().to_numpy())
    assert np.nanmax(diff) <= 1e-10
    OUT.mkdir(exist_ok=False)
    d12.r2.save_json(OUT / "protocol.json", {
        "inputs": d12.files_under(d12.ROOT.parent, SOURCE + [Path(__file__)]),
        "source_clock": {"fields": RAW_FIELDS, "raw_rows": len(raw), "repeated_headers": int(stamp.isna().sum()),
                         "canonical_minutes": len(m), "record_resolution": "minute", "max_abs_reaggregation": float(np.nanmax(diff)),
                         "close_available": "research assumption; publication/ingestion latency unverified"},
        "eligibility": "timestamp windows verified by row+Batch; last [T-120s,T-60s) active iff both finite, force>5 kN and fill>1 mm; 14 buckets T-15 through T-2 use same predicate; primary retains eligible mixed/incomplete histories and reports them; missing last is unavailable",
        "G0": "exact frozen candidate IDs and score/tie rule; returned candidates are historical model outputs",
        "G1": "same original pool, predecision qualification. score a_prev explicitly; return improving supported distinct action, otherwise Hold if supported, otherwise Abstain; unqualified always Abstain",
        "G2": "same policy, search Fit-only with active last + active observed Press minute and both Fit action bands matching the query a_prev (<5/≥5). unchanged 30-neighbor quantiles and local band; filtered state NN must meet original threshold; keep original IQR denominator and full Fit joint support geometry/sigma and thresholds",
        "G3": "G2 plus inclusive empirical q95/q99 absolute Fill change from same-Batch uninterrupted adjacent minutes with both active and same Fill band, Fit per fold and band; absent envelope abstains; no device limits",
        "hold": "a_prev score exists independently of in-pool Hold; requires applicable state support and action band for a Hold return. recommendation must strictly improve against scored a_prev by >1e-10 kp. Abstain emits no action or scored outcome",
        "score": "abs(pred_kp - 14.5) + .25 * abs(action-a_prev)/max(original local IQR,.01); robust adds frozen q*sigma. U0 and U1, pooled and Batch-max, 90 and 80; trees nominal only as no individual frozen calibrated tree thresholds",
        "metrics": "main robust U1 Batch-max 90; all 393 and original 370/299 identities, model output at G0 versus G1–3 explicit recommend / hypothetical Hold / Abstain. Cross band relative to a_prev; high move >0.5mm; track original 23 and persistent 14.",
        "ablation": "frozen D12 roles, tree configs, seeds and common preprocessing; A0 exact reuse via replay; A1 raw 0/1 last-minute activity (unknown maps zero and audited); A2 adds D12 standardized a_obs. Fit truth only during training. seeds averaged, no hyperparameter or outcome-driven selection.",
        "evaluation": "paired (A2-A1 primary) absolute-error differences in kp, batches equal weight; percentile descriptive 95% pairing via 10000 Batch resamples; aggregate/full, high, low, all-active and per fold and Batch. Evaluate test only after blind hashes. All same-source exploratory.",
        "acceptance": "immutable hashes, exact clocks/roles/393-370-299 and 23-14 keys, D12 A0 and frozen candidate replay <=1e-10 tree and <=1e-5 Physical, frozen G0 keys, G2 Fit/band provenance, G3 envelope, nominal/U0 equality, no ineligible recommendation, A1/A2 independent tree reload <=1e-10"
    })


def attach_activity(part, m):
    ids = part.row_idx.to_numpy(int)
    offsets = np.arange(15, 1, -1)
    hist = m.loc[(ids[:, None] - offsets).ravel()]
    assert np.array_equal(hist.TimeStamp.to_numpy().reshape(-1, 14),
                          part["T"].to_numpy()[:, None] - offsets * np.timedelta64(1, "m"))
    assert np.all(hist.Batch_ID.to_numpy().reshape(-1, 14) == part.Batch_ID.to_numpy()[:, None])
    fill, force = (hist[col].to_numpy().reshape(-1, 14) for col in (FILL, FORCE))
    valid = np.isfinite(fill) & np.isfinite(force)
    active = activity(fill, force)
    obs = m.loc[ids - 1]
    assert (obs.TimeStamp.to_numpy() == part.tau.to_numpy()).all()
    assert (obs.Batch_ID.to_numpy() == part.Batch_ID.to_numpy()).all()
    return part.assign(
        last_active=active[:, -1], last_valid=valid[:, -1], last_force_kn=force[:, -1],
        history=np.select([~valid.all(axis=1), active.all(axis=1), ~active.any(axis=1)],
                          ["incomplete", "all_active", "all_inactive"], default="mixed"),
        missing_minutes=(~valid).sum(axis=1),
        switches=((active[:, 1:] != active[:, :-1]) & valid[:, 1:] & valid[:, :-1]).sum(axis=1),
        fit_obs_active=activity(obs[FILL].to_numpy(), obs[FORCE].to_numpy()),
        prev_band=np.where(fill[:, -1] >= 5, "high", "low"),
        obs_band=np.where(obs[FILL].to_numpy() >= 5, "high", "low"))


def movement_envelope(m, part, fold):
    f = m[m.Batch_ID.isin(part.loc[part.role.eq("fit"), "Batch_ID"])].copy()
    active = activity(f[FILL], f[FORCE])
    band = np.where(f[FILL] >= 5, "high", "low")
    f = f.assign(band=band, move=f[FILL].diff().abs())
    pairs = (active & active.shift(fill_value=False) & f.Batch_ID.eq(f.Batch_ID.shift())
             & f.TimeStamp.diff().eq(pd.Timedelta(minutes=1)) & f.band.eq(f.band.shift()))
    f = f[pairs].reset_index()
    assert not f.Batch_ID.isin(part.loc[part.role.ne("fit"), "Batch_ID"]).any()
    rows = []
    for name, g in f.groupby("band"):
        for quantile in (.95, .99):
            rows.append(dict(fold=fold, band=name, quantile=quantile, envelope_mm=g.move.quantile(quantile),
                             minute_pairs=len(g), fit_batches=g.Batch_ID.nunique()))
    return rows, f.assign(fold=fold)


def ablation(part, z, x, folder, prior, prior_seed):
    obs = part.loc[part.role.eq("fit"), KEY]
    y = d12.get_labels(obs, ("fit",))
    flag = part.last_active.to_numpy()
    fit = part.role.eq("fit").to_numpy()
    design = {"A0": z, "A1": np.column_stack((z, flag)), "A2": np.column_stack((z, flag, x[:, -1]))}
    assert np.array_equal(design["A1"], design["A2"][:, :-1])
    cells, replay = [], []
    trees = {}
    for seed in d12.SEEDS:
        source = D12 / folder.name / f"seed_{seed}" / "trees.joblib"
        trees[seed] = joblib.load(source)
        archive = {}
        for name, arm in itertools.product(("rf", "hgb"), design):
            p = design[arm]
            label = f"{name}_{arm}"
            old = trees[seed][name + "_state_only"]
            started = time.perf_counter()
            if arm == "A0":
                model = old
            else:
                model = d12.r2.gate.tree_model(name, seed)
                if name == "rf":
                    model.set_params(n_jobs=1)
                assert model.get_params() == old.get_params()
                model.fit(p[fit], y)
                archive[label] = model
            elapsed = time.perf_counter() - started
            prediction = model.predict(p)
            if arm == "A0":
                ref = prior_seed[prior_seed.seed.eq(seed)].set_index(KEY).loc[pd.MultiIndex.from_frame(part[KEY])]
                difference = np.max(abs(prediction - ref[name+"_state_only"].to_numpy()))
                assert difference <= 1e-10
                replay.append(dict(fold=part.fold.iloc[0], seed=seed, model=name, arm=arm, max_abs_kp=difference))
            cells.append(part[KEY].assign(seed=seed, arm=arm, model=name, prediction_kp=prediction,
                                          fit_rows=len(y), fit_seconds=elapsed))
        path = folder / f"ablation_seed_{seed}.joblib"
        joblib.dump(archive, path)
        for label, model in joblib.load(path).items():
            name, arm = label.split("_")
            diff = np.max(abs(model.predict(design[arm]) - cells[
                next(i for i in reversed(range(len(cells))) if cells[i].model.iloc[0] == name and
                     cells[i].arm.iloc[0] == arm)].prediction_kp.to_numpy()))
            assert diff <= 1e-10
            replay.append(dict(fold=part.fold.iloc[0], seed=seed, model=name, arm=arm, max_abs_kp=diff))
    members = pd.concat(cells, ignore_index=True)
    agg = members.groupby(KEY + ["model", "arm"], as_index=False).prediction_kp.mean()
    for name in ("rf", "hgb"):
        result = agg.query("model==@name and arm=='A0'").set_index(KEY)
        ref = prior.set_index(KEY).loc[result.index, name+"_state_only"]
        assert np.max(abs(result.prediction_kp-ref)) <= 1e-10
    return trees, members, agg, replay


def extension(part, m, z, prev, obs, frozen, scale):
    fit = part.role.eq("fit").to_numpy()
    fit_info = part.loc[fit]
    fit_ids = fit_info.tablet_label_id.to_numpy()
    afit = obs[fit]
    loc = pd.Series(np.arange(len(part)), index=part.tablet_label_id)
    state_dist = cdist(z, z[fit]) / np.sqrt(z.shape[1])
    rows = []
    for sid, group in frozen.groupby("tablet_label_id"):
        i = loc[sid]
        meta = part.iloc[i]
        ref = group.loc[group.candidate_id.eq(0)].iloc[0]
        sd = state_dist[i]
        fields = {key: ref[key] for key in KEY}

        def make(pool, band, candidate, action, source, eligible, reason, neighbors, distance):
            action_component = abs(afit-action) / scale.action_fit_iqr_floor_mm
            joint = np.hypot(sd, action_component)
            nearest = np.lexsort((fit_ids, joint))[0]
            move = abs(action-prev[i])
            return dict(**fields, pool=pool, candidate_id=candidate, action_mm=action, source=source,
                        eligible=eligible, reject_reason=reason, movement_mm=move,
                        movement_scaled=move/max(ref.local_iqr, .01),
                        joint_distance=joint[nearest], state_component=sd[nearest],
                        action_component=action_component[nearest], joint_neighbor_id=fit_ids[nearest],
                        sigma_U1=max(joint[nearest]/scale.joint_fit_q90_floor, .05),
                        state_nn_distance=distance, state_cutoff=scale.support_state_q95,
                        local_q05=band[0], local_q95=band[1], local_iqr=ref.local_iqr,
                        neighbor_ids=",".join(map(str, neighbors)))

        original_band = ref.local_q05, ref.local_q95
        supported = ref.state_nn_distance <= ref.state_cutoff
        held = supported and original_band[0] <= prev[i] <= original_band[1]
        rows.append(make("original", original_band, -1, prev[i], "hypothetical_hold", held,
                         "" if held else "state_support" if not supported else "hold_outside_band",
                         [], ref.state_nn_distance))
        if not meta.last_active:
            continue
        mask = (fit_info.last_active & fit_info.fit_obs_active & fit_info.prev_band.eq(meta.prev_band)
                & fit_info.obs_band.eq(meta.prev_band)).to_numpy()
        nn = np.lexsort((fit_ids, sd))
        nn = nn[mask[nn]][:30]
        if not len(nn):
            rows.append(make("same", (np.nan, np.nan), -1, prev[i], "hypothetical_hold", False,
                             "empty_same_band_library", [], np.nan))
            continue
        low, high, pool = d12.r2.local_candidates(afit[nn], prev[i])
        near = sd[nn[0]]
        support = near <= scale.support_state_q95
        assert mask[nn].all() and len(nn) <= 30
        for j, (action, source) in enumerate([(prev[i], "hypothetical_hold"), *sorted(pool.items())], start=-1):
            in_band = low-1e-10 <= action <= high+1e-10
            if source != "hypothetical_hold":
                assert (action >= 5) == (meta.prev_band == "high")
            rows.append(make("same", (low, high), j, action, source, support and in_band,
                             "state_support" if not support else "" if in_band else "action_band",
                             fit_ids[nn], near))
    return pd.DataFrame(rows)


def score_candidates(c, part, machine, z, prep, trees):
    index = pd.Series(np.arange(len(part)), index=part.tablet_label_id)
    loc = index.loc[c.tablet_label_id].to_numpy()
    tx = d12.with_action(z[loc], c.action_mm.to_numpy(), prep)
    fold = part.fold.iloc[0]
    folder = D13 / f"fold_{fold}"
    p = joblib.load(folder / "preprocessing.joblib")
    raw, _, _ = d12.r2.features(part, machine)
    px = p["scaler"].transform(p["imputer"].transform(np.column_stack((raw[loc], c.action_mm))))
    for name in MODELS:
        values = []
        for seed in d12.SEEDS:
            if name in ("rf", "hgb"):
                pred = trees[seed][name].predict(tx)
            else:
                model = bridge.ActionConditionalPhysicalMultistageNet()
                checkpoint = torch.load(folder / f"seed_{seed}/{name}/fixed704.pt", weights_only=True, map_location="cpu")
                assert checkpoint["step"] == 704
                model.load_state_dict(checkpoint["state"])
                pred = bridge.predict(model, px).astype(np.float64)*p["scale"] + p["center"]
            values.append(pred)
        c[name+"_calc"] = np.mean(values, axis=0)
    return c


def choices(c, states, env, thresholds, old):
    rows = []
    for sid, group in c.groupby("tablet_label_id"):
        state = states.loc[sid]
        original = group.query("pool=='original'").set_index("candidate_id")
        same = group.query("pool=='same'").set_index("candidate_id")
        h = original.loc[0]
        anchor = {key: state[key] if key != "tablet_label_id" else sid for key in KEY}
        assert original.index.is_unique and same.index.is_unique and not original.loc[0].eligible
        for model in MODELS:
            specs = [("nominal", "none", "none", 0., 0.)]
            for t in thresholds.query("model==@model").itertuples():
                specs.append(("robust", t.scale, t.aggregation, t.alpha, t.q))
            for strategy, scale, agg, alpha, q in specs:
                def scored(items):
                    return items.assign(quality=abs(items[model+"_kp"]-14.5),
                                        width=q*(items.sigma_U1 if scale=="U1" else 1.))

                def best(items):
                    return items.sort_values(["objective", "movement_mm", "action_mm"]).iloc[0]

                for eligibility in ("last", "all14"):
                    for policy in ("G0", "G1", "G2", "G3_q95", "G3_q99"):
                        if policy == "G0" and eligibility == "all14":
                            continue
                        old_pool = policy in ("G0", "G1")
                        g = scored(original if old_pool else same)
                        g["cost"] = g.quality + .25*g.movement_scaled
                        g["objective"] = g.cost + g.width
                        eligible = policy == "G0" or (state.last_active and
                                                      (eligibility == "last" or state.history == "all_active"))
                        hold_ok = bool(len(g) and g.loc[-1].eligible)
                        pool = g[g.eligible & (g.index >= 0)].copy()
                        envelope = np.nan
                        if policy.startswith("G3"):
                            envelope = env.get((state.prev_band, int(policy[-2:])/100), np.nan)
                            pool = pool[pool.movement_mm <= envelope + 1e-10]
                        if policy != "G0":
                            pool = pool[pool.movement_mm > 1e-10]
                        pick = None
                        status, reason = "abstain", ""
                        if not eligible:
                            reason = ("missing_last" if not state.last_valid else
                                      "incomplete_history" if eligibility == "all14" and state.history == "incomplete" else
                                      "mixed_history" if eligibility == "all14" and state.history == "mixed" else "inactive")
                        elif policy == "G0":
                            if len(pool):
                                pick = best(pool)
                                status = "original_output"
                            else:
                                reason = "state_support" if h.state_nn_distance > h.state_cutoff else "empty_pool"
                        elif policy.startswith("G3") and not np.isfinite(envelope):
                            reason = "no_fit_envelope"
                        else:
                            alternative = best(pool) if len(pool) else None
                            if alternative is not None and alternative.objective < g.loc[-1].objective-1e-10:
                                pick, status = alternative, "recommend"
                            else:
                                if alternative is not None:
                                    reason = "no_improvement_vs_hold"
                                elif policy.startswith("G3") and (g.eligible & (g.index >= 0) & g.movement_mm.gt(1e-10)).any():
                                    reason = "movement_envelope"
                                elif g.loc[-1].reject_reason in ("state_support", "empty_same_band_library"):
                                    reason = g.loc[-1].reject_reason
                                else:
                                    reason = "empty_distinct_pool"
                                if hold_ok:
                                    pick, status = g.loc[-1], "hold"
                        if policy == "G0" and model.startswith("physical"):
                            setting = ("U1", "batch_max", .1) if strategy == "nominal" else (scale, agg, alpha)
                            ref = old.loc[(sid, model, *setting), strategy+"_candidate_id"]
                            assert (pd.isna(ref) if pick is None else ref == pick.name), (sid, model, setting)
                        row = dict(**anchor, model=model, strategy=strategy, scale=scale, aggregation=agg, alpha=alpha,
                                   activity_rule=eligibility, arm=policy, qualified=eligible, status=status, reason=reason,
                                   supported_hold=hold_ok, distinct_eligible=len(pool), envelope_mm=envelope)
                        if pick is not None:
                            qhist = abs(h[model+"_kp"]-14.5)
                            hist_cost = qhist+.25*h.movement_scaled
                            hist_width = q*(h.sigma_U1 if scale=="U1" else 1.)
                            row.update(candidate_id=int(pick.name), action_mm=pick.action_mm,
                                       prediction_kp=pick[model+"_kp"], halfwidth_kp=pick.width,
                                       move_mm=pick.movement_mm, high_move=pick.movement_mm>.5,
                                       cross_band=(pick.action_mm>=5) != (state.prev_band=="high"),
                                       joint_distance=pick.joint_distance,
                                       joint_delta_vs_obs=pick.joint_distance-h.joint_distance,
                                       nominal_gain_vs_obs=qhist-pick.quality, cost_gain_vs_obs=hist_cost-pick.cost,
                                       robust_gain_vs_obs=hist_cost+hist_width-pick.objective,
                                       objective_gain_vs_hold=g.loc[-1].objective-pick.objective)
                        rows.append(row)
    return pd.DataFrame(rows)


def verify_protocol():
    protocol = d12.read_json(OUT / "protocol.json")
    expected = protocol["inputs"].copy()
    key = Path(__file__).relative_to(d12.ROOT.parent).as_posix()
    amendment = d12.read_json(OUT / "implementation_repair.json")
    assert d12.r2.digest(OUT / "runner_before_repair.py") == expected[key] == amendment["original_sha256"]
    assert d12.r2.digest(OUT / "protocol.json") == amendment["protocol_sha256"]
    expected[key] = amendment["revised_sha256"]
    d12.verify(d12.ROOT.parent, expected)


def run(tag):
    started = time.perf_counter()
    verify_protocol()
    roles, machine = d12.inputs()
    m = machine_press()
    cohort = read(COHORT)
    scope = read(P3 / "high_movement_cases.csv")
    high_movement = set(scope.tablet_label_id)
    persistent = set(scope.loc[scope.robust_move_mm.gt(.5), "tablet_label_id"])
    assert len(high_movement) == 23 and len(persistent) == 14
    cohort = cohort[KEY+["regime_anchor", "search_eligible", "hold_common", "active_prev", "pre_window"]].assign(
        old_high=lambda a: a.tablet_label_id.isin(high_movement),
        old_persistent=lambda a: a.tablet_label_id.isin(persistent))
    assert len(cohort) == 393 and cohort.search_eligible.sum() == 370 and cohort.hold_common.sum() == 299
    original = read(D13 / "full_replay/candidate_predictions_blind.csv").query("role=='test'").assign(pool="original")
    thresholds = read(P3 / "thresholds.csv")
    scales = read(D12 / "fit_scales.csv").set_index("fold")
    old = read(P3 / "choices_blind.csv").set_index(["tablet_label_id", "model", "scale", "aggregation", "alpha"])
    a0 = read(D12 / "predictions_blind.csv")
    a0_seed = read(D12 / "seed_predictions_blind.csv")
    target = OUT / tag
    target.mkdir(exist_ok=False)
    for fold in range(1, 6):
        fold_started = time.perf_counter()
        folder = target / f"fold_{fold}"
        folder.mkdir()
        part = attach_activity(d12.ordered(roles, fold), m)
        z, x, prev, obs, prep = d12.design(part, machine, joblib.load(D12 / folder.name / "preprocessing.joblib"))
        state_columns = KEY+["T", "tau", "last_active", "last_valid", "last_force_kn", "history", "missing_minutes",
                             "switches", "prev_band"]
        state = part.loc[part.role.eq("test"), state_columns].merge(cohort, on=KEY, validate="one_to_one")
        assert state.last_active.eq(state.active_prev).all() and state.history.eq(state.pre_window).all()
        assert not state.tablet_label_id.duplicated().any()
        env, pairs = movement_envelope(m, part, fold)
        by_band = {(r["band"], r["quantile"]): r["envelope_mm"] for r in env}
        trees, members, agg, replay = ablation(part, z, x, folder, a0[a0.fold.eq(fold)], a0_seed[a0_seed.fold.eq(fold)])
        frozen = original[original.fold.eq(fold)].copy()
        extra = extension(part, m, z, prev, obs, frozen, scales.loc[fold])
        c = score_candidates(pd.concat([frozen, extra], ignore_index=True), part, machine, z, prep, trees)
        freeze_mask = c[MODELS[0]+"_kp"].notna()
        for model in MODELS:
            col = model+"_kp"
            diff = abs(c.loc[freeze_mask, col]-c.loc[freeze_mask, model+"_calc"])
            assert diff.max() <= (1e-5 if model.startswith("physical") else 1e-10)
            replay.append(dict(fold=fold, seed="ensemble", model=model, arm="G0_candidates", max_abs_kp=diff.max()))
            c.loc[~freeze_mask, col] = c.loc[~freeze_mask, model+"_calc"]
        selection = choices(c, state.set_index("tablet_label_id", drop=False), by_band,
                            thresholds[thresholds.fold.eq(fold)], old)
        policy_key = KEY+["model", "strategy", "scale", "aggregation", "alpha", "activity_rule", "arm"]
        assert not selection.duplicated(policy_key).any()
        assert selection.groupby(policy_key[4:]).size().eq(len(state)).all()
        recommended = selection.query("status=='recommend'")
        assert recommended.qualified.all() and recommended.objective_gain_vs_hold.gt(1e-10).all()
        assert not recommended.query("arm in ['G2','G3_q95','G3_q99']").cross_band.any()
        g3 = recommended[recommended.arm.str.startswith("G3")]
        assert (g3.move_mm <= g3.envelope_mm + 1e-10).all()
        assert selection.query("status=='abstain'").action_mm.isna().all()
        assert selection.query("status=='hold'").move_mm.le(1e-10).all()
        n = selection.query("strategy=='nominal'").set_index(KEY+["model", "activity_rule", "arm"])
        u0 = selection.query("strategy=='robust' and scale=='U0'")
        for _, sub in u0.groupby(["aggregation", "alpha"]):
            u = sub.set_index(n.index.names)
            ref = n.loc[u.index]
            assert u.status.eq(ref.status).all()
            assert np.allclose(u.action_mm, ref.action_mm, atol=1e-10, rtol=0, equal_nan=True)
        for name, frame in (("states", state), ("envelope", pd.DataFrame(env)), ("envelope_pairs", pairs),
                            ("ablation_seed_predictions_blind", members), ("ablation_predictions_blind", agg),
                            ("replay", pd.DataFrame(replay)), ("candidate_predictions_blind", c),
                            ("policy_choices_blind", selection)):
            save(folder, name, frame)
        print(f"fold={fold} test={len(state)} choices={len(selection)} seconds={time.perf_counter()-fold_started:.1f}", flush=True)
    seal(target, "pretruth", fold_count=5, new_fits=60, fit_only_training=True, test_truth_reads=0,
         elapsed_seconds=time.perf_counter()-started)


def slices(f):
    return [("all393", f), ("high340", f[f.regime_anchor.eq("high")]),
            ("low53", f[f.regime_anchor.eq("low")]), ("active338", f[f.history.eq("all_active")]),
            ("original370", f[f.search_eligible]), ("common299", f[f.hold_common]),
            ("high_original320", f[f.regime_anchor.eq("high") & f.search_eligible]),
            ("high_common271", f[f.regime_anchor.eq("high") & f.hold_common]),
            ("old_high23", f[f.old_high]), ("old_persistent14", f[f.old_persistent])]


def evaluate(tag):
    target = OUT / tag
    inputs = d12.read_verified(target, "pretruth.json")
    verify_protocol()
    assert inputs["new_fits"] == 60 and inputs["test_truth_reads"] == 0

    def combined(name):
        return pd.concat([read(target / f"fold_{fold}" / (name+".csv")) for fold in range(1, 6)], ignore_index=True)

    states = combined("states")
    assert states.tablet_label_id.is_unique and len(states) == 393 and states.Batch_ID.nunique() == 67
    assert states.regime_anchor.value_counts().to_dict() == {"high":340, "low":53}
    assert states.history.value_counts().to_dict() == {"all_active":338, "all_inactive":50, "mixed":4, "incomplete":1}
    assert states.search_eligible.sum() == 370 and states.hold_common.sum() == 299
    # Only now access outer-test true hardness.
    truth = read(D12 / "test_observed.csv")[KEY+["observed_kp"]]
    y = combined("ablation_predictions_blind").query("role=='test'").merge(truth, on=KEY, validate="many_to_one")
    y["error_kp"] = abs(y.prediction_kp-y.observed_kp)
    wide = y.pivot(index=KEY+["model", "observed_kp"], columns="arm", values="error_kp").reset_index()
    wide.columns.name = None
    assert len(wide) == 786 and np.isfinite(wide[["A0", "A1", "A2"]]).all().all()
    wide = wide.merge(states, on=KEY, validate="many_to_one")
    for label, later, earlier in [("A1_minus_A0", "A1", "A0"), ("A2_minus_A0", "A2", "A0"), ("A2_minus_A1", "A2", "A1")]:
        wide[label] = wide[later]-wide[earlier]
    errors = ["A0", "A1", "A2", "A1_minus_A0", "A2_minus_A0", "A2_minus_A1"]
    summary, batch = [], []
    for stratum, f in slices(wide)[:4]:
        for model, g in f.groupby("model"):
            batch.append(g.groupby(["fold", "Batch_ID"])[errors].mean()
                         .join(g.groupby(["fold", "Batch_ID"]).size().rename("n")).reset_index()
                         .assign(stratum=stratum, model=model))
            for fold in [0, 1, 2, 3, 4, 5]:
                x = g if fold == 0 else g[g.fold.eq(fold)]
                by_batch = x.groupby("Batch_ID")[errors].mean()
                if not len(x):
                    summary.append(dict(stratum=stratum, model=model, fold=fold, n=0, batches=0))
                    continue
                low, high = physical.paired_ci(by_batch.A2_minus_A1)
                summary.append(dict(stratum=stratum, model=model, fold=fold, n=len(x), batches=len(by_batch),
                                    **by_batch.mean().to_dict(), **{"sample_"+k:v for k,v in x[errors].mean().items()},
                                    ci_low=low, ci_high=high, batches_improved=int(by_batch.A2_minus_A1.lt(0).sum()),
                                    worst_batch=int(by_batch.A2_minus_A1.idxmax()),
                                    worst_batch_delta=by_batch.A2_minus_A1.max()))
    flags = ["high_move", "cross_band"]
    p = combined("policy_choices_blind").merge(states, on=KEY, validate="many_to_one")
    for flag in flags:
        p[flag] = p[flag].eq(True)
    policy_cells = ["model", "strategy", "scale", "aggregation", "alpha", "activity_rule", "arm"]
    metrics = ["nominal_gain_vs_obs", "cost_gain_vs_obs", "robust_gain_vs_obs", "joint_distance",
               "joint_delta_vs_obs", "move_mm", "objective_gain_vs_hold", "halfwidth_kp"]

    def policy_stats(f, keys, include_quantiles=True):
        gb = f.groupby(keys, sort=False)
        n = gb.size().rename("n")
        totals = gb.agg(qualified=("qualified", "sum"), available=("action_mm", "count"),
                        originally_returned=("ov", "sum"), recommend=("rc", "sum"), hold=("hd", "sum"),
                        abstain=("ab", "sum"), cross_band=("cross_band", "sum"), high_move=("high_move", "sum"),
                        cost_degraded=("cost_degraded", "sum"))
        results = n.to_frame().join(totals).join(gb[metrics].mean()).reset_index()
        if include_quantiles:
            for col in ("move_mm", "cost_gain_vs_obs"):
                qq = gb[col].quantile([.05,.5,.95]).unstack().rename(columns=lambda q: f"{col}_q{int(q*100):02}")
                results = results.merge(qq.reset_index(), on=keys, validate="one_to_one")
        return results

    p = p.assign(ov=p.status.eq("original_output"), rc=p.status.eq("recommend"), hd=p.status.eq("hold"),
                 ab=p.status.eq("abstain"), cost_degraded=p.cost_gain_vs_obs.lt(0))
    summary_policy = pd.concat([policy_stats(f.assign(stratum=name), ["stratum", *policy_cells])
                                for name, f in slices(p)], ignore_index=True)
    main = p.query("strategy=='nominal' or (scale=='U1' and aggregation=='batch_max' and alpha==.1)")
    nominal = p.query("strategy=='nominal'").drop(columns=["strategy", "scale", "aggregation", "alpha"])
    paired = p.query("strategy=='robust'").merge(nominal, on=KEY+["model", "activity_rule", "arm"],
                                                validate="many_to_one", suffixes=("", "_nominal"))
    paired["both_return"] = paired.action_mm.notna() & paired.action_mm_nominal.notna()
    paired["changed_action"] = paired.both_return & (paired.action_mm-paired.action_mm_nominal).abs().gt(1e-10)
    paired["changed_status"] = paired.status.ne(paired.status_nominal)
    paired["cost_delta"] = paired.cost_gain_vs_obs-paired.cost_gain_vs_obs_nominal
    paired["move_delta"] = paired.move_mm-paired.move_mm_nominal
    paired["joint_delta"] = paired.joint_distance-paired.joint_distance_nominal
    comparisons = []
    for name, f in slices(paired):
        comparisons.append(f.groupby(policy_cells).agg(n=("role","size"), both_return=("both_return","sum"),
                           changed_action=("changed_action","sum"), changed_status=("changed_status","sum"),
                           cost_gain_delta=("cost_delta","mean"), move_delta=("move_delta","mean"),
                           support_distance_delta=("joint_delta","mean")).reset_index().assign(stratum=name))
    subkeys = policy_cells+["stratum"]
    paired_policy = []
    ref = p.query("arm=='G0'").rename(columns={"activity_rule":"reference_rule"})
    for name, g in slices(p.query("arm!='G0'")):
        refcols = KEY+["model", "strategy", "scale", "aggregation", "alpha"]
        df = g.merge(ref[refcols+["action_mm", *metrics]], on=refcols, validate="many_to_one", suffixes=("", "_G0"))
        df = df[df.action_mm.notna() & df.action_mm_G0.notna()].copy()
        for metric in metrics:
            df[metric] -= df[metric+"_G0"]
        ne = df.assign(stratum=name).groupby(subkeys)
        paired_policy.append(ne[metrics].mean().join(ne.size().rename("common_outputs")).reset_index())
    for name, v in (("ablation_test_predictions", y), ("ablation_matched_errors", wide),
                    ("ablation_summary", pd.DataFrame(summary)), ("ablation_by_batch", pd.concat(batch)),
                    ("ablation_worst_examples", wide.sort_values("A2_minus_A1", ascending=False).groupby("model").head(15)),
                    ("eligibility_summary", summary_policy),
                    ("eligibility_by_fold", policy_stats(main, ["fold", *policy_cells])),
                    ("eligibility_by_batch", policy_stats(main, ["fold", "Batch_ID", *policy_cells], False)),
                    ("eligibility_reasons", p.groupby(policy_cells+["history","status","reason"], dropna=False).size()
                     .rename("n").reset_index()), ("eligibility_old_cases", main[main.old_high]),
                    ("nominal_robust_pairing", pd.concat(comparisons)),
                    ("G0_common_output_pairing", pd.concat(paired_policy))):
        save(target, name, v)
    seal(target, "evaluated", test_truth_identity_rows=len(truth), test_tuning=False, same_source_exploration=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "run", "evaluate"))
    parser.add_argument("--tag", default="run_v1")
    args = parser.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        if args.phase == "freeze":
            freeze()
        elif args.phase == "run":
            run(args.tag)
        else:
            evaluate(args.tag)
