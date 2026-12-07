from pathlib import Path
import hashlib
import math
import numpy as np
import pandas as pd


def geology_roles(ids, split, cohort):
    """Group calibration by geology within the original validation split."""
    if split == "test":
        return {int(x): "shift_stress" if cohort == "upper_ness" else "retrospective_test"
                for x in np.unique(ids)}
    ordered = sorted(map(int,np.unique(ids)),
                     key=lambda x: hashlib.sha256(f"co2-surrogate-first-v1:{x}".encode()).digest())
    n = (len(ordered)+1)//2
    return {x: "calibration" if i<n else "selection" for i,x in enumerate(ordered)}


def complete_episodes(data):
    by_episode = {}
    for i,key in enumerate(zip(data["geology_seed"], data["episode_id"])):
        by_episode.setdefault(tuple(key),[]).append(i)
    rows = []
    for key, indices in by_episode.items():
        rows_by_stage = sorted(indices,key=lambda i:data["stage_index"][i])
        if list(data["stage_index"][rows_by_stage]) != list(range(6)):
            raise ValueError(f"Episode {key} does not contain exactly stages 0 through 5")
        rows.append(rows_by_stage)
    return np.asarray(rows,dtype=int)


def select_rows(data, rows):
    return {k:v[rows] for k,v in data.items() if v.ndim and len(v)==len(data["geology_seed"])}


def batches(data, indices, members, tr, device, mode):
    """Member maxima use a common input state. The ensemble mean advances that state."""
    current = None
    for stage in range(6):
        selected = select_rows(data,indices[:,stage])
        solver_input = {k:selected[f"{k}_in"] for k in tr.STATE_KEYS}
        base = current if mode=="recursive" and stage else solver_input
        predicted = []
        for member in members:
            predicted.append(tr.predict_delta(member["model"],selected,member["stats"],
                            member["rate_scale"],device,batch=64,dynamic=base))
        mean = np.mean(predicted,axis=0,dtype=np.float32)
        current = tr._to_states(selected,mean,dynamic=base)
        peaks = np.stack([(base["p_pa"]+delta[:,0]).max(axis=(1,2)) for delta in predicted])
        raw = {k:base[k]+mean[:,i] for i,k in enumerate(tr.STATE_KEYS)}
        yield stage,selected,base,current,raw,peaks


def mass(state,pv):
    gas = state["sg_mobile"]+state["sg_trapped"]
    return np.sum(pv*(650.*gas+(1.-gas)*state["c_dissolved_kg_m3"]),axis=(1,2))


def validity(state,base,eps=1e-7):
    mobile,trapped,maximum,dissolved = [state[k] for k in
        ("sg_mobile","sg_trapped","sg_max","c_dissolved_kg_m3")]
    return {"negative_mobile":mobile < -eps,
            "trapped_decrease":trapped < base["sg_trapped"]-eps,
            "historical_max_decrease":maximum < base["sg_max"]-eps,
            "saturation_sum_over_bound":mobile+trapped > .85+eps,
            "land_bound":trapped > maximum/np.maximum(1.+2.*maximum,1e-12)+eps,
            "negative_dissolved":dissolved < -eps,
            "dissolution_capacity":dissolved > 30.*(1.-mobile-trapped)+eps}


def spatial(data,true,pred,rows):
    grid = np.indices(true.shape[1:])
    active = data["well_rate_map"] > 0
    for i in range(len(true)):
        wells = np.argwhere(active[i])
        xyz = np.array(np.unravel_index(np.argmax(true[i]),true[i].shape))
        if not len(wells):
            continue
        distances = np.abs(grid[:,None]-wells.T[:,:,None,None]).sum(axis=0).min(axis=0)
        err = pred[i]-true[i]
        kgeo = np.sqrt(data["kx_mD"][i]*data["kz_mD"][i])
        values = dict(peak_distance_cells=int(distances[tuple(xyz)]),
                      well_only_signed_error_pa=float(pred[i][active[i]].max()-true[i][active[i]].max()),
                      geo_mean_perm_contrast=float(np.mean(np.log10(np.maximum(kgeo[active[i]],1e-12)))-
                                                   np.mean(np.log10(np.maximum(kgeo,1e-12)))),
                      well_spacing_cells=float(min(np.abs(a-b).sum()
                          for j,a in enumerate(wells) for b in wells[j+1:])) if len(wells)>1 else np.nan)
        for label,mask in {"well":distances==0,"adjacent":distances==1,
                           "near":(distances>=2)&(distances<=3),"far":distances>=4}.items():
            values[f"{label}_signed_error_pa"] = float(err[mask].mean()) if mask.any() else np.nan
            values[f"{label}_rmse_pa"] = float(np.sqrt(np.mean(err[mask]**2))) if mask.any() else np.nan
        rows[i].update(values)


def run_cases(data, split, cohort, family, members, tr, device, stage_days):
    episodes = complete_episodes(data)
    roles = geology_roles(data["geology_seed"],split,cohort)
    output = []
    for mode in ("teacher_forced","recursive"):
        cumulative = np.zeros(len(episodes))
        initial_true = initial_pred = None
        for stage,d,base,pred,raw,peaks in batches(data,episodes,members,tr,device,mode):
            spatial_volume = d["dx_ft"]*d["dy_ft"]*d["dz_ft"]*.3048**3
            pv = d["phi"]*spatial_volume[:,None,None]
            truth = {k:d[f"{k}_out"] for k in tr.STATE_KEYS}
            stage_injection = d["well_rate_map"].sum(axis=(1,2))*stage_days*86400.*650.
            cumulative += stage_injection
            if stage==0:
                initial_true = mass(base,pv)
                initial_pred = initial_true.copy()
            scale = cumulative if mode=="recursive" else stage_injection
            solver_ref = initial_true if mode=="recursive" else mass(
                {k:d[f"{k}_in"] for k in tr.STATE_KEYS},pv)
            model_ref = initial_pred if mode=="recursive" else mass(base,pv)
            mass_residual = np.abs(mass(pred,pv)-model_ref-scale)
            solver_mass = np.abs(mass(truth,pv)-solver_ref-scale)
            true_peak = truth["p_pa"].max(axis=(1,2))
            pred_peak = pred["p_pa"].max(axis=(1,2))
            local = []
            for i,(geology,episode) in enumerate(zip(d["geology_seed"],d["episode_id"])):
                local.append(dict(split=split,role=roles[int(geology)],cohort=cohort,
                    family=family,mode=mode,stage=stage+1,geology=int(geology),episode=int(episode),
                    rates_total_m3_s=float(d["well_rate_map"][i].sum()),
                    cumulative_injected_kg=float(cumulative[i]), true_peak_pa=float(true_peak[i]),
                    mean_peak_pa=float(pred_peak[i]), member_max_pa=float(peaks[:,i].max()),
                    member_range_pa=float(np.ptp(peaks[:,i])),
                    pressure_field_rmse_pa=float(np.sqrt(np.mean((pred["p_pa"][i]-truth["p_pa"][i])**2))),
                    model_mass_error_kg=float(mass_residual[i]),solver_mass_error_kg=float(solver_mass[i]),
                    mass_error_fraction=float(mass_residual[i]/scale[i]) if scale[i]>0 else np.nan))
            spatial(d,truth["p_pa"],pred["p_pa"],local)
            for threshold in (.005,.01,.02):
                expected = truth["sg_mobile"]>=threshold
                estimated = pred["sg_mobile"]>=threshold
                union = (expected | estimated).sum(axis=(1,2))
                overlap = (expected & estimated).sum(axis=(1,2))
                for i,score in enumerate(np.divide(overlap,union,out=np.ones(len(union)),where=union>0)):
                    local[i][f"plume_iou_at_{threshold:g}"] = float(score)
            for tag,values in [("raw",raw),("projected",pred)]:
                for name,mask in validity(values,base).items():
                    for i,rate in enumerate(mask.mean(axis=(1,2))):
                        local[i][f"{tag}_{name}_cell_fraction"] = float(rate)
            output.extend(local)
    return pd.DataFrame(output)


def margin_tables(frame, alpha=.05, cap_pa=5e6):
    """Use one maximum violation score per calibration geology."""
    records = []
    recursive = frame[frame["mode"]=="recursive"]
    for family,group in recursive.groupby("family"):
        for estimator in ("mean_peak_pa","member_max_pa","corrected_peak_pa"):
            if estimator not in group:
                continue
            pooled = group[(group["role"]=="calibration") & (group["cohort"]!="upper_ness")].dropna(subset=[estimator])
            pooled_scores = (pooled["true_peak_pa"]-pooled[estimator]).groupby(
                [pooled["cohort"],pooled["geology"]]).max().sort_values()
            pooled_rank = math.ceil((len(pooled_scores)+1)*(1-alpha))
            for cohort,subset in group.groupby("cohort"):
                cal = subset[subset["role"]=="calibration"].dropna(subset=[estimator])
                residuals = (cal["true_peak_pa"]-cal[estimator]).groupby(cal["geology"]).max().sort_values()
                rank = math.ceil((len(residuals)+1)*(1-alpha))
                calibrated = rank<=len(residuals)
                margin = max(0.,float(residuals.iloc[rank-1])) if calibrated else np.nan
                for role in ("retrospective_test","shift_stress"):
                    test = subset[subset["role"]==role]
                    if test.empty:
                        continue
                    arms = [("no_margin_diagnostic",0.,len(residuals),rank),
                            ("cohort_calibrated",margin,len(residuals),rank)]
                    if cohort=="upper_ness":
                        arms.append(("shift_solver_only",np.nan,0,0))
                    else:
                        pooled_margin = max(0.,float(pooled_scores.iloc[pooled_rank-1])) if pooled_rank<=len(pooled_scores) else np.nan
                        arms.append(("pooled_in_domain_diagnostic",pooled_margin,len(pooled_scores),pooled_rank))
                    for label,m,n_cal,k in arms:
                        upper = test[estimator]+m
                        covered = test["true_peak_pa"]<=upper
                        accepted = upper<=cap_pa
                        unsafe = accepted & (test["true_peak_pa"]>cap_pa)
                        records.append(dict(family=family, estimator=estimator,cohort=cohort,
                            test_role=role,method=label,target_coverage=1-alpha,cal_geologies=n_cal,
                            rank=k,margin_pa=m,geologies=test.geology.nunique(),stages=len(test),
                            no_finite_margin=not np.isfinite(m),
                            accepted_stages=int(accepted.sum()),fallback_stages=int((~accepted).sum()),
                            false_safe_stages=int(unsafe.sum()),
                            unsafe_accept_fraction=float(unsafe.sum()/accepted.sum()) if accepted.any() else np.nan,
                            stage_coverage=float(covered.mean()) if np.isfinite(m) else np.nan,
                            geology_coverage=float(covered.groupby(test.geology).all().mean()) if np.isfinite(m) else np.nan))
    return pd.DataFrame(records)


def peak_readout(frame, out):
    """Optional scalar correction. Fit using selection geologies before gate calibration."""
    from sklearn.impute import SimpleImputer
    from sklearn.tree import DecisionTreeRegressor
    frame = frame.copy()
    frame["corrected_peak_pa"] = np.nan
    features = ["mean_peak_pa","member_range_pa","geo_mean_perm_contrast","well_spacing_cells",
                "cumulative_injected_kg","stage","rates_total_m3_s"]
    reports = []
    for (family,mode),group in frame.groupby(["family","mode"]):
        train = group[(group["role"]=="selection") & (group["cohort"]!="upper_ness")]
        if train.geology.nunique()<4:
            continue
        available = [f for f in features if f in train and train[f].notna().any()]
        imputer = SimpleImputer(strategy="median")
        x = imputer.fit_transform(train[available])
        residual = (train["true_peak_pa"]-train["mean_peak_pa"])/1e6
        fit = DecisionTreeRegressor(max_depth=2,min_samples_leaf=max(30,len(train)//10),random_state=23)
        fit.fit(x,residual)
        correction = fit.predict(imputer.transform(group[available]))
        frame.loc[group.index,"corrected_peak_pa"] = group["mean_peak_pa"]+correction*1e6
        reports.append(dict(family=family,mode=mode,selection_geologies=train.geology.nunique(),
                            parameters=dict(depth=2,leaf_size=fit.min_samples_leaf),inputs=available))
    pd.DataFrame(reports).to_json(out/"pressure_correction_fit.json",orient="records",indent=2)
    return frame


def tree_diagnostic(frame,out):
    """A validation-only shallow tree diagnoses underprediction associations."""
    from sklearn.impute import SimpleImputer
    from sklearn.tree import DecisionTreeRegressor,export_text
    from sklearn.metrics import mean_absolute_error
    features = ["peak_distance_cells","geo_mean_perm_contrast","well_spacing_cells",
                "cumulative_injected_kg","stage","rates_total_m3_s"]
    reports = []
    for (family,mode),group in frame.groupby(["family","mode"]):
        subset = group[group["role"]=="selection"].reindex(columns=features+["geology","true_peak_pa","mean_peak_pa"])
        subset = subset.dropna(subset=["true_peak_pa","mean_peak_pa"])
        ids = sorted(set(subset["geology"]))
        if len(ids)<4:
            continue
        verify_ids = set(ids[::4])
        train = subset[~subset["geology"].isin(verify_ids)]
        check = subset[subset["geology"].isin(verify_ids)]
        available = [f for f in features if train[f].notna().any()]
        imputer = SimpleImputer(strategy="median")
        x = imputer.fit_transform(train[available])
        fit = DecisionTreeRegressor(max_depth=3,min_samples_leaf=max(10,len(train)//25),random_state=23)
        y = (train["true_peak_pa"]-train["mean_peak_pa"])/1e6
        fit.fit(x,y)
        actual = (check["true_peak_pa"]-check["mean_peak_pa"])/1e6
        pred = fit.predict(imputer.transform(check[available]))
        reports.append(dict(family=family,mode=mode,verification_geologies=len(verify_ids),
            verify_mae_mpa=mean_absolute_error(actual,pred),
            verify_constant_mae_mpa=mean_absolute_error(actual,np.full(len(actual),y.median())),
            tree=export_text(fit,feature_names=available)))
    pd.DataFrame(reports).to_csv(out/"pressure_error_tree.csv",index=False)
