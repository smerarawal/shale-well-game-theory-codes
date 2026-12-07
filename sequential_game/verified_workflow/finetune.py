"""Budgeted six-stage warm start using the checkpoint's original normalization."""
from pathlib import Path
import copy
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from surrogate_first_audit import complete_episodes, select_rows


def episodes(archive,cohorts,tr,split,limit,seed):
    generator = np.random.default_rng(seed)
    packs = []
    for cohort in cohorts:
        data = tr.load_cohort(archive,split,cohort)
        paths = complete_episodes(data)
        if limit and len(paths)>limit:
            # Draw geologies first and cycle through them to avoid dominating by one geology.
            grouped = {}
            for slots in paths:
                grouped.setdefault(int(data["geology_seed"][slots[0]]),[]).append(slots)
            for value in grouped.values():
                generator.shuffle(value)
            order = generator.permutation(list(grouped))
            paths = np.array([grouped[g][i] for i in range(max(map(len,grouped.values())))
                              for g in order if i<len(grouped[g])][:limit])
        packs.append((cohort,data,paths))
    return packs


def augmented(source,cohorts,tr,data_dir):
    packs = []
    for cohort in cohorts:
        f = source/f"solver_paths_train_{cohort}.npz"
        if not f.is_file():
            continue
        with np.load(f,allow_pickle=False) as z:
            d = {k:z[k] for k in z.files}
        reference = tr.load_cohort(data_dir,"train",cohort)
        if not set(d["geology_seed"])<=set(reference["geology_seed"]):
            raise ValueError(f"Augmentation for {cohort} contains a non-training geology")
        for split in ("validation","test"):
            other = tr.load_cohort(data_dir,split,cohort)
            if set(d["geology_seed"]) & set(other["geology_seed"]):
                raise ValueError(f"Augmentation overlaps {split} geology IDs for {cohort}")
        unique = {}
        for path in complete_episodes(d):
            key = (int(d["geology_seed"][path[0]]),d["well_rate_map"][path].tobytes())
            unique.setdefault(key,path)
        packs.append((f"{cohort}_solver_paths",d,np.stack(list(unique.values()))))
    return packs


def from_state(data, key):
    return np.stack([data[f"{name}_{key}"] for name in
        ("p_pa","sg_mobile","sg_trapped","sg_max","c_dissolved_kg_m3")],axis=1).astype(np.float32)


def validation(model,pack,stats,rs,tr,device):
    data,indices = pack[1:]
    state = None
    for stage in range(6):
        sample = select_rows(data,indices[:,stage])
        state = {k:sample[f"{k}_in"] for k in tr.STATE_KEYS} if stage==0 else state
        delta = tr.predict_delta(model,sample,stats,rs,device,batch=64,dynamic=state)
        state = tr._to_states(sample,delta,dynamic=state)
    truth = sample["p_pa_out"]
    error = (state["p_pa"].max((1,2))-truth.max((1,2)))/1e6
    active = sample["well_count_map"]>0
    truth_hit = truth.max((1,2))>5e6
    predicted_accept = state["p_pa"].max((1,2))<=5e6
    return dict(cohort=pack[0],geologies=len(set(sample["geology_seed"])),
                peak_mae_mpa=float(np.abs(error).mean()),p95_under_mpa=float(np.quantile(-error,.95)),
                well_rmse_mpa=float(np.sqrt(np.mean((state["p_pa"][active]-truth[active])**2))/1e6) if active.any() else np.nan,
                field_rmse_mpa=float(np.sqrt(np.mean((state["p_pa"]-truth)**2))/1e6),
                largest_under_mpa=float((-error).max()),false_safe=int((truth_hit & predicted_accept).sum()),
                accepted=int(predicted_accept.sum()))


def train(data_dir,source,out,parent,tr,device,cohorts,epochs=6,minutes=55,
          weight=.4,train_per_cohort=64,val_per_cohort=36,batch=16):
    out.mkdir(parents=True,exist_ok=True)
    if "challenging" not in cohorts or weight<0 or epochs<1 or minutes<=0:
        raise ValueError("Use a positive budget and include Challenging in training and validation")
    started=time.monotonic()
    torch.manual_seed(1928)
    if device.type=="cuda":
        torch.cuda.manual_seed_all(1928)
    rng=np.random.default_rng(1928)
    blob=torch.load(parent["path"],map_location="cpu",weights_only=False)
    tail_weight=float(blob["args"].get("pressure_tail_weight",0.))
    tail_threshold=blob["args"].get("pressure_tail_threshold_pa")
    if tail_weight and tail_threshold is None:
        raise ValueError("The warm-start checkpoint needs its original pressure-tail threshold")
    model=copy.deepcopy(parent["model"]).to(device)
    stats,rs=parent["stats"],parent["rate_scale"]
    tensors={k:torch.as_tensor(v,device=device) for k,v in stats.items()}
    original=episodes(data_dir,cohorts,tr,"train",train_per_cohort,1928)
    extra=augmented(source,cohorts,tr,data_dir)
    packs=original+extra
    val=episodes(data_dir,cohorts,tr,"validation",val_per_cohort,721)
    optimizer=torch.optim.AdamW(model.parameters(),lr=8e-5,weight_decay=1e-4)
    runs=[]
    def evaluate(epoch):
        rows=[dict(epoch=epoch,**validation(model,p,stats,rs,tr,device)) for p in val]
        runs.extend(rows)
        pd.DataFrame(runs).to_csv(out/"validation_progress.csv",index=False)
        reference=next(r for r in rows if r["cohort"]=="challenging")
        return reference["p95_under_mpa"],reference["well_rmse_mpa"],reference["peak_mae_mpa"]
    base_score=evaluate(0)
    best=None
    for epoch in range(1,epochs+1):
        model.train()
        items=[(data,indices[start:start+batch]) for _,data,indices in packs
               for start in range(0,len(indices),batch)]
        complete=True
        for group in rng.permutation(len(items)):
            if time.monotonic()-started>minutes*60:
                complete=False
                break
            d,paths=items[group]
            state=None
            optimizer.zero_grad(set_to_none=True)
            for step in range(6):
                sample=select_rows(d,paths[:,step])
                if state is None:
                    state=torch.from_numpy(from_state(sample,"in")).to(device)
                base={k:state[:,i].detach().cpu().numpy() for i,k in enumerate(tr.STATE_KEYS)}
                inputs=torch.from_numpy(tr.build_x(sample,rs,base)).to(device)
                output=model((inputs-tensors["x_mean"])/tensors["x_std"])
                truth=torch.from_numpy(from_state(sample,"out")).to(device)
                target=(truth-state-tensors["y_mean"])/tensors["y_std"]
                residual=output-target
                active=torch.from_numpy((sample["well_count_map"]>0).astype(np.float32)).to(device)
                near=F.max_pool2d(active[:,None],3,stride=1,padding=1)[:,0]
                local=(near*residual[:,0].square()).sum()/near.sum().clamp_min(1.)
                loss = residual.square().mean()+weight*local
                if tail_weight:
                    tail=truth[:,0]>=tail_threshold
                    loss=loss+tail_weight*(tail*residual[:,0].square()).sum()/tail.sum().clamp_min(1)
                (loss/6).backward()
                with torch.no_grad():
                    state=tr._torch_project(state+output*tensors["y_std"]+tensors["y_mean"],state).detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
        if not complete:
            print("Time budget reached at a batch boundary. Keeping the best complete epoch.",flush=True)
            break
        if time.monotonic()-started>minutes*60:
            print("Time budget reached before validation. Keeping the best scored epoch.",flush=True)
            break
        val_score=evaluate(epoch)
        print(f"Epoch {epoch}: {val_score}, baseline {base_score}",flush=True)
        if best is None or val_score<best:
            best=val_score
            blob["state_dict"]=copy.deepcopy(model.state_dict())
            blob["args"]={**blob.get("args",{}),"rollout_unroll":6,"near_well_weight":weight,"warm_start":str(parent["path"])}
            blob["focused_finetune"]=dict(epoch=epoch,score=val_score,baseline=base_score,
                                           used_solver_training_cohorts=[p[0] for p in extra])
            torch.save(blob,out/"co2_ccs_gnn_nearwell_candidate.pt")
    return pd.DataFrame(runs)
