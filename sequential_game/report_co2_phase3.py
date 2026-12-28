"""Summarize paired Phase 3 outputs without pooling unmatched runs."""
from pathlib import Path
import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt


def report(folder):
    status = json.loads((folder/"complete.json").read_text())
    reps = json.loads((folder/"manifest.json").read_text())["reps"]
    rows = pd.read_csv(folder/"stages.csv")
    wells = pd.read_csv(folder/"wells.csv")
    delta = pd.read_csv(folder/"grid_deltas.csv")
    if len(rows) != status["rows"] or len(rows) != status["cases"]*8:
        raise ValueError("Incomplete stage results")
    keys = ["cohort","rep"]
    summary = []
    for (stage, mode), group in delta[delta.stage.isin([6,8])].groupby(["stage","mode"]):
        for field in ("dissolved_kg","dissolved_fraction","peak_MPa","peak_mobile","cumulative_kg"):
            pairs = group.pivot(index=keys, columns="pair", values=field).abs()
            fine = "8-16" if "8-16" in pairs else "8-12"
            if len(pairs) != reps*5 or pairs.isna().any().any():
                raise ValueError("Unmatched groups")
            a,b = pairs["4-8"],pairs[fine]
            summary.append(dict(stage=stage, mode=mode, field=field, pairs=len(a), fine_pair=fine,
                mean_abs_4_8=a.mean(),mean_abs_fine=b.mean(),max_abs_fine=b.max(),
                smaller=int((b < a-1e-10).sum()), larger=int((b > a+1e-10).sum())))
    summary = pd.DataFrame(summary)
    summary.to_csv(folder/"refinement.csv",index=False)
    w = wells[wells.grid==8].groupby(keys+["well","mode"])[
        ["delivered_kg","requested_kg","curtailed_days","zero_days"]].sum().reset_index()
    w.to_csv(folder/"well_totals.csv",index=False)
    a = w[w.well=="A"].pivot(index=keys, columns="mode",values="delivered_kg")
    a["interference_kg"] = a.solo-a.vertical
    a.to_csv(folder/"operator_A.csv")
    fig, axes = plt.subplots(2,2,figsize=(12,8),layout="constrained")
    injection = rows[rows.stage==6]
    for mode, label in [("fixed_shrinking_capacity","Original source, capacity"),
                        ("fixed_shrinking_mobile","Original source, mobile"),
                        ("fixed_capacity","Fixed box, capacity"),("fixed_mobile","Fixed box, mobile")]:
        g = injection[injection["mode"]==mode].groupby("grid").dissolved_fraction.mean()
        axes[0,0].plot(g.index,100*g,marker="o",label=label)
    axes[0,0].set(xlabel="Cells per axis",ylabel="Mean dissolved fraction (%)",xticks=[4,8,12])
    axes[0,0].legend(fontsize=8)
    for mode in ("mixed_frozen","mixed_box_frozen","fixed_frozen"):
        g = injection[injection["mode"]==mode].groupby("grid").peak_MPa
        axes[0,1].plot(g.mean().index,g.mean(),marker="o",label=mode.removesuffix("_frozen"))
        axes[0,1].fill_between(g.mean().index,g.min(),g.max(),alpha=.15)
    axes[0,1].set(xlabel="Cells per axis, unchanged rock",ylabel="Peak buildup (MPa)",xticks=[4,8,16])
    axes[0,1].legend()
    for mode in ("solo","vertical","vertical_short","mixed"):
        g = wells[(wells.grid==8)&(wells.well=="A")&(wells["mode"]==mode)].groupby("stage").delivered_kg.mean()
        axes[1,0].plot(g.index,g,marker=".",label=mode)
    axes[1,0].set(xlabel="Injection stage",ylabel="Mean delivered mass for A (kg)")
    axes[1,0].legend(fontsize=8)
    for grid in (4,8,12):
        g = rows[(rows["mode"]=="mixed")&(rows.grid==grid)].groupby("days").mobile_kg.mean()
        axes[1,1].plot(g.index,g,marker=".",label=f"{grid}³")
    axes[1,1].axvline(180,ls=":",color="black")
    axes[1,1].set(xlabel="Days",ylabel="Mean mobile mass, mixed wells (kg)")
    axes[1,1].legend()
    fig.savefig(folder/"phase3.png",dpi=145)
    plt.close(fig)
    fig, axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    matched = injection[injection["mode"].isin(["mixed_frozen","mixed_box_frozen"])]
    for ax, field, label in zip(axes, ["cumulative_kg","dissolved_kg","peak_mobile"],
                                ["Delivered mass (kg)","Dissolved mass (kg)","Peak mobile saturation"]):
        for mode, text in [("mixed_frozen","Cell connections"),("mixed_box_frozen","Fixed footprint")]:
            r = matched[matched["mode"]==mode].groupby("grid")[field]
            ax.plot(r.mean().index,r.mean(),marker="o",label=text)
            ax.fill_between(r.mean().index,r.min(),r.max(),alpha=.13)
        ax.set(xlabel="Cells per axis",ylabel=label,xticks=[4,8,16])
    axes[0].legend(fontsize=8)
    fig.savefig(folder/"completion_refinement.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
