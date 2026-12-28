"""Summarise all Phase 4 runs, including tied equilibria and zero-equilibrium cases."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase4_analysis import KEY, ACTIONS, TOL, SITES, COHORTS, analyse


def decisions(out):
    t = pd.read_csv(out/"central_profiles.csv")
    s = t[(t.scenario=="base")&(t.rule=="open")].copy()
    rows = []
    for (cohort,rep),game in s.groupby(["cohort","rep"]):
        planner = game[game.planner]
        stable = game[game.nash]
        best = stable[stable.welfare>=stable.welfare.max()-TOL]
        for role,options in [("planner",planner),("best_NE",best),("all_NE",stable)]:
            if options.empty:
                continue
            # Equal weight within each solution set. These are descriptive, not selection probabilities.
            actions = pd.concat([options.A,options.B])
            drilled = actions[actions!="out"]
            rows.append(dict(cohort=cohort,rep=rep,role=role,count=len(options),
                welfare=options.welfare.mean(),delivered_kg=options.mass.mean(),
                requested_kg=(options.A_request+options.B_request).mean(),
                pipeline_loss_kg=(options.A_request+options.B_request-options.A_dispatch-options.B_dispatch).mean(),
                well_loss_kg=(options.A_dispatch+options.B_dispatch-options.mass).mean(),
                full_share=drilled.str.endswith("full").mean(),horizontal_share=drilled.str.contains("horizontal").mean(),
                short_share=drilled.str.contains("short").mean(),outer_share=drilled.str.contains("outer").mean(),
                average_peak_MPa=options.peak.mean()))
    pd.DataFrame(rows).to_csv(out/"solution_sets.csv",index=False)
    # Reoptimize controls first, then completions, then sites. This decomposition depends on order.
    rows = []
    for (cohort,rep),game in s.groupby(["cohort","rep"]):
        stable = game[game.nash]
        for r in stable[stable.welfare>=stable.welfare.max()-TOL].itertuples():
            mask1,mask2 = np.ones(len(game),bool),np.ones(len(game),bool)
            for col,action in [("A",r.A),("B",r.B)]:
                mask1 &= game[col].str.rsplit("-",n=1).str[0].to_numpy()==action.rsplit("-",1)[0]
                mask2 &= game[col].str.split("-").str[0].to_numpy()==action.split("-")[0]
            sched = game[mask1&game.feasible].welfare.max()
            design = game[mask2&game.feasible].welfare.max()
            optimum = game[game.feasible].welfare.max()
            rows.append(dict(cohort=cohort,rep=rep,A=r.A,B=r.B,control=sched-r.welfare,
                completion=design-sched,site_or_entry=optimum-design,total=optimum-r.welfare))
    if rows:
        pd.DataFrame(rows).to_csv(out/"coordination_decomposition.csv",index=False)
    # Grade alternative-grid recommendations under the base solver with identical economic terms.
    rows = []
    for key,game in t[(t.scenario!="base")&(t.rule=="open")].groupby(KEY):
        label,c,r = key
        base = s[(s.cohort==c)&(s.rep==r)]
        selected = game[game.planner][["A","B"]].merge(base,on=["A","B"],validate="one_to_one")
        regrets = base.welfare.max()-selected.welfare
        rows.append(dict(scenario=label,cohort=c,rep=r,choices=len(selected),
                         min_loss=regrets.min(),max_loss=regrets.max(),
                         all_base_optimal=bool(regrets.max()<=TOL)))
    if rows:
        pd.DataFrame(rows).to_csv(out/"planner_transfer.csv",index=False)


def figures(out,physics):
    games = pd.read_csv(out/"games.csv")
    base = games[(games.scenario=="base")&(games.economics=="central")&(games.rule=="open")]
    fig,axes = plt.subplots(1,2,figsize=(12,4),layout="constrained")
    ax = axes[0]
    for player in range(2):
        for site,(x,y) in SITES[player].items():
            ax.plot([x-50,x+50],[y,y],color="k",lw=3)
            ax.scatter(x,y,marker="o",s=80,edgecolor="k",facecolor="white",zorder=3)
            ax.text(x,y+12,"AB"[player]+" "+site,ha="center")
    ax.set(xlim=(0,480),ylim=(0,240),xlabel="x (ft)",ylabel="y (ft)",title="Pads and alternative horizontal traces")
    ax.set_aspect("equal")
    ax = axes[1]
    for i,c in enumerate(COHORTS):
        g = base[base.cohort==c]
        ax.scatter(np.full(len(g),i),g.best_gap,color="k",marker="x")
        ax.scatter(np.full(len(g),i),g.worst_gap,facecolors="none",edgecolors="k")
    ax.set_xticks(range(5),COHORTS,rotation=15)
    ax.set(ylabel="Planner minus equilibrium payoff sum",title="Best (×) and worst (○) pure equilibrium")
    fig.savefig(out/"placement.png",dpi=150)
    plt.close(fig)
    data = pd.read_csv(physics/"physics.csv")
    fig,axes = plt.subplots(1,3,figsize=(13,4),layout="constrained")
    for ax,col,title in zip(axes,["fraction","peak_MPa","peak_mobile"],
                            ["Dissolved share","Peak buildup (MPa)","Peak mobile saturation"]):
        for variant in ["cell","half_width","box","slower","faster","off","half_day"]:
            g = data[(data.stage==6)&(data.variant==variant)].groupby("grid")[col].mean()
            ax.plot(g.index,g,marker=".",label=variant)
        ax.set(xlabel="Cells per axis",ylabel=title,xticks=[4,8,16])
    axes[0].legend(fontsize=7)
    fig.savefig(physics/"refinement.png",dpi=150)
    plt.close(fig)


def report(root):
    out,physics = root/"p4games",root/"p4physics"
    analyse(out)
    decisions(out)
    figures(out,physics)
    df = pd.read_csv(out/"profiles.csv")
    p = pd.read_csv(physics/"physics.csv")
    summary = dict(profiles=len(df),games=len(df)//len(ACTIONS)**2,
                   physics_cases=len(p)//8,max_mass_error=max(df.mass_error.max(),p.relative_error.max()),
                   max_storage_error_MPa=max(df.storage_error.max(),p.storage_error_MPa.max()),
                   max_bhp_MPa=max(df.A_bhp.max(),df.B_bhp.max()))
    (root/"summary.json").write_text(json.dumps(summary,indent=2))
    print(summary)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    report(parser.parse_args().root)
