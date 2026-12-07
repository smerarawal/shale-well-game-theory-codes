"""Build black-and-white, vector figures for the weekly research results."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json
import math
import sys
import pandas as pd
from reportlab.graphics import renderSVG
from reportlab.graphics.shapes import Drawing, Group, Line, Rect, String
from reportlab.lib.colors import black, white

DOWNLOADS=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/"Downloads"
OUT=Path("output/CO2_Weekly_Figures")
OUT.mkdir(parents=True,exist_ok=True)
figures=[]


def read(name,file,as_json=False,local=False):
    with ZipFile((Path("output") if local else DOWNLOADS)/name) as z:
        leaf=next(x for x in z.namelist() if Path(x).name==file)
        data=z.read(leaf)
        return json.loads(data) if as_json else pd.read_csv(BytesIO(data))


def text(x,y,s,size=14,bold=False,anchor="start"):
    return String(x,y,str(s),fontName="Helvetica-Bold" if bold else "Helvetica",
                  fontSize=size,fillColor=black,textAnchor=anchor)


def save(name,title,context,panels,source,note,source_archive):
    width=1080
    drawing=Drawing(width,570)
    drawing.add(Rect(0,0,width,570,fillColor=white,strokeColor=None))
    drawing.add(text(42,524,title,25,True))
    drawing.add(text(42,492,context,13))
    for i,box in enumerate(panels):
        group=Group()
        if len(panels)==1:
            group.translate(170,147)
        else:
            group.translate(57+520*i,147)
        for shape in box.contents:
            group.add(shape)
        drawing.add(group)
    drawing.add(text(42,49,note,12,True))
    drawing.add(text(42,27,source,10))
    path=OUT/f"{name}.svg"
    renderSVG.drawToFile(drawing,str(path))
    figures.append(dict(file=path.name,title=title,context=context,note=note,source=source_archive))


def bars(title,labels,series,max_y=None,log=False,width=450):
    g=Group()
    y0=36
    height=220
    x0=45
    if max_y is None:
        max_y=max(v for _,values,_ in series for v in values)
        max_y=max(1.,math.ceil(max_y*1.22*10)/10)
    def y(v):
        if log:
            return height*math.log10(max(v,1.))/math.log10(max_y)
        return height*v/max_y
    g.add(text(0,299,title,16,True))
    g.add(Line(x0,y0,width-10,y0,strokeColor=black))
    g.add(Line(x0,y0,x0,y0+height,strokeColor=black))
    ticks=[10**i for i in range(int(math.log10(max_y))+1)] if log else [0,max_y/2,max_y]
    for tick in ticks:
        pos=y0+y(tick)
        g.add(Line(x0-4,pos,x0,pos,strokeColor=black))
        g.add(text(x0-8,pos-4,f"{tick:.3g}",10,anchor="end"))
    available=width-x0-10
    cell=available/len(labels)
    bw=min(cell*.62/len(series),44)
    for i,label in enumerate(labels):
        center=x0+(i+.5)*cell
        g.add(text(center,12,label,11,anchor="middle"))
        for j,(_,v,solid) in enumerate(series):
            x=center+(j-(len(series)-1)/2)*bw
            value=v[i]
            h=y(value)
            g.add(Rect(x-bw*.43,y0,bw*.86,max(h,.6),strokeColor=black,fillColor=black if solid else white))
            fmt=f"{value:.2f}" if 0<value<10 else f"{value:.1f}" if value<100 else f"{value:,.0f}"
            g.add(text(x,y0+h+7,fmt,10,anchor="middle"))
    for j,(label,_,solid) in enumerate(series):
        x=40+220*j
        yy=-31
        g.add(Rect(x,yy,11,9,strokeColor=black,fillColor=black if solid else white))
        g.add(text(x+17,yy-1,label,11))
    return g


def line_panel(title,labels,series,max_y):
    g=Group()
    w=450
    x0=44
    base=36
    h=220
    g.add(text(0,299,title,16,True))
    g.add(Line(x0,base,w-12,base,strokeColor=black))
    g.add(Line(x0,base,x0,base+h,strokeColor=black))
    for i in range(5):
        value=max_y*i/4
        y=base+h*i/4
        g.add(text(x0-7,y-4,f"{value:g}",10,anchor="end"))
        g.add(Line(x0-4,y,x0,y,strokeColor=black))
    for j,(label,vals,solid) in enumerate(series):
        positions=[(x0+18+i*(w-x0-38)/(len(labels)-1),base+v*h/max_y) for i,v in enumerate(vals)]
        for (x1,y1),(x2,y2) in zip(positions,positions[1:]):
            l=Line(x1,y1,x2,y2,strokeColor=black,strokeWidth=1.4)
            if not solid: l.strokeDashArray=[4,4]
            g.add(l)
        for i,(x,y) in enumerate(positions):
            g.add(Rect(x-3,y-3,6,6,strokeColor=black,fillColor=black if solid else white))
            if j==0: g.add(text(x,12,labels[i],11,anchor="middle"))
        x=40+220*j
        g.add(Rect(x,-31,11,9,strokeColor=black,fillColor=black if solid else white))
        g.add(text(x+17,-32,label,11))
    return g


p=read("co2_surrogate_first_results.zip","pressure_stage_metrics.csv")
print("diagnostic columns",list(p.columns))
hard=p[(p.stage==6)&(p.family=="baseline")&(p.estimator=="mean_peak_pa")
       &p.role.isin(["retrospective_test","shift_stress"])]
cohorts=["challenging","upper_ness"]
names=["Challenging","Upper Ness"]
def selected(frame,cohort,method,field):
    return float(frame[(frame.cohort==cohort)&(frame.method==method)][field].iloc[0])
def choose(frame,cohort,mode,field):
    return float(frame[(frame.cohort==cohort)&(frame["mode"]==mode)][field].iloc[0])
save("01_pressure_rollout_drift","Pressure error grows when predictions feed back",
 "Baseline ensemble at stage six. Ten retrospective geologies in each cohort.",
 [bars(label,["Peak MAE","p95 underprediction"],
        [(kind,[choose(hard,c,mode,"mae_mpa"),choose(hard,c,mode,"p95_under_mpa")],solid)
         for kind,mode,solid in [("True input state","teacher_forced",False),("Recursive","recursive",True)]],14)
  for c,label in zip(cohorts,names)],
 "Both panels in MPa. Positive underprediction means the solver pressure was higher.",
 "Data: pressure_stage_metrics.csv","co2_surrogate_first_results.zip")

p=read("co2_pressure_refinement_results.zip","pressure_summary.csv")
methods=["ccs_gnn_recursive","frozen_pred_both_4","frozen_pred_both_16","frozen_pred_extrapolated"]
save("02_pressure_physics_gain","Physics refinement cuts the pressure tail",
 "Predicted starting states. 162 saved action rows per cohort, across three geologies each.",
 [bars(label,["GNN","4 steps","16 steps","Extrap."],[("p95 underprediction, MPa",
    [selected(p,c,m,"p95_under_mpa") for m in methods],True)],30)
  for c,label in zip(cohorts,names)],
 "Extrapolation = twice the eight-step pressure field minus the four-step field before taking the peak.",
 "Data: pressure_summary.csv","co2_pressure_refinement_results.zip")

s=read("co2_scaling_retest_results.zip","state_results.csv")
g=s.groupby("operators").sum(numeric_only=True)
counts=s.groupby("operators").size()
ns=[f"{i} ops" for i in g.index]
save("03_measured_search_scaling","Solver verification saves more as the menu grows",
 "Timing covers measured stage-level inference and verification, not notebook startup.",
 [bars("Total solver calls, log scale",ns,[("CCS-GNN Top 3",g.verified_calls.tolist(),True),
                                     ("Full menu",g.full_menu_calls.tolist(),False)],10000,True),
  bars("Total elapsed time (s), log scale",ns,[("CCS-GNN Top 3",g.verified_total_s.tolist(),True),
                                     ("Full menu",g.full_solver_s.tolist(),False)],600,True)],
 "Top 3 matched the best feasible score in all 100 states. At two operators, full enumeration was faster.",
 "Data: state_results.csv, grouped by operator count","co2_scaling_retest_results.zip")

save("04_action_id_vs_score","At eight operators the best score often has ties",
 "Stage decisions matched full enumeration on the same input states.",
 [bars("Share of states (%)",ns,
    [("Same action ID",(100*g.exact_match/counts).tolist(),False),
     ("Equal best score",(100*g.near_optimal/counts).tolist(),True)],115,width=740)],
 "At eight operators, the full menu sometimes found a lower-pressure action with the same throughput.",
 "Data: state_results.csv, each group interpreted at its own sample size","co2_scaling_retest_results.zip")

r=read("CO2_Deep_Static_Game_Results.zip","static_by_operator_count.csv",local=True)
save("05_nash_and_cap","Nash stability can coexist with a pressure breach",
 "Exact ordinary and cap-feasible equilibrium checks for the 259 saved games.",
 [bars("Share of games (%)",["2 ops","4 ops","8 ops"],
    [("At least one above-cap Nash",(100*r.cases_with_unsafe_pure/r.cases).tolist(),True),
     ("No cap-feasible ordinary Nash",(100*r.cases_without_safe_ordinary_nash/r.cases).tolist(),False)],
     114,width=740)],
 "Case counts are 240, 16 and 3. The operator groups differ in scenario mix.",
 "Data: static_by_operator_count.csv","CO2_Deep_Static_Game_Results.zip")

save("06_convergence_and_ties","Reaching Nash and settling on one profile differ",
 "Paired cyclic best-response experiments, 50 starts per saved game under each tie rule.",
 [bars("Settlement at one profile (%)",["2 ops","4 ops","8 ops"],
    [("Random ties",[36.7,75.0,66.7],False),("Keep current on ties",[100.,100.,100.],True)],
    115,width=740)],
 "All sampled paths hit the Nash set. Random tie-breaking often continued switching within it.",
 "Data: static_summary.json from the paired archived reanalysis","CO2_Equilibrium_Local_Results.zip")

g=read("co2_extended_equilibrium_results.zip","learning_checkpoints.csv")
save("07_learning_regret","Empirical deviation gains fall under regret matching",
 "Average empirical CCE deviation gains on two- and four-operator archived games.",
 [line_panel(f"{n} operators, model payoff units",["25","100","300"],
   [(label,g[(g.operators==n)&(g.method==method)].groupby("iteration").cce_gap.mean().tolist(),solid)
     for label,method,solid in [("Fictitious play","fictitious_play",False),
                                ("Regret matching","regret_matching",True)]],8)
  for n in (2,4)],
 "A small empirical deviation gain measures incentives. Pressure breaches can still occur.",
 "Data: learning_checkpoints.csv","co2_extended_equilibrium_results.zip")

g=read("CO2_Pressure_Binding_Game_Results.zip","pressure_binding_summary.csv",local=True)
g["method"]=g.policy
arms=["ordinary_nash","pressure_charge_1","pressure_charge_2","exact_hard_cap_coordinator"]
save("08_binding_dynamic_charges","The same pressure charge behaves differently across layouts",
 "Exact three-stage equilibria in two pressure-binding layouts, with two rates per operator.",
 [bars(label,["Nash","Charge 1","Charge 2","Capped"],
    [("Path peak pressure (MPa)",[selected(g,c,m,"peak_mpa") for m in arms],True)],18)
  for c,label in zip(cohorts,names)],
 "The illustrative cap is 5 MPa. Charges 1 and 2 reached the capped outcome on Upper Ness only.",
 "Data: pressure_binding_summary.csv","CO2_Pressure_Binding_Game_Results.zip")

g=read("co2_paired_stress_placement_results.zip","placement_summary.csv")
g["method"]=g.arm
arms=["reference","control_only","placement_only","joint"]
save("09_four_way_placement_control","Placement and rate control solve different bottlenecks",
 "One stage, best cap-feasible planner outcomes on the same two geometries.",
 [bars(label,["Fixed","Rate","Site","Joint"],
    [("Injected mass (kg)",[selected(g,c,m,"mass_kg") for m in arms],True)],200)
  for c,label in zip(cohorts,names)],
 "Challenging: moving wells cut peak pressure at the same joint and rate-only mass.",
 "Data: placement_summary.csv","co2_paired_stress_placement_results.zip")

d=[read("co2_paired_stress_placement_results (1).zip",f"two_stage_{i}.json",True)
   for i in (241042,2141027)]
save("10_two_stage_placement","Placement gains persist across two stages",
 "Both the original and selected layout receive exact rate control under the same cap.",
 [bars("Total injected mass (kg)",names,[("Original sites",[x["baseline"]["mass_kg"] for x in d],False),
                        ("Selected sites",[x["selected"]["mass_kg"] for x in d],True)],400),
  bars("Highest stage-end pressure (MPa)",names,[("Original sites",[x["baseline"]["peak_mpa"] for x in d],False),
                        ("Selected sites",[x["selected"]["peak_mpa"] for x in d],True)],5.3)],
 "Selected sites were chosen in the first-stage siting study, then held fixed for this comparison.",
 "Data: two_stage_241042.json and two_stage_2141027.json","co2_paired_stress_placement_results (1).zip")

mix=read("CO2_Mixed_Support_Results.zip","mixed_support_summary.json",True,local=True)
save("11_mixed_nash","Mixed strategies appeared in most two-player games",
 "Positive-support enumeration and independent unilateral gain checks.",
 [bars("Number of archived games",["Two-player games","Any mixing","Both players mix"],
        [("Games",[mix["two_player_games"],mix["games_with_mixing"],
                   mix["games_with_both_mixing"]],True)],280,width=740)],
 "A game is counted once per category. The two mixing categories overlap.",
 "Data: mixed_support_summary.json","CO2_Mixed_Support_Results.zip")

(OUT/"Figure_Index.md").write_text("# Weekly CO₂ results figures\n\n"+
    "\n".join(f"## {i+1}. {f['title']}\n\n![{f['title']}]({f['file']})\n\n{f['context']} {f['note']}\n\nData: {f['source']}\n"
              for i,f in enumerate(figures)),encoding="utf-8")
(OUT/"figure_sources.json").write_text(json.dumps(figures,indent=2),encoding="utf-8")
print(f"Exported {len(figures)} editable vector figures.")
