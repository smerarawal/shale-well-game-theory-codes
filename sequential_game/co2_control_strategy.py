"""Finite policy game with solver trajectories and synthetic risk costs."""
import argparse, csv, itertools, json, time
from pathlib import Path
import numpy as np
from co2_xz_solver import CO2XZConfig, CO2XZSolver, initial_state
from co2_pipeline_game import dispatch_mass
from run_co2_multiplayer_placement import load_geologies

POLICIES=('fixed','pressure','operational')
EFFORT=(0.,2.,5.)
SETTINGS=dict(stages=6,limit_mpa=6.,slope_mpa_per_nominal_rate=5.,
              ramp=.5,minimum=.25,restart_wait=1,restart_cost=.1,
              pipe_fraction=.75,risk_base=.01,beta=.35,gamma=1.,consequence=500.,
              effort_cost=list(EFFORT),risk_multipliers=[1.,.75,.5])


def write_csv(path, rows):
    if not rows: return
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def equilibria(u, allowed=None, tol=1e-8):
    n,m=u.shape[:2]
    if allowed is None: allowed=np.ones((n,m),dtype=bool)
    return [(i,j) for i in range(n) for j in range(m) if allowed[i,j]
            and all(not allowed[k,j] or u[k,j,0]<=u[i,j,0]+tol for k in range(n))
            and all(not allowed[i,k] or u[i,k,1]<=u[i,j,1]+tol for k in range(m))]


def run(data,out):
    out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((data/'dataset_config.json').read_text())['parameters']
    q=float(cfg.get('rate_m3_s',cfg.get('rate_m3_s_per_operator',1e-7)))
    seconds=float(cfg.get('stage_days',30))*86400
    geos=load_geologies(data,['friendly','intermediate','challenging','tarbert','upper_ness'],1)
    if len(geos)!=5: raise ValueError('Five cohorts required')
    (out/'settings.json').write_text(json.dumps(dict(**SETTINGS,nominal_rate_m3_s=q,stage_seconds=seconds,
        scenarios=['continuous','operator_0_out_stage_3'],units='normalized payoff units; synthetic risk and pressure proxy'),indent=2))
    stages=[]; games=[]; payrows=[]; tick=time.monotonic()
    actions=list(itertools.product(POLICIES,range(3)))
    for geo in geos:
      solver=CO2XZSolver(CO2XZConfig(dx_ft=geo['dx_ft'],dy_ft=geo['dy_ft'],dz_ft=geo['dz_ft'],
        solubility_kg_m3_brine=float(cfg.get('solubility_kg_m3',30)),
        dissolution_rate_s_inv=float(cfg.get('dissolution_rate_s',2e-7)),
        land_coefficient=float(cfg.get('land_coefficient',2)),max_dt_s=float(cfg.get('max_dt_days',1))*86400,
        max_steps=int(cfg.get('max_steps',20000))))
      nz,nx=geo['phi'].shape; sites=[(nz-2,nx//3),(nz-2,2*nx//3)]
      unit=q*seconds*solver.cfg.rho_co2_kg_m3
      for outage in (False,True):
        label='outage' if outage else 'continuous'; physical={}
        for policies in itertools.product(POLICIES,repeat=2):
          state=initial_state((nz,nx)); prev=np.zeros(2); wait=np.zeros(2,dtype=int)
          mass=np.zeros(2); restarts=np.zeros(2); peak=np.zeros(2); max_sat=np.zeros(2); breach=False
          for t in range(SETTINGS['stages']):
            base=np.array([state['p_pa'][z,x]/1e6 for z,x in sites])
            sat=np.array([state['sg_mobile'][z,x]+state['sg_trapped'][z,x] for z,x in sites])
            target=np.ones(2)
            if outage and t==2: target[0]=0
            for i,policy in enumerate(policies):
              if policy!='fixed': target[i]=min(target[i],max(0.,(SETTINGS['limit_mpa']-base[i])/SETTINGS['slope_mpa_per_nominal_rate']))
              if policy=='operational':
                target[i]=min(target[i],prev[i]+SETTINGS['ramp'])
                if wait[i]>0: target[i]=0
                if target[i]<SETTINGS['minimum']: target[i]=0
            actual=dispatch_mass(target,2*SETTINGS['pipe_fraction'],'proportional')
            for i,policy in enumerate(policies):
              if policy=='operational' and actual[i]<SETTINGS['minimum']: actual[i]=0
            wells=[(*sites[i],float(actual[i]*q)) for i in range(2) if actual[i]>0]
            state,diag,_=solver.advance(geo['kx_mD'],geo['kz_mD'],geo['phi'],state,wells,seconds)
            injected=actual*unit; mass+=injected
            proxy=base+SETTINGS['slope_mpa_per_nominal_rate']*actual
            peak=np.maximum(peak,proxy); max_sat=np.maximum(max_sat,sat)
            breach=breach or bool(np.any(proxy>SETTINGS['limit_mpa']+1e-9))
            for i in range(2):
              restart=bool(t>0 and prev[i]==0 and actual[i]>0)
              restarts[i]+=restart
              stages.append(dict(cohort=geo['cohort'],geology=geo['geology_seed'],scenario=label,
                policy_i=policies[0],policy_j=policies[1],stage=t+1,operator=i,
                requested_fraction=0. if outage and t==2 and i==0 else 1.,realised_fraction=actual[i],
                injected_kg=injected[i],base_buildup_mpa=base[i],pressure_proxy_mpa=proxy[i],
                grid_peak_end_mpa=diag['pmax_pa']/1e6,restart=restart,
                mass_residual_kg=diag['mass_balance_residual_kg']))
              if policies[i]=='operational':
                if prev[i]>0 and actual[i]==0: wait[i]=SETTINGS['restart_wait']
                elif wait[i]>0: wait[i]-=1
            prev=actual.copy()
          physical[policies]=(mass,restarts,peak,max_sat,breach)
        u=np.zeros((len(actions),len(actions),2)); allowed=np.ones(u.shape[:2],dtype=bool)
        for a,(pi,ei) in enumerate(actions):
          for b,(pj,ej) in enumerate(actions):
            mass,rs,peak,sat,breach=physical[(pi,pj)]
            logit=np.log(SETTINGS['risk_base']/(1-SETTINGS['risk_base']))+SETTINGS['beta']*peak+SETTINGS['gamma']*sat
            prob=1/(1+np.exp(-logit)); effort=np.array([ei,ej]); costs=np.array(EFFORT)[effort]
            risk=prob*np.array(SETTINGS['risk_multipliers'])[effort]
            # Normalize storage credit to nominal well-stage mass before subtracting scenario costs.
            u[a,b]=mass/unit-rs*SETTINGS['restart_cost']-costs-risk*SETTINGS['consequence']
            allowed[a,b]=not breach
        ordinary=equilibria(u); capped=equilibria(u,allowed)
        feasible=list(zip(*np.where(allowed)))
        opt=max(feasible,key=lambda p:float(u[p].sum())) if feasible else None
        best=max(capped,key=lambda p:float(u[p].sum())) if capped else None
        for a,(pi,ei) in enumerate(actions):
          for b,(pj,ej) in enumerate(actions):
            payrows.append(dict(cohort=geo['cohort'],geology=geo['geology_seed'],scenario=label,
              policy_i=pi,policy_j=pj,effort_i=EFFORT[ei],effort_j=EFFORT[ej],
              payoff_i=u[a,b,0],payoff_j=u[a,b,1],welfare=u[a,b].sum(),
              cap_proxy_feasible=bool(allowed[a,b]),ordinary_nash=(a,b) in ordinary,
              cap_nash=(a,b) in capped,coordinator=(a,b)==opt))
        games.append(dict(cohort=geo['cohort'],geology=geo['geology_seed'],scenario=label,
          ordinary_nash_count=len(ordinary),cap_nash_count=len(capped),
          coordinator_welfare=float(u[opt].sum()) if opt else None,
          best_cap_nash_welfare=float(u[best].sum()) if best else None,
          cap_nash_regret=float(u[opt].sum()-u[best].sum()) if opt and best else None))
        write_csv(out/'stage_results.csv',stages); write_csv(out/'policy_game.csv',payrows); write_csv(out/'game_summary.csv',games)
        print(geo['cohort'],label,'elapsed minutes',round((time.monotonic()-tick)/60,2),flush=True)
    (out/'complete.json').write_text(json.dumps(dict(complete=True,games=len(games))))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); run(a.data,a.out)
