"""Research pilot with synthetic well-pressure proxy and existing x-z solver."""
import argparse, csv, itertools, json
from pathlib import Path
import numpy as np
from co2_xz_solver import CO2XZConfig, CO2XZSolver, initial_state
from run_co2_multiplayer_placement import load_geologies
from co2_pipeline_game import dispatch_mass


def run(data, out):
    out.mkdir(parents=True, exist_ok=True)
    cfg=json.loads((data/'dataset_config.json').read_text())['parameters']
    q0=float(cfg.get('rate_m3_s',cfg.get('rate_m3_s_per_operator',1e-7)))
    days=float(cfg.get('stage_days',30)); seconds=days*86400
    cohorts=['friendly','intermediate','challenging','tarbert','upper_ness']
    geos=load_geologies(data,cohorts,1)
    if len(geos)!=5: raise ValueError('All five cohorts required')
    settings=dict(stages=6,rate_scale=1.,pressure_proxy_limit_mpa=6.,
                  proxy_slope_mpa_per_nominal_rate=5.,ramp_fraction=0.5,
                  minimum_fraction=0.25,restart_wait_stages=1,pipeline_fraction=0.75,
                  storage_value_per_kg=1.,restart_cost_units=0.1,
                  risk_base=0.01,risk_pressure_beta=0.35,risk_saturation_gamma=1.,
                  incident_consequence_units=500.,safety_cost_units=[0.,2.,5.],
                  safety_risk_multipliers=[1.,0.75,0.5])
    (out/'settings.json').write_text(json.dumps(settings,indent=2))
    rows=[]; risk=[]
    for geo in geos:
        solver=CO2XZSolver(CO2XZConfig(dx_ft=geo['dx_ft'],dy_ft=geo['dy_ft'],dz_ft=geo['dz_ft'],
             solubility_kg_m3_brine=float(cfg.get('solubility_kg_m3',30)),
             dissolution_rate_s_inv=float(cfg.get('dissolution_rate_s',2e-7)),
             land_coefficient=float(cfg.get('land_coefficient',2)),
             max_dt_s=float(cfg.get('max_dt_days',1))*86400,max_steps=int(cfg.get('max_steps',20000))))
        nz,nx=geo['phi'].shape
        sites=[(nz-2,nx//3),(nz-2,2*nx//3)]
        for policies in itertools.product(['fixed','pressure','operational'],repeat=2):
            state=initial_state((nz,nx)); prev=np.zeros(2); off=np.zeros(2,dtype=int)
            for t in range(settings['stages']):
                base=np.array([state['p_pa'][z,x]/1e6 for z,x in sites])
                sat=np.array([state['sg_mobile'][z,x]+state['sg_trapped'][z,x] for z,x in sites])
                req=np.ones(2); target=req.copy()
                for i,policy in enumerate(policies):
                    if policy!='fixed':
                        target[i]=min(req[i],max(0.,(settings['pressure_proxy_limit_mpa']-base[i])/settings['proxy_slope_mpa_per_nominal_rate']))
                    if policy=='operational':
                        target[i]=min(target[i],prev[i]+settings['ramp_fraction'])
                        if 0<off[i]<=settings['restart_wait_stages'] and prev[i]==0 and t>0: target[i]=0.
                        if target[i]<settings['minimum_fraction']: target[i]=0.
                actual=dispatch_mass(target,settings['pipeline_fraction']*2,'proportional')
                # Curtailment can put an operating well below its minimum.
                for i,policy in enumerate(policies):
                    if policy=='operational' and actual[i]<settings['minimum_fraction']: actual[i]=0.
                wells=[(*sites[i],float(actual[i]*q0)) for i in range(2) if actual[i]>0]
                state,diag,_=solver.advance(geo['kx_mD'],geo['kz_mD'],geo['phi'],state,wells,seconds)
                mass=actual*q0*seconds*solver.cfg.rho_co2_kg_m3
                for i in range(2):
                    restart=bool(prev[i]==0 and actual[i]>0 and t>0)
                    rows.append(dict(cohort=geo['cohort'],geology=geo['geology_seed'],policy_i=policies[0],policy_j=policies[1],stage=t+1,operator=i,
                        base_buildup_mpa=base[i],local_saturation=sat[i],requested_fraction=req[i],pressure_target_fraction=target[i],
                        realised_fraction=actual[i],injected_kg=mass[i],pressure_proxy_mpa=base[i]+settings['proxy_slope_mpa_per_nominal_rate']*actual[i],
                        stage_end_grid_peak_mpa=diag['pmax_pa']/1e6,restart=restart,
                        payoff=mass[i]*settings['storage_value_per_kg']-restart*settings['restart_cost_units'],
                        mass_residual_kg=diag['mass_balance_residual_kg']))
                off=np.where(actual==0,off+1,0); prev=actual.copy()
            for i,(z,x) in enumerate(sites):
                dp=max(0.,float(state['p_pa'][z,x])/1e6)
                s=float(state['sg_mobile'][z,x]+state['sg_trapped'][z,x])
                logit=np.log(settings['risk_base']/(1-settings['risk_base']))+settings['risk_pressure_beta']*dp+settings['risk_saturation_gamma']*s
                prob=1/(1+np.exp(-logit))
                for cost,mult in zip(settings['safety_cost_units'],settings['safety_risk_multipliers']):
                    risk.append(dict(cohort=geo['cohort'],policy_i=policies[0],policy_j=policies[1],operator=i,
                        synthetic_probability=prob*mult,safety_cost=cost,expected_cost=cost+prob*mult*settings['incident_consequence_units']))
    for name,records in [('stage_results.csv',rows),('risk_sensitivity.csv',risk)]:
        with (out/name).open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--data',type=Path,required=True); p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); run(a.data,a.out)
