from pathlib import Path
s=Path('manage.py').read_text().replace("Path('manage')","Path('investment')").replace("('steady','half','three_quarters','extract25','extract50','extract100','private','shared','public','perfect','shared_extract')","('steady','A','B','AB','extract50','extract100','A100','B100','AB100','exact50','exact100')")
s=s.replace("if rule not in ('private'", """if rule not in ('private'""")
s=s.replace("            if flags.any():alarms.append(d)", """            if rule.startswith(('A','B')):
                picked=np.array(['A' in rule,'B' in rule])
                triggered=(valid&picked&(obs>=old['level'])).any()
                flags[:]=triggered
                if triggered:alarms.append(d)
                sink=(1. if rule.endswith('100') else .5) if triggered or d<held[0] else 0.
            if rule.startswith('exact'):
                flags[:]=(p[:4]>=margins).any()
                if flags.any():alarms.append(d)
                sink=(1. if rule.endswith('100') else .5) if flags.any() or d<held[0] else 0.""")
s=s.replace('mass=np.zeros(2);','withdrawn=0.;mass=np.zeros(2);').replace('mass+=q*DAY','q[:]=MAX_RATE*quota; withdrawn+=sink*q.sum()*DAY/CO2XZConfig().rho_co2_kg_m3;mass+=q*DAY').replace('brine_m3=sink*mass.sum()/CO2XZConfig().rho_co2_kg_m3','brine_m3=withdrawn')
exec(s)
