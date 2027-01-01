from pathlib import Path
import sys
src=Path('vertical/vertical_240d_code/co2_xyz_solver.py').read_text()
orig='sg_trap_new = np.maximum(sg_trap,np.where(retreat,trapped_target,sg_trap))'
assert src.count(orig)==1
p=Path('dry_code/co2_xyz_solver.py')
if len(sys.argv)==1:
 p.parent.mkdir(exist_ok=True)
 p.write_text(src.replace(orig,'sg_trap_new = sg_trap.copy()  # no new residual trapping'))
 sys.exit()
import co2_xyz_solver
assert Path(co2_xyz_solver.__file__).resolve()==p.resolve()
s=Path('grid_off.py').read_text().replace("Path('off')","Path('dry')").replace('*CASES[6:]]:', '*CASES[6:]][int(sys.argv[1])::3]:').replace("x['dissolved_kg']==0","x['dissolved_kg']==x['trapped_kg']==0").replace("gas=[]","gas=[];pressure=[]").replace("def capture(stage,state,p):gas.append", """def capture(stage,state,p):
            assert not state['sg_trapped'].any() and not state['c_dissolved_kg_m3'].any()
            pressure.append(p.copy())
            gas.append""").replace('gas=gas,records','gas=gas,pressure=pressure,records')
exec(s)
