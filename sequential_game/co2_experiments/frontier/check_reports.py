from pathlib import Path
import os,json,torch
os.environ['LOCAL_SMOKE']='1'
torch.set_num_threads(2)
for cell in json.loads(Path('CO2_3D_Frontier.ipynb').read_text())['cells'][1:-1]:
    exec(''.join(cell['source']))
work=Path('report_test');work.mkdir(exist_ok=True)
v=Y[test]
rows=evaluate('exact',v,-1,None,v[:,12:].amax(space),welltarget[test])
report(rows,True)
g=pd.read_csv(work/'gates.csv')
assert g.false_safe.sum()==g.rejected_safe.sum()==0
print(pd.read_csv(work/'replay.csv').query('cap==.35'))
