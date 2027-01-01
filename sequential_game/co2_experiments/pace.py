from pathlib import Path
src=Path("feedback.py").read_text().replace("root=Path('feedback')","root=Path('paced')").replace("['fixed','private','shared','forecast_both','forecast_one']","['fixed','steady','quota_one','quota_both']").replace("('forecast_one','forecast_both')","('forecast_one','forecast_both','quota_one','quota_both')").replace("mode=='forecast_both'","mode in ('forecast_both','quota_both')")
src=src.replace('    q=np.minimum(balance,paced*np.where(d<held,old[\'cut\'],1.))', '''    q=np.minimum(balance,paced*np.where(d<held,old['cut'],1.))
    if mode=='steady':
        q=balance/(DEADLINE-d)
    if mode in ['quota_one','quota_both']:
        # Commit to each operator's quota; defer at most the unused slack under the original uncurtailed pace.
        cap=target/DAY/(DEADLINE-14)
        floor=np.maximum(0.,balance-(DEADLINE-d-1)*cap)
        q=np.minimum(balance,np.maximum(floor,np.minimum(cap,balance/(DEADLINE-d-14) if d<DEADLINE-14 else cap)*np.where(d<held,old['cut'],1.)))
        assert np.all(q<=cap+1e-10)''')
assert 'cap=target' in src
exec(src)
