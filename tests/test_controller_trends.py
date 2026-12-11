from tools.controller_trends import classify, assess_csv
import tempfile
from pathlib import Path


def main():
    t = list(range(6))
    for label, levels, rate in [('approaching',[330-2*i for i in t],-2),
                                ('departing',[280-2*i for i in t],-2),
                                ('stagnating',[320]*6,0),
                                ('near_target',[300]*6,0)]:
        assert classify(t,levels,[rate]*6,300,5)['classification']==label
        print(label+': PASS')
    assert classify(t[:3],[320]*3,[0]*3,300,5)['classification']=='insufficient_history'
    print('short history: PASS')
    result=classify([0,2,6],[330,326,318],[-2]*3,300,5)
    assert abs(result['mean_level']-323)<1e-10 and result['estimated_drift']==-10
    print('irregular window: PASS')
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'data.csv'
        p.write_text('stage,time_ps,available_ps,partial,estimated_x,rate_per_ps_x\n'+''.join(f's,{i},{i+.25},0,320,0\n' for i in range(6))+'s,6,6.25,0,1000,1000\ns,5.1,5.2,1,1000,1000\nother,5.2,5.3,0,1000,1000\n')
        assert assess_csv(p,'s',5.5,targets={'x':(300,5)})['x']['classification']=='stagnating'
    print('boundary and partial-block exclusion: PASS')

if __name__=='__main__': main()
