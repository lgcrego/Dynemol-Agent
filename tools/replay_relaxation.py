"""Causal replay of a pilot and/or adaptive workflow history. Run as a module."""
import argparse,json,csv,sys
from pathlib import Path
from .relaxation_analysis import analyze,history_blocks,Settings

def replay(records,settings=Settings()):
    records=sorted(records,key=lambda x:x['start_time_ps']); result=[]
    for i,r in enumerate(records):
        t,y=history_blocks(records[:i+1]); d=analyze(t,y,settings)
        boundary=r['start_time_ps']+r['duration_ps']
        # Report the actual endpoint of the fully reconstructed blocks.
        if len(t)>=2:
            endpoint=t[-1]+(t[-1]-t[-2])/2
            d['analysis_end_ps']=endpoint
            d['analysis_lag_ps']=max(0.,boundary-endpoint)
            # Forecast is from the analysis endpoint, not the decision boundary.
            if d['remaining_ps'] is not None:
                d['remaining_ps']=max(0.,d['remaining_ps']-d['analysis_lag_ps'])
        result.append({'time_ps':r['start_time_ps']+r['duration_ps'],'blocks':len(t),
            'old_classification':r.get('trends',{}).get('temperature_internal_K',{}).get('classification'),**d})
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('history',nargs='+',type=Path); p.add_argument('--target',type=float,default=300); p.add_argument('--output',type=Path)
    a=p.parse_args(); records=[]
    for f in a.history: records.extend(json.loads(f.read_text()))
    # Duplicates from extensions are not accepted: supply only latest history.
    if len({r['start_time_ps'] for r in records})!=len(records): p.error('overlapping history files')
    result=replay(records,Settings(target=a.target)); text=json.dumps(result,indent=2,allow_nan=False)
    if a.output: a.output.write_text(text+'\n')
    else: print(text)
if __name__=='__main__': main()
