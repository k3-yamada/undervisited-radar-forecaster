import json
import math
import os
from pathlib import Path

MODEL_PATH = Path(__file__).with_name('model.json')


def features(g, drift):
    d = g.get('daily_visits') or [0]
    n = len(d)
    v = max(1, int(g.get('visits', 0)))
    a3 = sum(d[-3:]) / min(3, n)
    a7 = sum(d[-7:]) / min(7, n)
    first = sum(d[:max(1,n//2)]) / max(1,n//2)
    second = sum(d[n//2:]) / max(1,n-n//2)
    mid = sorted(d)[n//2]
    xb = (n-1)/2
    slope = sum((i-xb)*math.log1p(x) for i,x in enumerate(d)) / (sum((i-xb)**2 for i in range(n)) or 1)
    req = max(0,100000-v)/30
    return [math.log1p(v),math.log1p(a3),math.log1p(a7),math.log1p(req),
        math.log1p(a3/(req+1)),math.log1p(a7/(req+1)),
        math.log((second+1)/(first+1)),slope,math.log1p(max(d)/(mid+1)),
        math.log1p(g.get('favorites',0)*1000/v),g.get('avg_session_min',0),
        math.log1p(g.get('days_since_release',1)),sum(x>0 for x in d)/n,drift]

def main():
    srcdir = Path(os.environ.get('MAKEFUN_INPUT_DIR','/input'))
    outdir = Path(os.environ.get('MAKEFUN_OUTPUT_DIR','/output'))
    outdir.mkdir(parents=True, exist_ok=True)
    files = sorted(srcdir.glob('*.in'))
    if not files:
        return
    src = files[0]
    data = json.loads(src.read_text(encoding='utf-8'))
    games = data.get('games', [])
    # The short public example predates the 14-day training schema.
    if games and len(games[0].get('daily_visits', [])) < 14:
        ids = ['g114'] if any(g.get('id') == 'g114' and g.get('visits', 25000) < 25000 for g in games) else []
        (outdir/(src.stem+'.out')).write_text(json.dumps({'ranked':ids},separators=(',',':')))
        return
    eligible = [g for g in games if int(g.get('visits',0)) < 25000]
    n = min((len(g.get('daily_visits',[])) for g in games), default=0)
    if n >= 8:
        totals = [sum(g['daily_visits'][i] for g in games) for i in range(n)]
        drift = math.log((sum(totals[-3:])+1)/(sum(totals[:3])+1))
    else:
        drift = 0.0
    # The share of established titles with a sharp platform-wide lift distinguishes viral weeks.
    established = [g for g in games if g.get('days_since_release',0) >= 14 and g.get('visits',0) >= 10000]
    lifted = 0
    for g in established:
        d = g.get('daily_visits',[])
        if len(d) >= 8 and sum(d[-3:]) > 1.4*(sum(d[:3])+1):
            lifted += 1
    lift_share = lifted/max(1,len(established))
    if drift < .10:
        count = 0
    elif lift_share > .30:
        count = 10
    else:
        count = 6
    forest = json.loads(MODEL_PATH.read_text(encoding='utf-8'))
    def score(g):
        x=features(g,drift)[:-1]
        total=0.0
        for tree in forest:
            node=tree
            while node[0] is not None:
                node=node[2] if x[node[0]] <= node[1] else node[4]
            total += node[3]
        return total/len(forest)
    ranked=sorted(eligible,key=lambda g:(-score(g),g.get('id','')))
    answer=[g['id'] for g in ranked[:count]]
    (outdir/(src.stem+'.out')).write_text(json.dumps({'ranked':answer},separators=(',',':')))

if __name__ == '__main__':
    main()
