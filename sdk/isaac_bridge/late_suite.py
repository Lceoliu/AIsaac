"""ABP late combat benchmark. Scenarios are not natural play or training data."""
from collections import defaultdict
from itertools import combinations
import numpy as np
from .bench_profile import NO_408

CONTRACT = dict(suite='IsaacBench/ABP-Late-v1', env='IsaacRL/ABP-v0', profile=NO_408,
                actions=720, repeat=4, wire=2026111803, task='room', horizon=256,
                exclude=[408], floors=[5,6,7,8], split_unit='donor', source='transplant',
                metric='macro-floor-tail-donor', rare_max_seeds=2, pair_max_seeds=1)
NATURAL=dict(CONTRACT,suite='IsaacBench/ABP-Natural-v1',metric='macro-seed',
             split_unit='seed',source='natural',floors=list(range(1,9)))


def load_entrance(instance,tape):
    """Retry a lost root only before step zero. Never retry a mismatch or outcome."""
    import os
    from contextlib import closing
    from .bench_profile import init_profile
    from .disk_state import DiskState
    from .env import BridgeError
    attempts = 3 if tape.events else 2
    for attempt in range(attempts):
        try:
            if not tape.events:
                return DiskState.load_state(instance, tape)
            stage = DiskState.load_state(instance, tape, alarm=8)
            break
        except (BridgeError, TimeoutError) as exc:
            lost = isinstance(exc, BridgeError) and str(exc) == 'connection closed by game'
            stage_timeout = tape.events and isinstance(exc, TimeoutError)
            if attempt + 1 == attempts or not (lost or stage_timeout):
                raise
            print('relaunch root before step 0',tape.seed,repr(exc),flush=True)
            instance.relaunch()
            init_profile(instance,os.environ['ISAAC_ABP_FULL_PROFILE'])
            if instance.profile!=NO_408:
                raise ValueError('root profile changed')
    # The short stage watchdog must not limit interactive clients.
    with closing(stage):
        return stage.fork()


def frequency(donors):
    """Observe each donor seed once per feature, irrespective of its lifetime."""
    singles, pairs = defaultdict(set), defaultdict(set)
    for seed,_,inv in donors:
        ids = sorted(i for i,n in inv if n and i not in (105,408))
        for i in ids:
            singles[i].add(seed)
        for pair in combinations(ids,2):
            pairs[pair].add(seed)
    return ({k:len(v) for k,v in singles.items()}, {k:len(v) for k,v in pairs.items()})


def tail(inv, freq):
    singles,pairs = freq
    ids = sorted(i for i,n in inv if n and i not in (105,408))
    return any(singles.get(i,0) in (1,2) and any(
        pairs.get(tuple(sorted((i,j))))==1 for j in ids if j!=i) for i in ids)


def pools(donors):
    """One donor and split per inventory; never transplant an excluded item."""
    freq = frequency(donors)
    selected = {}
    for seed,level,inv in sorted(donors):
        ids = tuple(sorted(i for i,n in inv if i!=105 for _ in range(n)))
        if level>=4 and len(set(ids))>=2 and 408 not in ids:
            selected.setdefault(ids,(seed,level,inv))
    buckets = defaultdict(list)
    for ids,(seed,level,inv) in selected.items():
        buckets[('dev' if seed%10==0 else 'test',tail(inv,freq))].append((seed,level,ids))
    return buckets,freq


OUTCOMES=('success','death','left_room','timeout')
METRICS=(*OUTCOMES,'clean_clear','clear_64','clear_128','capped_steps','hurt')


def measures(score):
    win=score['success']
    if sum(score[k] for k in OUTCOMES)!=1 or not 1<=score['steps']<=CONTRACT['horizon']:
        raise ValueError('invalid episode outcome')
    return [*(float(score[k]) for k in OUTCOMES),win and score['hurt']==0,
            win and score['steps']<=64,win and score['steps']<=128,
            score['steps'] if win else CONTRACT['horizon'],score['hurt']]


def summarize(cases,results,contract=CONTRACT):
    """One vote per donor within each of 4 floors x 2 rarity bins, paired by case.

    Resampling unit = source donor seed, not clone, game seed or frame.
    Keep all occurrences of a donor together, including across strata.
    """
    paths={c['path'] for c in cases}
    if len(paths)!=len(cases) or set(results)!=paths:
        raise ValueError('missing, extra or duplicate cases')
    natural=contract==NATURAL
    unit=contract['split_unit']
    donors=sorted({c[unit] for c in cases})
    col={s:i for i,s in enumerate(donors)}
    cells=[None] if natural else [(f,r) for f in CONTRACT['floors'] for r in (False,True)]
    counts=np.zeros((len(cells),len(donors)),int)
    total=np.zeros((*counts.shape,2,len(METRICS)))
    policies=('patrol','agent')
    for c in cases:
        pair=results[c['path']]
        ij=0 if natural else cells.index((c['floor'],c['rare']))
        ij=ij,col[c[unit]]
        counts[ij]+=1
        total[ij]+=[measures(pair[k]) for k in policies]
    n=(counts>0).sum(axis=1)
    if not n.all():
        raise ValueError('a floor/rarity cell is empty')
    donor_means=total/np.maximum(counts[:,:,None,None],1)
    rates=donor_means.sum(axis=1)/n[:,None,None]

    def section(ids):
        return dict(cases=int(counts[ids].sum()),clusters=int((counts[ids].sum(axis=0)>0).sum()),
                    **{k:dict(zip(METRICS,rates[ids,i].mean(axis=0).tolist())) for i,k in enumerate(policies)})
    summary=dict(overall=section(list(range(len(cells)))),unit=unit)
    if natural:
        # Conditional scores among the seeds actually reaching each slice.
        def slice_score(rows):
            groups=defaultdict(list)
            for row in rows:
                groups[row['seed']].append([measures(results[row['path']][k]) for k in policies])
            scores=np.mean([np.mean(group,axis=0) for group in groups.values()],axis=0)
            return dict(cases=len(rows),clusters=len(groups),
                        **{k:dict(zip(METRICS,scores[i].tolist())) for i,k in enumerate(policies)})
        summary['by_floor']={str(f):slice_score([c for c in cases if c['floor']==f])
                             for f in sorted(set(c['floor'] for c in cases))}
        summary['by_rarity']={key:slice_score(rows) for j,key in enumerate(('other','rare'))
                              if (rows:=[c for c in cases if c['rare']==bool(j)])}
    else:
        summary['by_floor']={str(f):section([i for i,(v,r) in enumerate(cells) if v==f]) for f in CONTRACT['floors']}
        summary['by_rarity']={key:section(list(range(j,8,2))) for j,key in enumerate(('other','rare'))}
        summary['cells']={f'F{f}-{int(r)}':section([i]) for i,(f,r) in enumerate(cells)}
    for i,key in enumerate(policies):
        summary['overall'][key]['raw']={k:int(total[:,:,i,j].sum()) for j,k in enumerate(OUTCOMES)}
    # Same draw for both agents and all eight cells. Drop draws lacking a whole stratum.
    rng=np.random.default_rng(57)
    w=rng.multinomial(len(donors),np.full(len(donors),1/len(donors)),size=4096)
    den=w@(counts>0).T
    valid=(den>0).all(axis=1)
    diffs=donor_means[:,:,1,0]-donor_means[:,:,0,0]
    deltas=((w[valid]@diffs.T)/den[valid]).mean(axis=1)
    summary['paired']=dict(delta=float((rates[:,1,0]-rates[:,0,0]).mean()),
                           ci95=np.quantile(deltas,[.025,.975]).tolist(),usable_draws=int(valid.sum()))
    return summary
