"""Paired stream benchmark for IsaacBatch. Never use report rewards for ranking."""
from collections import Counter
from importlib import import_module
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile
import argparse
import json
import numpy as np
from isaac_bridge.batch_gym import IsaacBatch
from isaac_bridge.late_suite import CONTRACT, NATURAL, summarize


def evaluate(args):
    start=perf_counter()
    with ZipFile(args.pack) as z:
        manifest=json.loads(z.read('manifest.json'))
        contract=manifest['contract']
        if contract not in (CONTRACT,NATURAL):
            raise ValueError('unregistered suite')
        cases=[c for c in manifest['cases'] if c['split']==args.split]
        if not cases or len({(c['seed'],c['floor'],c['room']) for c in cases})!=len(cases):
            raise ValueError('empty set or repeated encounter')
        n=min(args.workers,len(cases))
        policy=None
        replay=None
        if args.verify:
            replay=json.loads(args.verify.read_bytes())
            if replay['contract']!=contract or replay['split']!=args.split or replay['cases']!=cases:
                raise ValueError('report does not describe this case set')
            name=replay['policy']
        elif args.agent:
            module,factory=args.agent.split(':')
            policy=getattr(import_module(module),factory)(n)
            name=args.agent
        else:
            name='idle'
        queue=iter(cases)
        active={}
        results={}
        latency=[]
        batches=Counter()
        decision_frames=0
        paired=0
        forward_s=0.
        ready_start=None
        with IsaacBatch(n,port=args.port,horizon=contract['horizon'],copy=False) as env:
            def begin(i,case,arm):
                active[i]=dict(case=case,arm=arm,actions=[],reward=0.,start=perf_counter())
                options={'state':z.read(case['path']),'park':True} if arm=='agent' else {'reuse':True}
                env.submit_reset({i:options})

            for j in range(n):
                begin(j,next(queue),'agent')
            while env.inflight:
                ready=env.receive(min(env.inflight,max(1,n//2)))
                infer,first,fixed,commands=[],[],[],[]
                for i,r,term,trunc,info in ready:
                    slot=active[i]
                    case,arm=slot['case'],slot['arm']
                    path=case['path']
                    if r is None:
                        if ready_start is None:
                            ready_start=perf_counter()
                        if arm=='agent':
                            latency.append((perf_counter()-slot['start'])*1000)
                    else:
                        slot['reward']+=r
                    if term or trunc:
                        outcome=dict(**info,timeout=trunc,actions=slot['actions'],reward=slot['reward'])
                        if replay and outcome!=replay['results'][path][arm]:
                            raise ValueError(f'non-reproducible outcome for {path} {arm}')
                        results.setdefault(path,{})[arm]=outcome
                        decision_frames+=info['frames']
                        if arm=='agent':
                            begin(i,case,'patrol')
                        else:
                            del active[i]
                            paired+=1
                            if (case:=next(queue,None)) is not None:
                                begin(i,case,'agent')
                            if paired%50==0:
                                print('paired',paired,'seconds',round(perf_counter()-start,2),flush=True)
                        continue
                    t=len(slot['actions'])
                    if replay:
                        action=replay['results'][path][arm]['actions'][t]
                    elif arm=='patrol':
                        action=10*(1+t//8%4)
                    elif policy is None:
                        action=0
                    else:
                        infer.append(i)
                        first.append(r is None)
                        continue
                    slot['actions'].append(action)
                    fixed.append(i)
                    commands.append(action)
                if fixed:
                    env.submit_step(fixed,commands)
                if infer:
                    # Feed only public observation bytes, stable slot IDs and reset flags.
                    t0=perf_counter()
                    obs={key:value[infer] for key,value in env.observations.items()}
                    actions=policy.act_batch(obs,np.asarray(infer),np.asarray(first))
                    forward_s+=perf_counter()-t0
                    batches[len(infer)]+=1
                    env.submit_step(infer,actions)
                    for i,a in zip(infer,actions,strict=True):
                        active[i]['actions'].append(int(a))
        elapsed=perf_counter()-start
    metric=summarize(cases,results,contract)
    report=dict(contract=contract,policy=name,split=args.split,cases=cases,results=results,metrics=metric)
    if replay:
        if any(replay[k]!=v for k,v in report.items()):
            raise ValueError('missing cases or incorrect metrics')
        report['verified']=True
        print('verified',len(results),'paired cases',2*len(results),'trajectories')
    report['timing']=dict(workers=n,seconds=elapsed,frames=decision_frames,x=decision_frames/(30*elapsed),
                          pairs_s=len(results)/elapsed,first_ready_s=ready_start-start,
                          reset_ms_p50_p95=np.percentile(latency,[50,95]).tolist(),
                          batches=dict(batches),forward_s=forward_s)
    with args.out.open('x') as file:
        json.dump(report,file,separators=(',',':'))
    print('scores',metric['overall'],'paired',metric['paired'],'timing',report['timing'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('pack',type=Path)
    cli.add_argument('--out',type=Path,required=True)
    cli.add_argument('--split',choices=['dev','test'],default='dev')
    cli.add_argument('--workers',type=int,default=16)
    cli.add_argument('--port',type=int,default=27910)
    policy=cli.add_mutually_exclusive_group()
    policy.add_argument('--verify',type=Path)
    policy.add_argument('--agent',help='module:factory(n_slots), act_batch(obs,ids,first)')
    evaluate(cli.parse_args())
