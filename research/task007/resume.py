"""Task 007 interruption-only continuation. Original evidence is immutable.
Execute this file with the frozen checkout as cwd and PYTHONPATH. No target
calls are made until the exact, separately approved 4,992 TEU audit is verified.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import sys
import time
from threading import Lock
from unittest.mock import patch

import bridgestan as bs
import numpy as np
from research.task005 import run as historical
from research.task005.backend import NativeStan
from research.task006 import run as paired
from research.task007 import run as frozen
from research.task007.design import ARM_LIMIT, TOTAL_LIMIT, ROOTS, HORIZONS, allocations

APPROVED_EXTRA = 4992
# At the first check after interruption, the source index was ~927 seconds old
# and no worker remained alive. Round that observation up conservatively.
ORIGINAL_WALL_UPPER_S = 960
CONTINUATION_WALL_S = 1800 - ORIGINAL_WALL_UPPER_S
FINAL = HORIZONS[-1]
RECOVER_LOCK = Lock()
sha = frozen.sha
save = frozen.save

def load(p): return json.loads(p.read_text())

def restore(rd, c, d, root):
    tr = historical.Trajectory(d, root, c)
    start = load(rd/'start.json')
    np.testing.assert_array_equal(tr.p[0], start['start']['mu'])
    np.testing.assert_array_equal(tr.p[1], start['start']['raw_lambda'])
    assert tr.rng.bit_generator.state == start['rng_state']
    previous = 0
    for p in sorted(rd.glob('updates-*.npz')):
        with np.load(p, allow_pickle=False) as a:
            lo, hi = int(a['prior_steps']), int(a['steps'])
            assert lo == previous and 0 < hi-lo <= frozen.CADENCE
            assert p.name == f'updates-{lo:05d}-{hi:05d}.npz'
            states, grads, objs = a['postupdate_state'], a['preupdate_gradient'], a['preupdate_objective']
            assert states.shape == grads.shape == (hi-lo, 2, d) and objs.shape == (hi-lo,)
            assert np.isfinite(states).all() and np.isfinite(grads).all() and np.isfinite(objs).all()
            assert str(a['status']) == 'ok' and str(a['reason']) == ''
            tr.states.extend(states); tr.gradients.extend(grads); tr.objectives.extend(objs)
            tr.p = states[-1].copy(); tr.first = a['first'].copy(); tr.second = a['second'].copy()
            tr.rng.bit_generator.state = json.loads(str(a['rng_state']))
            previous = hi
    prog = load(rd/'progress.json')
    assert previous == prog['steps'] and prog['status']=='ok' and 5000 <= previous <= FINAL
    return tr

def audit(original, freeze, full_restore=False):
    idx=load(original/'index.json'); assert idx['status']=='running' and idx['freeze']==freeze
    result=[]
    for r in idx['targets']:
        folder=original/r['id']/r['arm']; c=frozen.config(r['lr']); qs=allocations(c)
        assert not (folder/'terminal.json').exists() and not (folder/f'{FINAL}-profile.json').exists()
        for h in HORIZONS[:-1]:
            p=load(folder/f'{h}-profile.json'); assert all(x['steps']==h and x['status']=='ok' for x in p['runs'])
        old=frozen.recover(folder/'journal.jsonl',c)
        assert old['interrupted_reservation'] and old['interrupted_reservation']['key']==f'{FINAL}/1/train'
        progress={}; lost={}; need={k:0 for k in qs}
        for i in ROOTS:
            rd=folder/f'root{i}'; n=load(rd/'progress.json')['steps']
            if full_restore: assert len(restore(rd,c,r['d'],i).states)-1==n
            assert 5000<=n<=FINAL; progress[str(i)]=n
            k=f'{FINAL}/{i}/train'; charge=2*c.batch
            waste=old['ledger'][k]['used']-(n-5000)*charge
            assert 0<=waste<=frozen.CADENCE*charge and waste%charge==0
            assert old['ledger'][k]['denied']==0
            lost[k]=waste; need[k]=(FINAL-n)*charge
            for k in ('gradient','importance','curvature'):
                key=f'{FINAL}/{i}/{k}'; assert old['ledger'][key]['used']==0; need[key]=qs[key]
        for k in qs: assert old['ledger'][k]['used']+need[k] == qs[k]+lost.get(k,0), k
        result.append(dict(id=r['id'],arm=r['arm'],lr=r['lr'],d=r['d'],old=old,progress=progress,
                           lost=lost,extra=sum(lost.values()),remaining_quotas=need,
                           original_journal_sha256=sha(folder/'journal.jsonl')))
    assert sum(r['extra'] for r in result)==APPROVED_EXTRA
    return dict(status='approved_interruption_only',original_index_sha256=sha(original/'index.json'),
                original_limit=TOTAL_LIMIT,approved_extra=APPROVED_EXTRA,amended_limit=TOTAL_LIMIT+APPROVED_EXTRA,
                original_wall_upper_seconds=ORIGINAL_WALL_UPPER_S,continuation_wall_seconds=CONTINUATION_WALL_S,
                continuation_code_sha256=sha(Path(__file__)),arms=result)

def combined(old,new):
    keys=old['allocations']; caps={k:new['allocations'][k]+old['ledger'][k]['used'] for k in keys}
    ledger={k:dict(Counter(old['ledger'][k])+Counter(new['ledger'][k])) for k in keys}
    # Counter addition drops zero fields; restore all ledger keys.
    fields=list(old['ledger'][next(iter(keys))]); ledger={k:{f:v.get(f,0) for f in fields} for k,v in ledger.items()}
    total={f:sum(v[f] for v in ledger.values()) for f in fields}; cap=sum(caps.values())
    assert all(ledger[k]['used']<=caps[k] for k in keys) and total['used']==sum(total[k] for k in ['f','g','h'])<=cap
    return dict(B=cap,remaining=cap-total['used'],**total,ledger=ledger,allocations=caps,
                charge_schedule=[1,2,4],accounting='conservative_original_interruption_plus_continuation',
                interrupted_reservation=old['interrupted_reservation'])

class CombinedMeter:
    def __init__(self, old, continuation): self.old=old; self.continuation=continuation
    def scope(self,k): return self.continuation.scope(k)
    def report(self): return combined(self.old,self.continuation.report())

def recover_continuation(journal,c,quotas):
    with RECOVER_LOCK, patch.object(paired,'allocations',lambda _:quotas),patch.object(paired,'LIMIT',sum(quotas.values())):
        return paired.recover_journal(journal,c)

def worker(a, plan, index, preflight, freeze):
    r=plan['arms'][a.worker]; c=frozen.config(r['lr']); folder=a.out/r['id']/r['arm']
    assert sha(folder/'journal.jsonl')==r['original_journal_sha256']
    row=next(x for x in preflight['results'] if x['id']==r['id'])
    p=a.build/r['id']; model=p/(Path(row['manifest']['paths']['model']).stem+'_model.so')
    assert sha(model)==row['sha256_model_library'] and sha(p/'data.json')==row['manifest']['sha256']['data_json']
    bs.set_bridgestan_path(a.bridge); native=NativeStan(bs.StanModel(model,p/'data.json',seed=1234))
    trajs=[restore(folder/f'root{i}',c,r['d'],i) for i in ROOTS]
    assert [len(t.states)-1 for t in trajs]==[r['progress'][str(i)] for i in ROOTS]
    initial=load(folder/'initial.json'); quotas=r['remaining_quotas']; start=time.monotonic()
    with (folder/'continuation-journal.jsonl').open('x',buffering=1) as journal:
        meter=CombinedMeter(r['old'],paired.JournalBudget(sum(quotas.values()),r['d'],native,quotas,journal))
        for i,tr in enumerate(trajs):
            while len(tr.states)-1<FINAL and tr.status=='ok':
                before=len(tr.states)-1
                tr.advance(meter.scope(f'{FINAL}/{i}/train'),min(FINAL,before+frozen.CADENCE),a.deadline)
                if len(tr.states)-1>before: frozen.persist_chunk(folder/f'root{i}',tr,before)
                if time.monotonic()>=a.deadline: break
            print(r['id'],r['arm'],'root',i,'steps',len(tr.states)-1,flush=True)
        p=frozen.profile_at(trajs,FINAL,c,meter,r['id'],freeze['source_commit'],a.deadline)
        p.update(protocol_revision='task007/1+approved-interruption-continuation',profile_name='PDP',optimizer_arm=r['arm'])
        p['budget'].update(seconds=time.monotonic()-start,elapsed_seconds_scope='continuation worker, original wall duration unknown',
                           native_calls_original_completed_batches=r['old']['native_calls'],native_calls_continuation=dict(native.native),
                           peak_process_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        for i,rec in enumerate(p['runs']):
            rec['costs']['initial']=p['budget']['ledger'][f'initial/{i}']['used']
            e=paired.checkpoint_elbo(rec,p['budget']['ledger'][f'{FINAL}/{i}/importance']['failed']>0)
            outcome,reason=paired.classify(initial[i],e,rec['status'],rec['steps'],FINAL)
            rec.update(initial_elbo=initial[i],checkpoint_elbo=e,objective_outcome=outcome,objective_reason=reason,
                       scientific_mean=frozen.scientific_mean(trajs[i].p,'noncentered' in r['id']))
        assert p['budget']['used']<=ARM_LIMIT+r['extra']
        save(folder/f'{FINAL}-profile.json',p)
        print(r['id'],r['arm'],'profile persisted','TEU',p['budget']['used'],flush=True)

def supervise(a,i,r):
    folder=a.out/r['id']/r['arm']; start=time.monotonic(); deadline=start+CONTINUATION_WALL_S
    cmd=[sys.executable,str(Path(__file__).resolve()),'--original',str(a.original),'--out',str(a.out),'--build',str(a.build),
         '--bridge',str(a.bridge),'--freeze',str(a.freeze),'--authorize-extra',str(APPROVED_EXTRA),'--worker',str(i),'--deadline',str(deadline)]
    status='finished'; reason=None
    try:
        with (folder/'continuation-worker.log').open('x') as log:
            p=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=max(.001,deadline-time.monotonic()))
        if p.returncode: status='worker_failed'; reason=f'continuation worker exit {p.returncode}'
    except subprocess.TimeoutExpired: status='wall_limit'; reason='continuation wall allowance exhausted'
    new=recover_continuation(folder/'continuation-journal.jsonl',frozen.config(r['lr']),r['remaining_quotas'])
    budget=combined(r['old'],new)
    checkpoints=[h for h in HORIZONS if (folder/f'{h}-profile.json').exists()]
    if FINAL not in checkpoints and status=='finished': status='worker_failed'; reason='terminal profile missing'
    if FINAL in checkpoints:
        p=load(folder/f'{FINAL}-profile.json')
        assert p['budget']['used']==budget['used']
        if not all(x['steps']==FINAL and x['status']=='ok' for x in p['runs']): status='worker_failed'; reason='incomplete final fits'
    rec=dict(id=r['id'],arm=r['arm'],d=r['d'],lr=r['lr'],status=status,reason=reason,checkpoints=checkpoints,
             reference_status='reference_unavailable',budget=budget,original_interruption=r['old']['interrupted_reservation'],
             accounting_original=r['old'],accounting_continuation=new,approved_extra=r['extra'],elapsed_seconds_continuation=time.monotonic()-start)
    save(folder/'terminal.json',rec); print(r['id'],r['arm'],status,budget['used'],flush=True); return rec

def main():
    ap=argparse.ArgumentParser()
    for k in ('original','out','build','bridge','freeze'): ap.add_argument('--'+k,type=Path,required=True)
    ap.add_argument('--authorize-extra',type=int); ap.add_argument('--audit-only',action='store_true')
    ap.add_argument('--worker',type=int); ap.add_argument('--deadline',type=float)
    a=ap.parse_args()
    for k in ('original','out','build','bridge','freeze'): setattr(a,k,getattr(a,k).resolve())
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): assert os.environ.get(k)=='1'
    freeze=load(a.freeze); preflight=frozen.check_freeze(freeze,a.build)
    if a.audit_only:
        p=audit(a.original,freeze,full_restore=True); print({k:v for k,v in p.items() if k!='arms'}); print([(r['id'],r['arm'],r['progress'],r['extra']) for r in p['arms']]); return
    assert a.authorize_extra==APPROVED_EXTRA
    if a.worker is not None:
        plan=load(a.out/'continuation-plan.json'); assert sha(Path(__file__))==plan['continuation_code_sha256']
        worker(a,plan,load(a.out/'index.json'),preflight,freeze); return
    assert not a.out.exists()
    plan=audit(a.original,freeze,full_restore=True)
    shutil.copytree(a.original,a.out,ignore=shutil.ignore_patterns('*.tmp'))
    save(a.out/'continuation-plan.json',plan); shutil.copy2(a.original/'index.json',a.out/'original-index.json')
    index=load(a.out/'index.json'); index.update(status='running',continuation= {k:v for k,v in plan.items() if k!='arms'},total_used=None)
    save(a.out/'index.json',index)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures={pool.submit(supervise,a,i,r):i for i,r in enumerate(plan['arms'])}
        for f in as_completed(futures): index['targets'][futures[f]]=f.result(); save(a.out/'index.json',index)
    index['status']='finished'; index['total_used']=sum(r['budget']['used'] for r in index['targets']); assert index['total_used']<=plan['amended_limit']; save(a.out/'index.json',index)
if __name__=='__main__': main()
