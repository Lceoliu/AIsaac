"""Batched AB+ for Gymnasium 1.2.3. One root per process, one policy in the parent.

Normal AsyncVectorEnv methods are barriers. The optional submit/receive API uses
the same workers and shared buffers without putting resets on the critical path.
"""
from functools import partial
from multiprocessing.connection import wait
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, AutoresetMode
from gymnasium.vector.async_vector_env import AsyncState
import numpy as np
from .isaac_gym import IsaacEnv
from .bench_profile import NO_408
from .entry_pool import build_id


class _Slot(gym.Wrapper):
    def __init__(self,index,port,task,horizon,profile,db):
        # AsyncVectorEnv constructs a dummy env for the spaces. Start AB+ only
        # inside the worker on first reset, never in a process owning CUDA.
        super().__init__(IsaacEnv(None,task=task,horizon=horizon))
        self.index,self.port,self.profile=index,port,profile
        self.db,self.pool=db,None
        self.anchor=None

    def reset(self,*,seed=None,options=None):
        e=self.env
        if e.instance is None:
            from .runtime import launch
            e.instance=launch(f'vec{self.port}_{self.index}',self.port+self.index)
            if self.profile and getattr(e.instance,'profile',None)!=self.profile:
                raise ValueError(f'expected {self.profile}')
            if self.db:
                from .disk_pool import Scheduler, StatePool
                self.pool=StatePool(self.db,readonly=True)
                e.scheduler=Scheduler(self.pool,e.instance)
        request=options or {}
        if 'starts' in request:
            request=request['starts'][self.index]
        request=dict(request)
        park=request.pop('park',False)
        if request.pop('reuse',False):
            if request or park or self.anchor is None:
                raise ValueError('reuse requires a previously parked start only')
            e.close()
            obs,info=e._begin(self.anchor.fork())
        else:
            if self.anchor is not None:
                self.anchor.close()
                self.anchor=None
            if self.profile==NO_408 and set(request)=={'state'} and isinstance(request['state'],bytes):
                from .disk_state import Tape
                from .late_suite import load_entrance
                e.close()
                obs,info=e._begin(load_entrance(e.instance,Tape.decode(request['state'])))
            else:
                obs,info=e.reset(seed=seed,options=request)
            if park:
                self.anchor=e.game
                obs,info=e._begin(self.anchor.fork())
        o=e.game.obs
        self.start_hurt=float(o.damage_taken)
        if self.profile==NO_408 and 408 in dict(build_id(o)):
            raise ValueError('excluded item 408')
        return obs,info

    def step(self,action):
        obs,reward,terminated,truncated,info=self.env.step(action)
        if terminated or truncated:
            info['hurt']=float(self.env.game.obs.damage_taken)-self.start_hurt
        return obs,reward,terminated,truncated,info

    def close(self):
        self.env.close()
        if self.anchor is not None:
            self.anchor.close()
            self.anchor=None
        if self.pool is not None:
            self.env.scheduler.close()
            self.pool.db.close()
            self.pool=None
        if self.env.instance is not None:
            self.env.instance.close()
            self.env.instance=None


class IsaacBatch(AsyncVectorEnv):
    """Shared-memory vector Gym. No implicit resets or hidden step after a terminal.

    For lockstep use reset(options={'starts': [one_reset_options, ...]}),
    step(actions), step_async/step_wait, and reset_mask. For streaming use
    submit_reset({slot: options}), submit_step(ids, actions), receive(minimum).
    Read observations only for returned slots, before resubmitting those slots.
    """
    def __init__(self,n,*,port=28100,task='room',horizon=256,profile=NO_408,
                 db=None,copy=True,slot_cls=_Slot):
        self._pending={}
        super().__init__([partial(slot_cls,j,port,task,horizon,profile,db) for j in range(n)],
                        context='spawn',shared_memory=True,copy=copy,
                        autoreset_mode=AutoresetMode.DISABLED)

    def __enter__(self):
        return self

    def __exit__(self,*exc):
        self.close()

    def reset_async(self,seed=None,options=None):
        if self._pending:
            raise RuntimeError('drain streaming slots first')
        options=dict(options or {})
        if 'starts' in options and len(options['starts'])!=self.num_envs:
            raise ValueError('one start per vector slot')
        super().reset_async(seed=seed,options=options)

    def step_async(self,actions):
        if self._pending:
            raise RuntimeError('drain streaming slots first')
        if not self.action_space.contains(np.asarray(actions)):
            raise ValueError('expected one integer in [0,720) per slot')
        super().step_async(actions)

    def call_async(self,name,*args,**kwargs):
        if self._pending:
            raise RuntimeError('drain streaming slots first')
        super().call_async(name,*args,**kwargs)

    def save_states(self):
        return self.call('save_state')

    @property
    def inflight(self):
        return len(self._pending)

    def _submit(self,ids,op,values):
        if self._state!=AsyncState.DEFAULT:
            raise RuntimeError('wait for the vector operation first')
        slots=list(ids)
        if len(set(slots))!=len(slots) or any(not 0<=i<self.num_envs or
                self.parent_pipes[i] in self._pending for i in slots):
            raise ValueError('duplicate, busy or invalid slot')
        for i,data in zip(slots,values,strict=True):
            pipe=self.parent_pipes[i]
            pipe.send((op,data))
            self._pending[pipe]=(i,op)

    def submit_reset(self,starts):
        self._submit(starts,'reset',({'options':opt} for opt in starts.values()))

    def submit_step(self,ids,actions):
        if len(ids)!=len(actions) or not all(self.single_action_space.contains(a) for a in actions):
            raise ValueError('expected one integer in [0,720) per selected slot')
        self._submit(ids,'step',map(int,actions))

    def receive(self,minimum=1):
        """Return ready (slot, reward, terminated, truncated, info) records; reset rewards are None. A worker error invalidates the batch."""
        if not 1<=minimum<=self.inflight:
            raise ValueError('minimum must be in [1, inflight]')
        ready=[]
        while len(ready)<minimum:
            for pipe in wait(self._pending):
                idx,op=self._pending.pop(pipe)
                result,ok=pipe.recv()
                if not ok:
                    self._raise_if_errors([False]+[True]*(self.num_envs-1))
                if op=='reset':
                    ready.append((idx,None,False,False,result[1]))
                else:
                    ready.append((idx,*result[1:]))
        return ready

    def close_extras(self,**kwargs):
        if self._pending:
            # Let launched engines close via the normal worker protocol.
            for pipe in self._pending:
                if pipe.poll(30):
                    pipe.recv()
                else:
                    kwargs['terminate']=True
                    break
            self._pending.clear()
        super().close_extras(**kwargs)
