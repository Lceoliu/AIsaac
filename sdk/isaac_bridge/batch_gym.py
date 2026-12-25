"""Batched AB+ for Gymnasium 1.2.3. One root per process, one policy in the parent.

Normal AsyncVectorEnv methods are barriers. The optional submit/receive API uses
the same workers and shared buffers without putting resets on the critical path.
"""
from functools import partial
import os
import selectors
import sys
import tempfile
from time import monotonic
import gymnasium as gym
from gymnasium.vector import AsyncVectorEnv, AutoresetMode
from gymnasium.vector.async_vector_env import AsyncState
import numpy as np
from .isaac_gym import IsaacEnv, wire_space, full_space
from .schema_v3 import FRAME_BYTES
from .schema_full import MAX_BYTES
from gymnasium.vector.utils import batch_space
from .bench_profile import NO_408
from .entry_pool import build_id
from .env import BridgeError


class _Slot(gym.Wrapper):
    def __init__(self,index,port,task,horizon,profile,db,*,observation='benchmark',png_cache=None):
        # AsyncVectorEnv constructs a dummy env for the spaces. Start AB+ only
        # inside the worker on first reset, never in a process owning CUDA.
        super().__init__(IsaacEnv(None,task=task,horizon=horizon,observation=observation))
        if self.env.full:
            # Private IPC layout. The public full space is ragged. Most rows
            # fit entirely in shared memory. Only large tails use the pipe.
            self.observation_space = wire_space()
            self.observation_space.spaces['length'] = gym.spaces.Discrete(MAX_BYTES+1)
            self._inline = np.zeros(FRAME_BYTES,np.uint8)
        self.index,self.port,self.profile=index,port,profile
        self.db,self.pool=db,None
        self.anchor=None
        self.cache={}
        self.png_cache=png_cache

    def reset(self,*,seed=None,options=None):
        e=self.env
        if e.instance is None:
            from .runtime import launch
            if self.png_cache:
                os.environ['ABP_PNG_CACHE_FILE']=self.png_cache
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
        limit=request.pop('cache_starts',0)
        park=request.pop('park',False)
        if limit:
            if limit<1 or park or len(request)!=1 or not set(request)<= {'state','game_seed'}:
                raise ValueError("cache_starts requires exactly one explicit disk state or game seed")
            key=next(iter(request.items()))
            e.close()
            # DiskState root clones expire 900s after creation, even on a cache hit.
            # Stagger refresh across workers, retaining the existing watchdog.
            now=monotonic()
            for expired in [k for k,(_,born) in self.cache.items() if now-born>=850-self.index%64]:
                self.cache.pop(expired)[0].close()
            hit=key in self.cache
            recovered=False
            if hit:
                anchor,born=self.cache[key]
                try:
                    child=anchor.fork()
                except (BrokenPipeError,ConnectionResetError,BridgeError) as exc:
                    # Before step zero only: discard a dead cached clone and
                    # reconstruct the exact tape once. Never replay an action.
                    if not isinstance(request.get('state'),bytes) or (
                            isinstance(exc,BridgeError) and str(exc)!='connection closed by game'):
                        raise
                    print('reload disconnected anchor before step 0',self.index,repr(exc),flush=True)
                    anchor.close()
                    hit=False
                    recovered=True
                del self.cache[key]
            if not hit:
                born=now
                while len(self.cache)>=limit:
                    self.cache.pop(next(iter(self.cache)))[0].close()
                if self.profile==NO_408 and 'state' in request:
                    from .disk_state import Tape
                    from .late_suite import load_entrance
                    anchor=load_entrance(e.instance,Tape.decode(request['state']))
                else:
                    e.reset(seed=seed,options=request)
                    anchor=e.game
                anchor.set_full(e.full)
                child=anchor.fork()
            self.cache[key]=(anchor,born)
            obs,info=e._begin(child)
            info['start_hit']=hit
            if recovered:
                info['start_recovered']=True
        elif request.pop('reuse',False):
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
        return self._send_frame(obs,info),info

    def _send_frame(self,obs,info):
        if not self.env.full:
            return obs
        size = obs['length']
        if size > FRAME_BYTES:
            info['_frame_tail'] = obs['frame'][FRAME_BYTES:].tobytes()
        self._inline[:size] = obs['frame'][:FRAME_BYTES]
        return dict(frame=self._inline,length=size)

    def step(self,action):
        obs,reward,terminated,truncated,info=self.env.step(action)
        if terminated or truncated:
            info['hurt']=float(self.env.game.obs.damage_taken)-self.start_hurt
        return self._send_frame(obs,info),reward,terminated,truncated,info

    def close(self):
        self.env.close()
        for parked,_ in self.cache.values():
            parked.close()
        self.cache.clear()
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
                 db=None,copy=True,record_slots=(),slot_cls=_Slot,observation='benchmark'):
        self._record = None
        if len(record_slots):
            from .replay import SlotRecorder
            self._record = SlotRecorder(record_slots, n)
        self._pending={}
        self.full = observation == 'full'
        kw = {} if observation == 'benchmark' else {'observation': observation}
        # The native AB+ decoder otherwise fills a separate 512 MiB PNG
        # cache per root. Share immutable texels, never game state or RNG.
        self._png_dir=None
        if n>1 and sys.platform=='linux' and slot_cls is _Slot and 'ABP_PNG_CACHE_FILE' not in os.environ:
            shm=os.statvfs('/dev/shm')
            size=int(os.environ.get('ABP_PNG_CACHE_MB','512'))
            directory='/dev/shm' if shm.f_bavail*shm.f_frsize>(size+32)*1048576 else None
            self._png_dir=tempfile.TemporaryDirectory(prefix='isaac-png-',dir=directory)
            kw['png_cache']=os.path.join(self._png_dir.name,'texels')
        super().__init__([partial(slot_cls,j,port,task,horizon,profile,db,**kw) for j in range(n)],
                        context='spawn',shared_memory=True,copy=copy and not self.full,
                        autoreset_mode=AutoresetMode.DISABLED)
        # One fixed pipe per worker. Only pending RPCs produce replies.
        self._poll=selectors.DefaultSelector()
        for pipe in self.parent_pipes:
            self._poll.register(pipe,selectors.EVENT_READ)
        if self.full:
            self._shared = self.observations
            self._copy_frames = copy
            self.single_observation_space = full_space()
            self.observation_space = batch_space(self.single_observation_space,n)
            self._rows = [np.empty(0,np.uint8) for _ in range(n)]
            self._publish()

    def _collect(self, i, info):
        size = int(self._shared['length'][i])
        frame = self._shared['frame'][i,:size]
        if size > FRAME_BYTES:
            tail = np.frombuffer(info.pop('_frame_tail'),np.uint8)
            if len(tail) != size-FRAME_BYTES:
                raise ValueError('short full observation tail')
            frame = np.concatenate((frame,tail))
        elif self._copy_frames:
            frame = frame.copy()
        self._rows[i] = frame

    def _publish(self):
        lengths = self._shared['length']
        self.observations = dict(frame=tuple(self._rows),
                                 length=lengths.copy() if self._copy_frames else lengths)
        return self.observations

    def _add_info(self, vector_infos, env_info, env_num):
        # A reset_mask no-op has empty info. Retain its already assembled row.
        if self.full and env_info:
            self._collect(env_num,env_info)
        return super()._add_info(vector_infos, env_info, env_num)

    def reset_wait(self,timeout=None):
        obs,info = super().reset_wait(timeout)
        if self.full:
            obs = self._publish()
        if self._record:
            self._record.sync(obs, info)
        return obs,info

    def step_wait(self,timeout=None):
        obs,rewards,terms,truncs,info = super().step_wait(timeout)
        if self.full:
            obs = self._publish()
        if self._record:
            self._record.sync(obs, info, rewards, terms, truncs)
        return obs,rewards,terms,truncs,info

    def get_replay(self, slot):
        """Selected slot's current trace; the next reset creates a new one."""
        if self._record is None or slot not in self._record.traces:
            raise gym.error.ResetNeeded("include this slot in record_slots and reset first")
        return self._record.traces[slot]

    def save_replay(self, slot, path, **options):
        return self.get_replay(slot).export(path, **options)

    def render(self, slot=None, **options):
        if slot is not None:
            return self.get_replay(slot).rgb_array(**options)
        if self._record is None:
            return super().render()
        return tuple(self._record.traces[i].rgb_array(**options) if i in self._record.traces else None
                     for i in range(self.num_envs))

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
        if self._record:
            self._record.commands.update((i, int(actions[i])) for i in self._record.slots)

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
            if self._record and op == 'step' and i in self._record.slots:
                self._record.commands[i] = int(data)

    def submit_reset(self,starts):
        self._submit(starts,'reset',({'options':opt} for opt in starts.values()))

    def submit_step(self,ids,actions):
        if len(ids)!=len(actions) or not all(self.single_action_space.contains(a) for a in actions):
            raise ValueError('expected one integer in [0,720) per selected slot')
        self._submit(ids,'step',map(int,actions))

    def receive(self,minimum=1,*,maximum=None):
        """Return ready (slot, reward, terminated, truncated, info); resets have reward=None.

        This adapter is the only place coupled to the Gymnasium 1.2.3 pipe
        protocol. A worker error invalidates the batch: no implicit retry.
        """
        if not 1<=minimum<=self.inflight:
            raise ValueError('minimum must be in [1, inflight]')
        if maximum is not None and maximum<minimum:
            raise ValueError("maximum below minimum")
        ready=[]
        while len(ready)<minimum:
            for key,_ in self._poll.select():
                if len(ready)==maximum: break
                pipe=key.fileobj
                idx,op=self._pending.pop(pipe)
                result,ok=pipe.recv()
                if not ok:
                    self._raise_if_errors([False]+[True]*(self.num_envs-1))
                if self.full:
                    self._collect(idx,result[-1])
                if op=='reset':
                    ready.append((idx,None,False,False,result[1]))
                else:
                    ready.append((idx,*result[1:]))
        if self.full:
            self._publish()
        if self._record:
            for i, reward, term, trunc, info in ready:
                if i in self._record.slots:
                    self._record.capture(self.observations, i, reward, term, trunc, info)
        return ready

    def close_extras(self,**kwargs):
        self._poll.close()
        if self._pending:
            # Let launched engines close via the normal worker protocol.
            for pipe in self._pending:
                if pipe.poll(30):
                    pipe.recv()
                else:
                    kwargs['terminate']=True
                    break
            self._pending.clear()
        try:
            super().close_extras(**kwargs)
        finally:
            if self._png_dir is not None:
                self._png_dir.cleanup()
