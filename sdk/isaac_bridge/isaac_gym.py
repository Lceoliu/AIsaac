"""IsaacRL/ABP-v0. One Gymnasium environment owns a branch, not the engine.

Import this module to register the environment. The engine and optional
Scheduler belong to the caller. The policy receives only the visible-v3 wire.
"""
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .disk_state import DiskState, Tape, MAP_SYNC
from .schema_v3 import action_of_code, FRAME_BYTES, VERSION
from .tok_obs import (ROW, EpisodeState, encode_row, EV_EXIT, EV_CLEARED, EV_ITEM)
from .tok_branch import parse_reward, step_reward, end_reward, RewindLedger
from .visible_producer import unpack_frame_v3

ENV_ID = 'IsaacRL/ABP-v0'
WEIGHTS = dict(parse_reward(''), item=0.5)


def decode(obs):
    """Decode one live observation. No engine access or privileged ROW fields."""
    return unpack_frame_v3(obs['frame'][:obs['length']])


class IsaacEnv(gym.Env):
    metadata = {'render_modes': []}
    action_space = spaces.Discrete(720)

    def __init__(self, instance, *, task='floor', horizon=512, scheduler=None):
        if task not in ('floor','room') or horizon<1:
            raise ValueError('task: room or floor; positive horizon required')
        self.instance, self.scheduler = instance, scheduler
        self.horizon, self.task = horizon, task
        self.action_space = spaces.Discrete(720)
        self.observation_space = spaces.Dict({
            'frame':spaces.Box(0,255,(FRAME_BYTES,),dtype=np.uint8),
            'length':spaces.Discrete(FRAME_BYTES+1)})
        self.row = np.zeros(1,dtype=ROW)
        self.game = None
        self.done = True

    def _observation(self):
        if int(self.row['visible_schema'][0])!=VERSION:
            raise RuntimeError('requires ISAAC_RL_VISIBLE_V3=2')
        size = int(self.row['visible_bytes'][0])
        frame = np.zeros(FRAME_BYTES,np.uint8)
        frame[:size] = self.row['visible_frame'][0,:size]
        return dict(frame=frame,length=size)

    def _begin(self, game):
        self.game = game
        self.origin = game.tape.frames
        self.initial = game.obs.room[4:6]
        self.t = 0
        self.state = EpisodeState(self.horizon,run=True,items=True,rewind=True)
        # Undiscounted task reward: a rewind cancels gains/losses, never time.
        self.ledger = RewindLedger((1,0,0,1),1.0,WEIGHTS)
        if game.obs.dead or (self.task=='room' and game.obs.clear):
            self.close()
            raise ValueError('need a live start, and an uncleared room for room tasks')
        encode_row(game.obs,self.state,self.row,0)
        self.done = False
        return self._observation(),dict(schema=VERSION,steps=0,frames=0)

    def reset(self, *, seed=None, options=None):
        """seed controls the sampler. Use exactly one explicit start to bypass it."""
        super().reset(seed=seed)
        self.close()
        if not options:
            options = {'game_seed':int(self.np_random.integers(1,2**31))}
        if len(options)!=1:
            raise ValueError('specify one of game_seed, address, state')
        key,value = next(iter(options.items()))
        if key=='game_seed':
            game = DiskState.start(self.instance,int(value))
        elif key=='address':
            if self.scheduler is None:
                raise ValueError('address needs a scheduler')
            game = self.scheduler.load(tuple(value))
        elif key=='state':
            game = DiskState.load_state(self.instance,Tape.decode(value) if isinstance(value,bytes) else value)
        else:
            raise ValueError(key)
        return self._begin(game)

    def save_state(self, path=None):
        """Export a checked game prefix. Timers, reward and policy state are not saved."""
        if self.done:
            raise gym.error.ResetNeeded()
        self.game.tape.check = self.game._key()
        data = self.game.tape.encode()
        if path is not None:
            Path(path).write_bytes(data)
        return data

    def fork(self):
        """Independent cold takeover. Close the returned child, not its root engine."""
        if self.done:
            raise gym.error.ResetNeeded()
        child = type(self)(self.instance,task=self.task,horizon=self.horizon)
        obs,info = child._begin(self.game.fork())
        return child,obs,info

    def step(self, action):
        if self.done:
            raise gym.error.ResetNeeded()
        if not self.action_space.contains(action):
            raise ValueError(action)
        return self.post_step(self.game.step(action_of_code(int(action)),4))

    def post_step(self,o):
        """Account for one completed action, including a batched send/receive."""
        self.t += 1
        if self.game.map_at==o.logic_frames:
            self.game.tape.words[-1] |= MAP_SYNC
        # An AB+ death may have no visible block. This is the sole absorbing
        # observation, never substitute a stale frame for a new decision.
        if o.dead:
            obs = dict(frame=np.zeros(FRAME_BYTES,np.uint8),length=0)
            damage, hurt = 0., float(o.damage_taken-self.state.previous[0])
            events = rewind = 0
        else:
            encode_row(o,self.state,self.row,self.t)
            obs = self._observation()
            row = self.row[0]
            damage,hurt = float(row['damage']),float(row['hurt'])
            events,rewind = int(row['events']),int(row['rewind'])
        escaped = self.task=='room' and o.room[4:6]!=self.initial
        goal = events & EV_CLEARED if self.task=='room' else (events & EV_EXIT and o.room[5]>self.initial[1])
        success = bool(not o.dead and not escaped and goal)
        terminated = bool(o.dead or escaped or success)
        truncated = not terminated and self.t>=self.horizon
        self.done = terminated or truncated
        code = 2 if o.dead else 3 if truncated else 0
        reward = step_reward(damage,hurt,code,events,WEIGHTS,True)
        reward += WEIGHTS['item']*bool(events & EV_ITEM)
        reward = self.ledger.step(reward,rewind,end_reward(code,WEIGHTS),events)
        info = dict(steps=self.t,frames=self.game.tape.frames-self.origin,
                    success=success,death=bool(o.dead),left_room=bool(escaped),
                    rewind=rewind & 127,rewind_cross=self.ledger.crossed,events=events)
        return obs,float(reward),terminated,truncated,info

    def close(self):
        if self.game is not None:
            self.game.close()
            self.game = None
        self.done = True


gym.register(id=ENV_ID,entry_point=IsaacEnv)
