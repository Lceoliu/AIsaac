"""IsaacRL/ABP-v0. One Gymnasium environment owns a branch, not the engine.

Import this module to register the environment. The engine and optional
Scheduler belong to the caller. Select the frozen benchmark or full visible wire.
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
from . import schema_full as full

ENV_ID = 'IsaacRL/ABP-v0'
WEIGHTS = dict(parse_reward(''), item=0.5)


def decode(obs):
    """Decode one live observation. No engine access or privileged ROW fields."""
    payload = memoryview(obs['frame'])[:int(obs['length'])]
    if full.is_full(payload):
        return full.unpack(payload)
    return unpack_frame_v3(payload)


def wire_space():
    return spaces.Dict(frame=spaces.Box(0,255,(FRAME_BYTES,),dtype=np.uint8),
                       length=spaces.Discrete(FRAME_BYTES+1))


def full_space():
    return spaces.Dict(frame=spaces.Sequence(spaces.Discrete(256), stack=True),
                       length=spaces.Discrete(full.MAX_BYTES+1))


class IsaacEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array', 'human', 'native', 'web'], 'render_fps': 7.5}
    action_space = spaces.Discrete(720)

    def __init__(self, instance, *, task='floor', horizon=512, scheduler=None, render_mode=None, observation='benchmark'):
        if task not in ('floor','room') or horizon<1:
            raise ValueError('task: room or floor; positive horizon required')
        if render_mode is not None and render_mode not in self.metadata['render_modes']:
            raise ValueError(f"unsupported render_mode={render_mode!r}")
        self._recorder = None
        self._state = DiskState
        if render_mode == 'native':
            from .native import NativeState
            self._state = NativeState
        if (getattr(getattr(instance, 'cfg', None), 'mode', None) == 'render') != (render_mode == 'native'):
            raise ValueError("launch(native=True) and render_mode='native' must be used together")
        self.render_mode = render_mode
        self.replay = self._window = None
        self.instance, self.scheduler = instance, scheduler
        self.horizon, self.task = horizon, task
        self.action_space = spaces.Discrete(720)
        if observation not in ('benchmark','full'):
            raise ValueError("observation must be 'benchmark' or 'full'")
        self.observation = observation
        self.full = observation == 'full'
        self.observation_space = full_space() if self.full else wire_space()
        self.row = np.zeros(1,dtype=ROW)
        self.game = None
        self.done = True

    def _observation(self):
        if self.full:
            payload = self.game.obs.visible_v3_frame
            if payload is None:
                raise RuntimeError('full observation requires the native producer; refusing a capped fallback')
            full.shape(payload)
            return dict(frame=np.frombuffer(payload, np.uint8), length=len(payload))
        if int(self.row['visible_schema'][0])!=VERSION:
            raise RuntimeError('requires ISAAC_RL_VISIBLE_V3=2')
        size = int(self.row['visible_bytes'][0])
        frame = np.zeros(FRAME_BYTES,np.uint8)
        frame[:size] = self.row['visible_frame'][0,:size]
        return dict(frame=frame,length=size)

    def _begin(self, game):
        self.game = game
        game.set_full(self.full)
        self.origin = game.tape.frames
        self.initial = game.obs.room[4:6]
        self.t = 0
        self.state = EpisodeState(self.horizon,run=True,items=True,rewind=True)
        # Undiscounted task reward: a rewind cancels gains/losses, never time.
        self.ledger = RewindLedger((1,0,0,1),1.0,WEIGHTS)
        if game.obs.dead or (self.task=='room' and game.obs.clear):
            self.close()
            raise ValueError('need a live start, and an uncleared room for room tasks')
        encode_row(game.obs,self.state,self.row,0,visible=not self.full,events_only=self.full)
        self.done = False
        obs, info = self._observation(),dict(schema=full.VERSION if self.full else VERSION,steps=0,frames=0)
        if self.render_mode:
            from .replay import Trace
            self.replay = Trace().start(obs, info)
            if self.render_mode == 'native':
                from .native import Recorder
                self._recorder = Recorder(game)
            if self.render_mode == 'human':
                self.render()
        return obs, info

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
            game = self._state.start(self.instance,int(value))
        elif key=='address':
            if self.scheduler is None:
                raise ValueError('address needs a scheduler')
            if self.render_mode == 'native':
                game = self._state.load_state(self.instance, self.scheduler.pool.read(tuple(value)))
            else:
                game = self.scheduler.load(tuple(value))
        elif key=='state':
            game = self._state.load_state(self.instance,Tape.decode(value) if isinstance(value,bytes) else value)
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
        child = type(self)(self.instance,render_mode=self.render_mode,task=self.task,horizon=self.horizon,observation=self.observation)
        obs,info = child._begin(self.game.fork())
        return child,obs,info

    def step(self, action):
        if self.done:
            raise gym.error.ResetNeeded()
        if not self.action_space.contains(action):
            raise ValueError(action)
        engine = self._recorder or self.game
        return self.post_step(engine.step(action_of_code(int(action)),4))

    def post_step(self,o):
        """Account for one completed action, including a batched send/receive."""
        self.t += 1
        if self.game.map_at==o.logic_frames:
            self.game.tape.words[-1] |= MAP_SYNC
        # An AB+ death may have no visible block. This is the sole absorbing
        # observation, never substitute a stale frame for a new decision.
        if o.dead:
            obs = dict(frame=np.zeros(0 if self.full else FRAME_BYTES,np.uint8),length=0)
            damage, hurt = 0., float(o.damage_taken-self.state.previous[0])
            events = rewind = 0
        else:
            encode_row(o,self.state,self.row,self.t,visible=not self.full,events_only=self.full)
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
        if self.full:
            info.update(step_hurt=hurt, step_damage=damage)
        if self.render_mode:
            # Read back the applied six-head command, not a proposed next action.
            self.replay.step(self.game.tape.words[-1] & 1023, obs, reward, terminated, truncated, info)
            if self.render_mode == 'human':
                self.render()
        return obs,float(reward),terminated,truncated,info

    def save_replay(self, path, *, label=None, case=None, **options):
        """Export this episode before reset. Unlike save_state, works after termination."""
        if self.replay is None:
            raise gym.error.ResetNeeded("select a render_mode and reset first")
        if self.render_mode == "native" and Path(path).suffix in (".mp4", ".png"):
            if options:
                raise ValueError("native footage has no overlays or playback options")
            return self._recorder.export(path)
        return self.replay.export(path, label=label, case=case, **options)

    def render(self):
        if self.render_mode is None:
            return None
        if self.replay is None:
            raise gym.error.ResetNeeded()
        if self.render_mode == "native":
            return self._recorder.rgb
        if self.render_mode == "web":
            return self.replay
        if self.render_mode == "rgb_array":
            return self.replay.rgb_array()
        if self._window is None:
            from .replay_player import Live
            self._window = Live()
        self._window.show(self.replay)

    def close(self):
        if self._recorder is not None:
            try:
                self._recorder.close()
            finally:
                self._recorder = None
                self.game.close()
                self.game = None
        if self._window is not None:
            self._window.close()
            self._window = None
        if self.game is not None:
            self.game.close()
            self.game = None
        self.done = True
        self.replay = None


gym.register(id=ENV_ID,entry_point=IsaacEnv)
