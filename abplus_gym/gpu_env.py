"""Frame-record sources for GpuMaskablePPO: the base class, start randomisation and pinned transfer slots.

Environments deliver fixed-layout frame records (frames.FRAME_DTYPE) in chunks; CUDA transfers use owned
pinned slots, and the learner decodes the records on the GPU (decode_frame).
"""
import numpy as np
import torch
from stable_baselines3.common.vec_env import VecEnv
from .frames import FRAME_DTYPE

FULL_START=(6.0,1.0)  # player half-hearts, Boss HP fraction


def sample_start(seed,config):
    """Seed-deterministic training start, independent of the combat RNG.

    OpenAI Five randomised Roshan's HP so agents that had learned "never approach" still met
    kills; here some Boss starts are weakened and some player starts reduced. None -> full HP.
    Resume restores the starts actually applied, so a later config change never rewrites them.
    """
    if not config:return FULL_START
    rng=np.random.default_rng([int(seed),0x5EED])
    player=float(rng.integers(config['player_hp_min'],6)) if rng.random()<config['player_hp_prob'] else 6.0
    boss=float(rng.uniform(config['boss_hp_min'],1.0)) if rng.random()<config['boss_hp_prob'] else 1.0
    return player,boss


def validate_start_randomization(config):
    if not config:return None
    config={k:config[k] for k in ('boss_hp_prob','boss_hp_min','player_hp_prob','player_hp_min')}
    if not (0<=config['boss_hp_prob']<=1 and 0<config['boss_hp_min']<=1 and 0<=config['player_hp_prob']<=1
            and config['player_hp_min']==int(config['player_hp_min']) and 1<=config['player_hp_min']<=5):
        raise ValueError(f'Invalid start randomisation {config}')
    return config if config['boss_hp_prob'] or config['player_hp_prob'] else None


class TransferSlot:
    def __init__(self,n,device,dtype=FRAME_DTYPE):
        words=dtype.itemsize//4
        self.host=torch.empty((n,words),dtype=torch.int32,pin_memory=True)
        self.frames=self.host.numpy().view(dtype).reshape(n)
        self.reset_host=torch.empty_like(self.host,pin_memory=True)
        self.reset_frames=self.reset_host.numpy().view(dtype).reshape(n)
        self.device=torch.empty((n,words),dtype=torch.int32,device=device)
        self.reset_device=torch.empty_like(self.device)
        self.actions=torch.empty((n,3),dtype=torch.int32,pin_memory=True)
        self.action_ready=torch.cuda.Event()
        self.upload_done=torch.cuda.Event()
        self.consumed=torch.cuda.Event()
        self.used=False


class GpuFrameVecEnv(VecEnv):
    """Base of the frame-record vector environments GpuMaskablePPO collects from (AbplusFrameVecEnv).

    Its ordinary step interface is deliberately unavailable: the GPU collector drives independent chunks
    instead. A subclass provides, besides the VecEnv spaces and reset():
      chunks        objects with n, start, stop, slots (two TransferSlot), copy_stream, compute_stream,
                    ready, reset(seeds, starts) and advance_and_upload(slot) -> (rewards, dones, infos)
      executor      a ThreadPoolExecutor running advance_and_upload, one worker per chunk
      frame_dtype   the record layout of the slots (frames.FRAME_DTYPE, possibly extended)
      generation    incremented by every reset(); base_seed, reward_profile, record_states, training_seeds
    """
    frame_dtype=FRAME_DTYPE

    def transfer_actions(self,actions):
        """Policy actions -> the (n, 3) rows the transfer slots send (identity: the joint layout)."""
        return actions
    def step_async(self,actions):raise NotImplementedError('Use the GpuMaskablePPO chunk collector')
    def step_wait(self):raise NotImplementedError('Use the GpuMaskablePPO chunk collector')
    def get_attr(self,name,indices=None):
        return [None if name=='render_mode' else getattr(self,name) for _ in self._get_indices(indices)]
    def set_attr(self,name,value,indices=None):raise NotImplementedError('Configure the source through its constructor')
    def env_method(self,method_name,*args,indices=None,**kwargs):raise NotImplementedError(method_name)
    def env_is_wrapped(self,wrapper_class,indices=None):return [False for _ in self._get_indices(indices)]


def decode_frame(words,space,frame_dtype=FRAME_DTYPE):
    """Observation tensors of packed frame records (frame_dtype: the env's frame_dtype)."""
    result={}
    for k,s in space.spaces.items():
        if k=='remaining_time':continue
        dtype,offset=frame_dtype.fields[k]
        v=words[:,offset//4:(offset+dtype.itemsize)//4]
        if dtype.base==np.dtype('float32'):v=v.view(torch.float32)
        v=v.reshape(len(words),*dtype.shape)
        if k.startswith('entity') or k=='entities':v=v[:,:s.shape[1]]
        result[k]=v
    if 'remaining_time' in space.spaces:result['remaining_time']=(1-result['time']/120).clamp(0,1)
    return result


def metadata(words,name,frame_dtype=FRAME_DTYPE):
    dtype,offset=frame_dtype.fields[name]
    v=words[:,offset//4]
    return v.view(torch.float32) if dtype==np.dtype('float32') else v


def metadata_array(words,name,frame_dtype=FRAME_DTYPE):
    """A per-frame array field (e.g. combat-hitrate-fire's 'credit') as an (n, size) tensor."""
    dtype,offset=frame_dtype.fields[name]
    v=words[:,offset//4:(offset+dtype.itemsize)//4]
    return v.view(torch.float32) if dtype.base==np.dtype('float32') else v
