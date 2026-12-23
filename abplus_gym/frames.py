"""The frame record: one encoded observation step (transformer_obs.VisibleHistory.encode) plus the step's
reward and episode bookkeeping, as workers write it into shared memory and the GPU learner reads it.

Reward profiles with room-state or geometry inputs append fields (abplus_worker.frame_layout).
"""
import numpy as np

FRAME_DTYPE = np.dtype([
    ('player', 'f4', (23,)), ('player_anim', 'i4', (32,)), ('active_kind', 'i4', (1,)),
    ('entities', 'f4', (256, 31)), ('entity_kind', 'i4', (256, 3)), ('entity_anim', 'i4', (256, 32)),
    ('entity_mask', 'f4', (256,)), ('terrain', 'f4', (7, 9, 15)), ('previous_action', 'f4', (4,)),
    ('time', 'f4'), ('history_mask', 'f4'), ('reward', 'f4'), ('done', 'i4'), ('truncated', 'i4'),
    ('outcome', 'i4'), ('elapsed', 'u4'), ('layout', 'u4'), ('count', 'u4')])
# The observation part of a record (the rest is reward and bookkeeping).
FRAME_KEYS = ('player', 'player_anim', 'active_kind', 'entities', 'entity_kind', 'entity_anim',
              'entity_mask', 'terrain', 'previous_action', 'time', 'history_mask')
