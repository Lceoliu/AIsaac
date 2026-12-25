"""Lossless policy wire. No game imports. Raw identities are not embedding indices.

All body / entity / inventory / slot counts are per frame. Only the AB+ backend
depends on its own engine build. Rep+ can provide these same arrays via pack().
"""
import struct
import numpy as np
from . import schema_v3 as V

VERSION = 2026122401
WORD = V.version_word(VERSION)
MAX_BYTES = 4 * (1 << 24)  # exact float32 word-count header, NOT a per-slot allocation
GRID = (V.CANVAS_H, V.CANVAS_W)
MAP = (V.MAP_SIDE, V.MAP_SIDE)
TAIL = 2 * V.CANVAS_H * V.CANVAS_W + V.MAP_SIDE**2
ICONS = ('heart', 'coin', 'key', 'bomb', 'card', 'pedestal', 'pill', 'battery',
         'chest', 'trinket', 'machine')
ICON_BITS = {name: 1 << i for i, name in enumerate(ICONS)}
ICON_MASK = (1 << len(ICONS)) - 1
HEART_ICONS = (None, 'half_red', 'red', 'half_soul', 'blended', 'soul', 'black',
               'bone', 'golden', 'eternal')
CHEST_ICONS = (None, 'spiked', 'stone', 'sack', 'chest', 'red', 'eternal', 'golden')
ENTITY_KIND = dict(V.ENTITY_KIND, machine=11)
P_COLS, N_COLS, S_COLS, SLOT_FAMILY = V.P_COLS, V.N_COLS, V.S_COLS, V.SLOT_FAMILY
E_PLAYING = 51
E_COLS = (V.E_COLS[:15] + (('kind', 'cat:entity_kind', 'ENTITY_KIND incl. machine', 1.),)
          + V.E_COLS[16:50] + (('anim_id', 'anim', 'ANM2 animation category by name', 1.),
                              ('playing', 'bit', 'known if flags_known & 8', 1.))
          + V.E_COLS[52:])
# Explicit feature provenance. A future producer must specify both, not
# discover a version from the ID range or silently default to AB+.
BACKENDS = {'abplus': (V.PRODUCER['abplus'], V.GAME_VERSION['abplus']),
            'rep_j746': (V.PRODUCER['rep_j746'], V.GAME_VERSION['rep']),
            'rep_plus': (V.PRODUCER['rep_plus'], V.GAME_VERSION['rep_plus'])}


def resource_planes(resources):
    """Return (known[...,y,x], present[...,y,x,icon]); never decode -1 as all bits set."""
    mask = np.asarray(resources, dtype=np.int32)
    known = mask >= 0
    bits = 1 << np.arange(len(ICONS), dtype=np.int32)
    return known, known[..., None] & ((mask[..., None] & bits) != 0)


def resource_variants(resources):
    """Displayed (heart, chest) icon codes. Zero means no visible variant."""
    word = np.maximum(np.asarray(resources, dtype=np.int32), 0)
    return (word >> 11) & 15, (word >> 15) & 7


def animation_id(name):
    """ANM2 animation category, interpreted together with the object's identity."""
    if not name:
        return 0
    h = 2166136261
    for b in name.encode('utf-8'):
        h = ((h ^ b) * 16777619) & 0xffffffff
    return 1 + h % 4095


def is_full(payload):
    return (payload is not None and len(payload) >= 4*V.HEADER and
            struct.unpack_from('<f', payload, 4*V.H_VERSION)[0] == WORD)


def shape(payload):
    if len(payload) < 4*V.HEADER:
        raise ValueError('empty or short observation; no frame on death')
    magic, words, p, e, n, s, version, producer = struct.unpack_from('<8f', payload)
    if magic != V.MAGIC or version != WORD:
        raise ValueError('full observation unavailable: use the matching SDK engine and Lua bridge')
    counts = (p, e, n, s)
    if p < 1 or not all(x.is_integer() and x >= 0 for x in counts):
        raise ValueError('bad full observation counts')
    counts = tuple(map(int, counts))
    if words != V.frame_floats(*counts) + TAIL or len(payload) != words*4 or len(payload) > MAX_BYTES:
        raise ValueError('incomplete or inconsistent full observation')
    return counts


def _layout(p, e, n, s):
    return (('canvas', (*GRID, V.ROOM_WORDS)), ('minimap', (V.MAP_SIDE**2,)),
            ('P', (p, V.PF)), ('local', (p, V.LOCAL_SIDE, V.LOCAL_SIDE, V.ROOM_WORDS)),
            ('E', (e, V.EF)), ('N', (n, V.NF)), ('S', (s, V.SF)),
            ('grid_visual', (*GRID, 2)), ('resources', MAP))


def unpack(payload):
    """Views into exactly one frame. resources=-1 unknown, 0 known empty, >0 icon bits."""
    import math
    counts = shape(payload)
    f = np.frombuffer(payload, '<f4')
    out = dict(header=f[:V.HEADER])
    at = V.HEADER
    for key, dims in _layout(*counts):
        end = at + math.prod(dims)
        out[key] = f[at:end].reshape(dims)
        at = end
    return out


def pack(backend, *, canvas, minimap, P, local, E, N, S, grid_visual, resources):
    """Engine adapter entry point. Inputs are already visibility filtered.

    All IDs stay in their original family / owner / type context. No top-k,
    overflow bucket, modulo conversion or saturated inventory counts.
    """
    fields = locals()
    producer, game = BACKENDS[backend]
    counts = len(P), len(E), len(N), len(S)
    words = V.frame_floats(*counts) + TAIL
    if words*4 > MAX_BYTES or not counts[0]:
        raise ValueError('full frame not representable')
    a = np.empty(words, '<f4')
    a[:V.HEADER] = V.MAGIC, words, *counts, WORD, producer
    at = V.HEADER
    for key, dims in _layout(*counts):
        v = np.asarray(fields[key])
        if v.shape != dims:
            raise ValueError(f'{key}: expected {dims}, got {v.shape}')
        dst = a[at:at+v.size].reshape(dims)
        dst[:] = v
        # Do not round new IDs / stack counts into existing identities.
        width = {'E': 3, 'N': 3, 'S': 4}.get(key)
        if width and not np.array_equal(dst[:, :width], v[:, :width]):
            raise ValueError(f'{key}: identity or count not exactly representable')
        at += v.size
    frame = unpack(memoryview(a).cast('B'))
    if not np.all(frame['P'][:, V.col(V.P_COLS,'game_version')] == game):
        raise ValueError('body game version disagrees with backend')
    if np.any(frame['P'][:,176:181]):
        raise ValueError('full producer must supply all entity rows')
    masks = frame['resources'].ravel()
    if not np.all((masks == np.floor(masks)) & (masks >= -1) & (masks < 1 << 18)):
        raise ValueError('invalid resource icon mask')
    heart, chest = resource_variants(masks)
    bits = masks.astype(np.int32)
    if np.any((heart >= len(HEART_ICONS)) |
              ((heart > 0) & ((bits & ICON_BITS['heart']) == 0)) |
              ((chest > 0) & ((bits & ICON_BITS['chest']) == 0))):
        raise ValueError('resource variant without matching visible icon')
    known = masks >= 0
    rooms = frame['minimap'].astype(np.int32)
    if np.any(known & ((rooms & 11) != 3)):
        raise ValueError('resource icons require a shown, visited, non-current room')
    return a.view(np.uint8)
