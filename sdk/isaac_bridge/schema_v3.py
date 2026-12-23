"""Public visible-v3 wire schema. Positions are measured from the top-left canvas corner.

The header specifies row counts, wire version and producer. P, E, N and S describe
players, entities, inventory and slots. Arrays are little-endian float32. The six
action heads form one mixed-radix integer; use action_code and action_of_code."""

# ------------------------------------------------------------------------------------------------- F1: identity
SCHEMA = 'isaac-visible-prlmens-g-v3'
VERSION = 2026111803
FRAME_BYTES = 131072
MAGIC = 61107

VERSION_BASE = 2026000000


def version_word(version):
    """header[6] for a schema VERSION: version - VERSION_BASE, exact in float32 (0 < word < 2^24)."""
    word = int(version) - VERSION_BASE
    if not 0 < word < 1 << 24:
        raise ValueError(f'schema_v3: VERSION {version} has no exact float32 header word (past 2042?)')
    return word


VERSION_WORD = version_word(VERSION)   # header[6]
HEADER = 8
# header[0..7]: magic, size (floats), p, e, n, s, VERSION_WORD, producer id (diagnostics only, never a model input)
H_MAGIC, H_SIZE, H_P, H_E, H_N, H_S, H_VERSION, H_PRODUCER = range(8)
PRODUCER = {'abplus': 0, 'rep_j746': 1, 'rep_plus': 2, 'recorder': 3}

# ------------------------------------------------------------------------------------------------- F1: room canvas
CANVAS_H, CANVAS_W = 16, 28

CELL = 40

ROOM_WORDS = 5
ROOM_W0 = (('inside', 1), ('collision', 3), ('solid', 1), ('pit', 1), ('destructible', 1), ('hazard', 1),
           ('door', 1), ('door_open', 1), ('door_locked', 1), ('door_target', 6), ('visited', 1), ('clear', 1),
           ('exit', 1))
# word 1, LSB first (23 bits)
ROOM_W1 = (('door_variant', 6), ('door_state', 4), ('red_room', 1), ('reserved_a', 6), ('reserved_b', 6))
ROOM_RAW = ('grid_type', 'grid_variant', 'grid_state')   # words 2..4
# decoded channels (RC 21): word 0's 13, word 1's 5, the 3 raw words; the model's scale of each (codes /64, DESIGN
# 2.2 and Q6: scalar-coded)
ROOM_CHANNELS = tuple(n for n, _ in ROOM_W0) + tuple(n for n, _ in ROOM_W1) + ROOM_RAW
RC = len(ROOM_CHANNELS)
ROOM_DECODE_SCALE = {'collision': 6, 'door_target': 64, 'door_variant': 64, 'door_state': 15, 'reserved_a': 64,
                     'reserved_b': 64, 'grid_type': 64, 'grid_variant': 256, 'grid_state': 256}   # others 1
LOCAL_SIDE = 9
LOCAL = LOCAL_SIDE * LOCAL_SIDE * ROOM_WORDS   # floats per body's local patch (same 5-word cells)

# ------------------------------------------------------------------------------------------------- F1: minimap
MAP_SIDE = 13
# one float per cell, LSB first (16 bits): the icon is the raw RoomType when shown or visited, else 0
MAP_BITS = (('shown', 1), ('visited', 1), ('clear', 1), ('current', 1), ('icon', 6), ('reserved', 6))
MAP_ICONS = 64
MAP_SHAPE_CELLS = {1: (0,), 2: (0,), 3: (0,), 4: (0, 13), 5: (0, 13), 6: (0, 1), 7: (0, 1), 8: (0, 1, 13, 14),
                   9: (1, 13, 14), 10: (0, 13, 14), 11: (0, 1, 14), 12: (0, 1, 13)}   # another shape: (0,)

FIXED = HEADER + CANVAS_H * CANVAS_W * ROOM_WORDS + MAP_SIDE * MAP_SIDE

# ------------------------------------------------------------------------------------------------- F1: tokens
PF, EF, NF, SF = 192, 64, 8, 24
BODY = PF + LOCAL     # floats per body (P token + its local patch)
RAGGED = {'body': PF, 'local': LOCAL, 'entity': EF, 'inventory': NF, 'slots': SF}
CAP_ENTITY = 128      # entities per frame at most (priority classes; the overflow counts P 176..180)
CAP_BODY = 8
ENTITY_CLASSES = ('interactable', 'monster', 'familiar', 'projectile', 'other')


def frame_floats(p, e, n, s):
    """The size check (header[1]): FIXED + p x (PF + LOCAL) + e x EF + n x NF + s x SF."""
    return FIXED + p * BODY + e * EF + n * NF + s * SF


# Column kinds: 'num' raw number (SCALE divides it in the model), 'known' a 0/1 known flag, 'bit' one bit of a bit
# block (0/1 on the wire), 'word16' a 16-bit flag word (decoded into 16 bits), 'bits8' a word decoded into 8 bits,
# 'cat:<namespace>' a categorical code (the `cat` table), 'id' a raw entity id (`identity`), 'item:<family>' an item
# id (`item`), 'anim' an anim hash code (`anim`), 'reserved' 0.

def _cols(spec, width):
    cols = [('reserved', 'reserved', '', 0.0)] * width
    for c, name, kind, unit, scale in spec:
        assert cols[c][0] == 'reserved', c
        cols[c] = (name, kind, unit, float(scale))
    return tuple(cols)


def _block(start, n, prefix, kind, unit='', scale=1.0):
    return [(start + i, f'{prefix}{i}', kind, unit, scale) for i in range(n)]


# P: one token per body (DESIGN 2.5). (col, name, kind, raw unit, model scale)
P_SPEC = [
    (0, 'x', 'num', 'canvas-frame px (Position.X - origin x)', 520),
    (1, 'y', 'num', 'canvas-frame px (Position.Y - origin y)', 520),
    (2, 'vx', 'num', 'px/frame', 10), (3, 'vy', 'num', 'px/frame', 10), (4, 'size', 'num', 'px', 20),
    (5, 'hearts', 'num', 'red half hearts (0 under Curse of the Unknown)', 12),
    (6, 'max_hearts', 'num', 'half hearts', 12), (7, 'soul', 'num', 'soul half hearts', 12),
    (8, 'bone', 'num', 'bone hearts', 6), (9, 'eternal', 'num', 'eternal hearts', 2),
    (10, 'golden', 'num', 'golden hearts', 2), (11, 'broken', 'num', 'broken hearts (AB+: 0)', 12),
    (12, 'rotten', 'num', 'rotten hearts (AB+: 0)', 12), (13, 'extra_lives', 'num', 'lives', 4),
    (14, 'coins', 'num', 'coins', 100), (15, 'bombs', 'num', 'bombs', 100), (16, 'keys', 'num', 'keys', 100),
    (17, 'giga_bombs', 'num', 'giga bombs (AB+: 0)', 10), (18, 'golden_bomb', 'num', '0/1 (AB+: 0)', 1),
    (19, 'golden_key', 'num', '0/1 (AB+: 0)', 1), (20, 'poop_mana', 'num', 'poop mana (AB+: 0)', 9),
    (21, 'soul_charge', 'num', 'GetEffectiveSoulCharge (AB+: 0)', 99),
    (22, 'blood_charge', 'num', 'GetEffectiveBloodCharge (AB+: 0)', 99),
    (23, 'damage', 'num', 'Damage', 10), (24, 'max_fire_delay', 'num', 'MaxFireDelay frames', 20),
    (25, 'shot_speed', 'num', 'ShotSpeed', 2), (26, 'range', 'num', 'tear range px (AB+ 260 h / -23.75)', 500),
    (27, 'move_speed', 'num', 'MoveSpeed', 2), (28, 'luck', 'num', 'Luck', 5),
    (29, 'can_fly', 'num', '0/1', 1), (30, 'invulnerable', 'num', '0/1 (damage cooldown > 0)', 1),
    (31, 'controls', 'num', '0/1 ControlsEnabled', 1), (32, 'dead', 'num', '0/1', 1),
    (33, 'head_dir', 'cat:direction', 'Direction -1..3 raw (direction_code)', 1),
    (34, 'fire_dir', 'cat:direction', 'Direction -1..3 raw (direction_code)', 1),
    (35, 'move_dir', 'cat:direction', 'Direction -1..3 raw (direction_code)', 1), (36, 'sprite_frame', 'num', 'sprite frame', 60),
    (37, 'weapon_charge', 'num', 'charge counter frames (known: P 51)', 60),
    (38, 'body_index', 'num', 'index in the frame', 4), (39, 'linked_body', 'num', 'partner index + 1, 0 none', 4),
    (40, 'stall_share', 'num', "decisions since the last progress / the stall limit, 0..1 (known: P 53)", 1),
    (41, 'grid_w', 'num', 'GetGridWidth (cells; the room fills canvas columns 0..grid_w-1)', 28),
    (42, 'grid_h', 'num', 'GetGridHeight (cells; the room fills canvas rows 0..grid_h-1)', 16),
    (48, 'health_known', 'known', 'not Curse of the Unknown', 1),
    (49, 'controller_known', 'known', 'ControllerIndex present', 1),
    (50, 'animation_known', 'known', 'animation name known', 1),
    (51, 'weapon_charge_known', 'known', 'P 37 read', 1),
    (52, 'bone_slots_known', 'known', 'IsBoneHeart readable (P 128..151)', 1),
    (53, 'stall_known', 'known', 'the stall rule exists here (AB+ training 1; a producer without it 0)', 1),
    (54, 'position_known', 'known', 'the body is a room entity (by InitSeed); 0: x / y / vx / vy and local patch 0', 1),
    (56, 'ptype', 'cat:ptype', 'PlayerType + 2 (-1 POSSESSOR -> 1)', 1),
    (57, 'body_role', 'cat:body_role', '1 main, 2 twin, 3 sub-player, 4 co-op baby, 5 co-op ghost', 1),
    (58, 'controller', 'cat:controller', 'ControllerIndex + 2', 1),
    (59, 'animation', 'cat:animation', 'index in the 14-name list + 1 (v2 order)', 1),
    (60, 'stage', 'cat:stage', 'LevelStage', 1), (61, 'stage_type', 'cat:stage_type', 'StageType + 1', 1),
    (62, 'room_type', 'cat:room_type', 'RoomType', 1), (63, 'difficulty', 'cat:difficulty', 'Difficulty + 1', 1),
    (64, 'game_version', 'cat:game_version', '1 AB+, 2 Rep, 3 Rep+', 1),
    (65, 'control_scheme', 'cat:control_scheme', 'Rep+ JacobEsauControls + 1, else 0', 1),
] + _block(72, 32, 'curse', 'bit', 'GetCurses bit i') \
  + _block(104, 24, 'black_slot', 'bit', 'GetBlackHearts bit i') \
  + _block(128, 24, 'bone_slot', 'bit', 'IsBoneHeart(i)') \
  + _block(152, 24, 'weapon', 'bit', 'HasWeaponType(i)') \
  + [(176 + i, f'overflow_{c}', 'num', 'entities dropped past the cap', 128) for i, c in enumerate(ENTITY_CLASSES)]
P_COLS = _cols(P_SPEC, PF)

# E: one token per entity (DESIGN 2.6)
E_SPEC = [
    (0, 'type', 'id', 'EntityType (identity)', 1), (1, 'variant', 'id', 'variant (identity)', 1),
    (2, 'subtype', 'id', 'subtype (identity; 0 for a pedestal under Curse of the Blind)', 1),
    (3, 'x', 'num', 'canvas-frame px (Position.X - origin x)', 520),
    (4, 'y', 'num', 'canvas-frame px (Position.Y - origin y)', 520),
    (5, 'vx', 'num', 'px/frame', 10), (6, 'vy', 'num', 'px/frame', 10), (7, 'size', 'num', 'px', 20),
    (8, 'size_mx', 'num', 'SizeMulti x', 1), (9, 'size_my', 'num', 'SizeMulti y', 1),
    (10, 'coll', 'num', 'EntityCollisionClass', 4), (11, 'gcoll', 'num', 'GridCollisionClass', 8),
    (12, 'cdmg', 'num', 'CollisionDamage', 2), (13, 'sprite_frame', 'num', 'frame', 60),
    (14, 'age', 'num', 'FrameCount', 60), (15, 'kind', 'cat:entity_kind',
                                             'raw kind + 1: 1 other, 2 tear, 3 projectile, 4 laser, 5 bomb, '
                                             '6 pickup, 7 npc, 8 knife, 9 familiar, 10 effect; 0 none', 1),
    (16, 'npc_flags', 'bits8', '1 IsEnemy, 2 IsVulnerableEnemy, 4 IsBoss, 8 CanShutDoors', 1),
    (17, 'anim', 'num', 'short animation list index', 8), (18, 'flip_x', 'num', '0/1', 1),
    (19, 'champion', 'cat:champion', 'ChampionColorIdx + 2', 1),
    (20, 'boss_hp', 'num', 'visible boss bar fraction', 1), (21, 'height', 'num', 'Height', 30),
    (22, 'fall', 'num', 'FallingSpeed', 10), (23, 'scale', 'num', 'Scale', 1),
    (24, 'l_cos', 'num', 'laser direction cos', 1), (25, 'l_sin', 'num', 'laser direction sin', 1),
    (26, 'l_len', 'num', 'laser length px', 300), (27, 'l_ex', 'num', 'laser end x, canvas-frame px', 520),
    (28, 'l_ey', 'num', 'laser end y, canvas-frame px', 520), (29, 'l_radius', 'num', 'laser radius px', 100),
    (30, 'l_circle', 'num', '0/1', 1), (31, 'price', 'cat:price', 'Price raw: coins > 0, devil deal < 0 (price_code)', 1),
    (32, 'identity_known', 'known', 'type / variant / subtype readable', 1),
    (33, 'flags_known', 'bits8', '1 tear namespace, 2 projectile, 4 entity flags, 8 anim_id', 1),
] + _block(34, 8, 'tear_w', 'word16', 'TearFlags bits 16k..16k+15, canonical (Rep TEARFLAG) numbering') \
  + _block(42, 4, 'proj_w', 'word16', 'ProjectileFlags bits 16k..16k+15 (PROJ_HIDDEN masked)') \
  + _block(46, 4, 'eflag_w', 'word16', 'EntityFlags bits 16k..16k+15 AND ENTITY_VISIBLE') \
  + [(50, 'anim_id', 'anim', 'hash(anm2 file, animation) mod 4095 + 1, 0 unknown', 1)]
E_COLS = _cols(E_SPEC, EF)

# N: inventory (DESIGN 2.7)
N_SPEC = [(0, 'owner', 'num', 'body_index', 4), (1, 'id', 'item:collectible', 'CollectibleType', 1),
          (2, 'count', 'num', 'GetCollectibleNum', 4), (3, 'id_known', 'known', '', 1),
          (4, 'display_order', 'num', 'HUD order', 32), (5, 'display_order_known', 'known', '', 1)]
N_COLS = _cols(N_SPEC, NF)

# S: slots (DESIGN 2.7)
S_SPEC = [(0, 'owner', 'num', 'body_index', 4),
          (1, 'family', 'cat:slot_family', '1 active, 2 trinket, 3 pill, 4 card, 5 poop spell, 6 crafting bag item, '
                                           '7 crafting output', 1),
          (2, 'slot', 'num', 'active slot / pocket index / poop queue position', 4),
          (3, 'id', 'item:by_family', 'id in the family namespace (trinket & 0x7fff; pill effect + 1 if identified)',
           1),
          (4, 'occupied', 'num', '0/1', 1), (5, 'selected', 'num', '0/1 what the button uses now', 1),
          (6, 'charge', 'num', 'active charge', 12), (7, 'max_charge', 'num', 'MaxCharges', 12),
          (8, 'id_known', 'known', '', 1), (9, 'selected_known', 'known', '', 1), (10, 'charge_known', 'known', '', 1),
          (11, 'pill_colour', 'item:pill_colour', 'PillColor & 0x7ff', 1),
          (12, 'battery', 'num', 'GetBatteryCharge', 12), (13, 'golden', 'num', '0/1 trinket 0x8000 / PILL_GOLD', 1),
          (14, 'giant', 'num', '0/1 pill 0x800', 1), (15, 'display_order', 'num', 'pocket order', 4),
          (16, 'display_order_known', 'known', '', 1),
          (17, 'charge_type', 'cat:charge_type', 'ItemConfig ChargeType + 1', 1),
          (18, 'sub_charge', 'num', 'GetActiveSubCharge', 12), (19, 'sub_charge_known', 'known', '', 1)]
S_COLS = _cols(S_SPEC, SF)


def col(cols, name):
    """The column number of `name` in P_COLS / E_COLS / N_COLS / S_COLS."""
    for i, c in enumerate(cols):
        if c[0] == name:
            return i
    raise KeyError(name)


def scale_vector(cols):
    """The model's divisor per column (1 for every non-numeric / reserved column)."""
    return tuple(c[3] if c[1] == 'num' and c[3] else 1.0 for c in cols)


NUM_CLAMP = 8.0


_GRID_X, _GRID_Y = 28 * CELL / 520, 16 * CELL / 520
NUM_RANGE = {
    'P': {'x': (0.0, _GRID_X), 'y': (0.0, _GRID_Y), 'vx': None, 'vy': None, 'size': None,
          'hearts': (0.0, 2.0), 'max_hearts': (0.0, 2.0), 'soul': (0.0, 2.0), 'bone': (0.0, 2.0),
          'eternal': (0.0, 0.5), 'golden': None, 'broken': (0.0, 1.0), 'rotten': (0.0, 1.0), 'extra_lives': None,
          'coins': (0.0, 0.99),   # (AB+ <= 99; Rep up to 999 = 9.99 meets the clamp at 8)
          'bombs': (0.0, 0.99), 'keys': (0.0, 0.99), 'giga_bombs': None,
          'golden_bomb': (0.0, 1.0), 'golden_key': (0.0, 1.0), 'poop_mana': (0.0, 1.0), 'soul_charge': None,
          'blood_charge': None, 'damage': None, 'max_fire_delay': None, 'shot_speed': None, 'range': None,
          'move_speed': (0.0, 1.0), 'luck': None, 'can_fly': (0.0, 1.0), 'invulnerable': (0.0, 1.0),
          'controls': (0.0, 1.0), 'dead': (0.0, 1.0), 'sprite_frame': None, 'weapon_charge': None, 'body_index': (0.0, 0.75),
          'linked_body': (0.0, 1.0), 'stall_share': (0.0, 1.0), 'grid_w': (15 / 28, 1.0), 'grid_h': (9 / 16, 1.0),
          **{f'overflow_{c}': None for c in ENTITY_CLASSES}},
    'E': {'x': (-0.25, _GRID_X + 0.25), 'y': (-0.25, _GRID_Y + 0.25), 'vx': None, 'vy': None, 'size': None,
          'size_mx': None, 'size_my': None, 'coll': (0.0, 1.0), 'gcoll': (0.0, 1.0), 'cdmg': None,
          'sprite_frame': None, 'age': None, 'anim': None, 'flip_x': (0.0, 1.0), 'boss_hp': (0.0, 1.0),
          'height': None, 'fall': None, 'scale': None, 'l_cos': (-1.0, 1.0), 'l_sin': (-1.0, 1.0), 'l_len': None,
          'l_ex': None, 'l_ey': None, 'l_radius': None, 'l_circle': (0.0, 1.0)},
    'N': {'owner': (0.0, 0.75), 'count': None, 'display_order': None},
    'S': {'owner': (0.0, 0.75), 'slot': None, 'occupied': (0.0, 1.0), 'selected': (0.0, 1.0), 'charge': (0.0, 1.0),
          'max_charge': (0.0, 1.0), 'battery': (0.0, 1.0), 'golden': (0.0, 1.0), 'giant': (0.0, 1.0),
          'display_order': None, 'sub_charge': None},
}


REL_SCALE = {'offset': 200.0, 'distance': 300.0}


PRICE_COIN_SCALE = 15.0


ABP_RANGES = {
    'weapon_type_max': (10, 'enums 931-942 WeaponType 0..10, NUM_WEAPON_TYPES 11; disasm HasWeaponType 0x7819a0: '
                            'byte at +0x2628 + id, no bounds check'),
    'heart_slots': (24, "the P bit blocks (24); per body the bound is (max + soul + 1) // 2 + bones (IsBoneHeart: the "
                        "engine's limit 0x667400) and (soul + 1) // 2 for the black mask; measured: no bit past them"),
    'door_slots': (8, 'enums 1143-1153 DoorSlot 0..7, NUM_DOOR_SLOTS 8; disasm GetDoor 0x781030: -1..7 checked'),
    'collectibles': (553, 'enums 2260 NUM_COLLECTIBLES 553; measured GetCollectibles().Size 553; disasm '
                          'NumCollectibleHeld 0x65cc20: the count table read at id, no bounds check'),
    'pills': (14, 'enums 1205-1220 PillColor, NUM_PILLS 14; disasm IsPillIdentified 0x7815b0: byte at +0x8e4 + colour, '
                  'no bounds check'),
    'pocket_slots': (2, 'disasm GetMaxPoketItems 0x658df0: 1, or 2 with 251 / 252 / 416 / 454; GetCard / GetPill '
                        '0x657bf0 / 0x657c10: no bounds check; measured slot 1 with Polydactyly'),
    'trinket_slots': (2, "disasm GetMaxTrinkets 0x655c90: 1, or 2 with 139 / 458; GetTrinket 0x657d40: slot <= 1 checked; "
                         "measured with Mom's Purse"),
    'grid_cells': (448, 'disasm GetGridEntity 0x781100: index <= 447 checked; GetGridCollision 0x82d0a0: only < 0 '
                        'checked; 28 x 16'),
}
# Decorative effects (the convention above): effect variant -> (name, why); abp_bridge.lua V3_DECORATIVE_SPEC and the
# generated header carry the same (tests). AB+ numbering = Rep below 118; 118+ Rep only.
DECORATIVE_EFFECTS = {
    2: ('BLOOD_EXPLOSION', 'the splash of a death: drawn after the kill, no collision, no damage'),
    3: ('FLY_EXPLOSION', 'the splash of a fly dying: after the kill, no collision, no damage'),
    4: ('ROCK_PARTICLE', 'debris of a broken rock: the rock cell is in the room canvas'),
    5: ('BLOOD_PARTICLE', 'blood debris of a hit: no collision, no damage'),
    7: ('BLOOD_SPLAT', 'a blood stain on the floor: no collision, no damage'),
    11: ('BULLET_POOF', 'the poof of a projectile ending: the projectile itself was sent'),
    12: ('TEAR_POOF_A', 'the poof of a tear ending: the tear itself was sent'),
    13: ('TEAR_POOF_B', 'the poof of a tear ending: the tear itself was sent'),
    14: ('CROSS_POOF', 'a poof animation: no collision, no damage'),
    15: ('POOF01', 'a poof animation (spawn / death): no collision, no damage'),
    16: ('POOF02', 'a poof animation (spawn / death): no collision, no damage'),
    17: ('POOF04', 'a poof animation (spawn / death): no collision, no damage'),
    18: ('BOMB_CRATER', 'the scorch mark a bomb leaves: no collision, no damage'),
    21: ('TINY_BUG', 'ambient critter: no collision, no damage'),
    27: ('WOOD_PARTICLE', 'debris of a broken object: no collision, no damage'),
    33: ('TINY_FLY', 'ambient critter: no collision, no damage'),
    35: ('TOOTH_PARTICLE', 'debris of a hit: no collision, no damage'),
    38: ('SPIDER_EXPLOSION', 'the splash of a spider dying: after the kill, no collision'),
    41: ('WATER_DROPLET', 'a drop falling from the ceiling (V1: above the grid): no collision, no damage'),
    43: ('POOP_EXPLOSION', 'debris of a broken poop: the poop cell is in the room canvas'),
    50: ('LASER_IMPACT', 'the flash where a laser hits: the laser itself (and its end point) was sent'),
    58: ('POOP_PARTICLE', 'debris of a broken poop: no collision, no damage'),
    62: ('ROCK_EXPLOSION', 'the burst of a broken rock: the rock cell is in the room canvas'),
    63: ('WORM', 'ambient critter: no collision, no damage'),
    64: ('BEETLE', 'ambient critter: no collision, no damage'),
    66: ('EMBER_PARTICLE', 'sparks of a fire place: the fire itself (an entity) was sent'),
    68: ('WALL_BUG', 'ambient critter on the walls: no collision, no damage'),
    69: ('BUTTERFLY', 'ambient critter: no collision, no damage'),
    70: ('BLOOD_DROP', 'a blood drop of a hit: no collision, no damage'),
    75: ('BAR_PARTICLE', 'debris particles: no collision, no damage'),
    77: ('LARGE_BLOOD_EXPLOSION', 'the splash of a big death: after the kill, no collision'),
    79: ('TEAR_POOF_SMALL', 'the poof of a tear ending: the tear itself was sent'),
    80: ('TEAR_POOF_VERYSMALL', 'the poof of a tear ending: the tear itself was sent'),
    85: ('DIAMOND_PARTICLE', 'debris particles: no collision, no damage'),
    86: ('NAIL_PARTICLE', 'debris particles: no collision, no damage'),
    87: ('FALLING_EMBER', 'ambient embers: no collision, no damage'),
    88: ('DARK_BALL_SMOKE_PARTICLE', 'smoke particles of a projectile: the projectile itself was sent'),
    95: ('GOLD_PARTICLE', 'sparkle particles: no collision, no damage'),
    98: ('COIN_PARTICLE', 'sparkle of a coin: the coin itself (a pickup) was sent'),
    99: ('WATER_SPLASH', 'a splash in water: no collision, no damage'),
    114: ('FORGOTTEN_CHAIN', 'the chain drawn between the Soul and the Forgotten body: both ends (the controlled body and the familiar 3.900) are sent; 9 segments, no new information'),
    130: ('LEECH_EXPLOSION', 'Rep: the splash of a leech dying: after the kill, no collision'),
    131: ('MAGGOT_EXPLOSION', 'Rep: the splash of a maggot dying: after the kill, no collision'),
    132: ('BIG_SPLASH', 'Rep: a splash in water: no collision, no damage'),
    133: ('WATER_RIPPLE', 'Rep: a ripple in water: no collision, no damage'),
    135: ('RAIN_DROP', 'Rep: a rain drop: no collision, no damage'),
    140: ('BACKDROP_DECORATION', 'Rep: backdrop decoration: no collision, no damage'),
    145: ('ROCK_POOF', 'Rep: the poof of a broken rock: the rock cell is in the room canvas'),
}


REP_RANGES = {
    'weapon_type_max': (15, 'E_REP:1396 WeaponType 1..15 -- UNVERIFIED'),
    'heart_slots': (24, 'as AB+ -- UNVERIFIED'),
    'door_slots': (8, 'DoorSlot 0..7 -- UNVERIFIED'),
    'collectibles': (733, 'REPA items.xml max 732 -- UNVERIFIED'),
    'pills': (15, 'E_REP:1735 PillColor to PILL_GOLD 14 (giant flag 0x800 apart) -- UNVERIFIED'),
    'pocket_slots': (4, 'DOC:EP GetCard / GetPill slots 0..3 -- UNVERIFIED'),
    'trinket_slots': (2, 'as AB+ -- UNVERIFIED'),
    'grid_cells': (448, 'as AB+ -- UNVERIFIED'),
}

# ------------------------------------------------------------------------------------------------- F1: tables
# identity (existing, 65536 x 24): the raw id; < 0 or >= 65535 (or NaN) -> IDENTITY_UNKNOWN; 0 the padding row
IDENTITY_ROWS, IDENTITY_UNKNOWN = 65536, 65535
# item (new, 8192 x 24): family namespaces (base, size); id 0 -> row 0 (none); 0 < id < size -> base + id; any other
# id (negative, too large, NaN) -> ITEM_UNKNOWN. A pill effect is written as effect + 1 (0: unidentified / none).
ITEM_ROWS, ITEM_UNKNOWN = 8192, 8191
ITEM_NS = {'collectible': (0, 2048), 'trinket': (2048, 512), 'card': (2560, 256), 'pill_effect': (2816, 128),
           'pill_colour': (2944, 64), 'poop_spell': (3008, 64), 'crafting': (3072, 128)}   # 3200..8190 reserved
# the S family code -> its item namespace (S col 3)
FAMILY_ITEM_NS = {1: 'collectible', 2: 'trinket', 3: 'pill_effect', 4: 'card', 5: 'poop_spell', 6: 'crafting',
                  7: 'collectible'}
# cat (new, 1024 x 16): code 0 -> row 0 (none); else base + min(code, size - 1); a negative or NaN code -> base +
# size - 1 (the namespace's last row: out of range / unknown)
CAT_ROWS = 1024
CAT_NS = {'ptype': (0, 64), 'body_role': (64, 16), 'controller': (80, 16), 'animation': (96, 32), 'stage': (128, 32),
          'stage_type': (160, 16), 'room_type': (176, 64), 'difficulty': (240, 16), 'game_version': (256, 16),
          'control_scheme': (272, 16), 'entity_kind': (288, 16), 'champion': (304, 64), 'slot_family': (368, 16),
          'charge_type': (384, 16), 'price': (400, 128), 'direction': (528, 8)}   # 536..1023 free
# code conventions: +2 (so -1 = 1 and 0 = 2; 0 stays "none") for these
CAT_PLUS2 = ('ptype', 'controller', 'champion')

PRICE_CODES = {-1: 100, -2: 101, -3: 102, -1000: 103}


def price_code(v):
    if _bad(v):
        return CAT_NS['price'][1] - 1
    v = int(v)
    if v == 0:
        return 0
    if 1 <= v <= 99:
        return v
    return PRICE_CODES.get(v, CAT_NS['price'][1] - 1)


def direction_code(v):
    """Direction -1..3 (NO_DIRECTION, LEFT, UP, RIGHT, DOWN: enums.lua 1064) -> 1..5; else the last row."""
    if _bad(v) or not -1 <= v <= 3:
        return CAT_NS['direction'][1] - 1
    return int(v) + 2


CAT_FROM_RAW = {'price': price_code, 'direction': direction_code}


def wire_cat_index(ns, wire):
    """cat row of a 'cat:<ns>' column's wire value (the model does the same)."""
    f = CAT_FROM_RAW.get(ns)
    return cat_index(ns, f(wire) if f else wire)
# anim (new, 4096 x 16): hash(file, animation) mod 4095 + 1, 0 unknown (collisions accepted)
ANIM_ROWS = 4096
GAME_VERSION = {'abplus': 1, 'rep': 2, 'rep_plus': 3}
BODY_ROLE = {'main': 1, 'twin': 2, 'sub': 3, 'coop_baby': 4, 'coop_ghost': 5}
SLOT_FAMILY = {'active': 1, 'trinket': 2, 'pill': 3, 'card': 4, 'poop_spell': 5, 'crafting_item': 6,
               'crafting_output': 7}

ENTITY_KIND = {'other': 1, 'tear': 2, 'projectile': 3, 'laser': 4, 'bomb': 5, 'pickup': 6, 'npc': 7, 'knife': 8,
               'familiar': 9, 'effect': 10}


def _bad(v):
    return v != v   # NaN


def identity_index(v):
    """identity row of a raw entity id (the model does the same with torch.where)."""
    if _bad(v) or v < 0 or v >= IDENTITY_UNKNOWN:
        return IDENTITY_UNKNOWN
    return int(v)


def item_index(ns, v):
    base, size = ITEM_NS[ns]
    if _bad(v):
        return ITEM_UNKNOWN
    v = int(v)
    if v == 0:
        return 0
    return base + v if 0 < v < size else ITEM_UNKNOWN


def cat_index(ns, code):
    base, size = CAT_NS[ns]
    if _bad(code) or code < 0:
        return base + size - 1
    code = int(code)
    return 0 if code == 0 else base + min(code, size - 1)


def map_icon_index(code):
    if _bad(code) or code < 0:
        return MAP_ICONS - 1
    return min(int(code), MAP_ICONS - 1)


# ------------------------------------------------------------------------------------------------- F1: flags
FLAG_WORD_BITS = 16
TEAR_WORDS, PROJ_WORDS, EFLAG_WORDS = 8, 4, 4     # 128, 64 and 64 bits
# AB+ TearFlags bit -> canonical (Rep TEARFLAG(n)) bit, by name (DESIGN 2.6; MIGAN = MULLIGAN, BOMBERANG = BOOMERANG)
TEAR_AB_TO_CANON = {**{b: b for b in range(30)}, 30: 35, 31: 30, 32: 31, 33: 32, 43: 33, 60: 127,
                    **{b: b + 2 for b in range(34, 43)}, **{b: b + 2 for b in range(44, 60)}}
# ProjectileFlags bits hidden from the actor (Q5: future behaviour): CHANGE_FLAGS_AFTER_TIMEOUT 32,
# CHANGE_VELOCITY_AFTER_TIMEOUT 33; numbering identical on AB+ and Rep
PROJ_HIDDEN = (32, 33)
# EntityFlags shown (Rep numbering = AB+ numbering on 0..37): the visible-status mask
ENTITY_VISIBLE = (5, 6, 7, 8, 9, 10, 11, 12, 24, 29, 34, 49, 50, 51, 52, 54, 56, 57, 58)


def mask_bits(bits):
    m = 0
    for b in bits:
        m |= 1 << b
    return m


ENTITY_VISIBLE_MASK = mask_bits(ENTITY_VISIBLE)
PROJ_VISIBLE_MASK = ((1 << 64) - 1) & ~mask_bits(PROJ_HIDDEN)


def flag_words(value, n_words):
    """A flag integer as n 16-bit words (word k: bits 16k..16k+15), the wire's encoding."""
    return [float((int(value) >> (FLAG_WORD_BITS * k)) & 0xffff) for k in range(n_words)]


def tear_canonical(ab_value):
    """An AB+ TearFlags integer remapped to the canonical numbering."""
    out = 0
    for b, c in TEAR_AB_TO_CANON.items():
        if (int(ab_value) >> b) & 1:
            out |= 1 << c
    return out


# ------------------------------------------------------------------------------------------------- F2: actions
HEADS = ('move', 'shoot', 'bomb', 'item', 'pill', 'drop')
HEAD_SIZES = (9, 5, 2, 2, 2, 2)
N_HEADS = len(HEADS)                    # pending / actions int64 per decision
N_LOGITS = sum(HEAD_SIZES)              # pi outputs, the pending one-hot, the CRN uniform columns
CRN_COLS = N_LOGITS
DROP_BIAS = -4.0                        # pi.bias of drop = 1 at initialisation (TokPolicy USE_BIAS)
# ButtonAction names per head value (mapped by NAME: Rep+ renumbered ButtonAction)
MOVE = ((), ('UP',), ('UP', 'RIGHT'), ('RIGHT',), ('RIGHT', 'DOWN'), ('DOWN',), ('DOWN', 'LEFT'), ('LEFT',),
        ('LEFT', 'UP'))
SHOOT = ((), ('SHOOTUP',), ('SHOOTRIGHT',), ('SHOOTDOWN',), ('SHOOTLEFT',))
BUTTON = {'bomb': 'BOMB', 'item': 'ITEM', 'pill': 'PILLCARD', 'drop': 'DROP'}
# AB+ / Rep J746 ButtonAction numbers (Rep+: by name, values unverified)
BUTTON_ACTION_ABP = {'LEFT': 0, 'RIGHT': 1, 'UP': 2, 'DOWN': 3, 'SHOOTLEFT': 4, 'SHOOTRIGHT': 5, 'SHOOTUP': 6,
                     'SHOOTDOWN': 7, 'BOMB': 8, 'ITEM': 9, 'PILLCARD': 10, 'DROP': 11}
# action_code = m + 9 s + 45 b + 90 i + 180 p + 360 d (720 codes)
ACTION_CODE_MUL = (1, 9, 45, 90, 180, 360)
N_ACTION_CODES = 720
# the step line: 'S rep m s b i p d' (the 7th number absent = 0); JSON step key 'drop'
STEP_LINE_FIELDS = ('rep', 'move', 'shoot', 'bomb', 'item', 'pill', 'drop')


def action_code(m, s, b, i, p, d=0):
    return m * 1 + s * 9 + b * 45 + i * 90 + p * 180 + d * 360


def action_of_code(code):
    out = []
    for size in HEAD_SIZES:
        out.append(code % size)
        code //= size
    return tuple(out)


# ------------------------------------------------------------------------------------------------- F4: records
ACTION_F = N_HEADS
V2_FIELDS = tuple(f'pend{k}' for k in range(N_HEADS)) + tuple(f'act{k}' for k in range(N_HEADS)) + (
    'weight', 'ret', 'gain', 'spread', 'taken', 'best', 'j', 'n', 'depth', 'hold', 'intent', 'kind', 'point',
    'worker', 'version', 'value', 'logp', 'rep', 'trig')
V2_META = len(V2_FIELDS)

TEACH_FIELDS = tuple(f'pend{k}' for k in range(N_HEADS)) + tuple(f'danger{k}' for k in range(9)) + (
    'move', 'depth', 'safe', 'pad')
TEACH_META = len(TEACH_FIELDS)
