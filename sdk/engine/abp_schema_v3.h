#ifndef ABP_SCHEMA_V3_H
#define ABP_SCHEMA_V3_H

/* ---- F1: identity and header */
#define ABP_V3_SCHEMA "isaac-visible-prlmens-g-v3"
#define ABP_V3_VERSION 2026111803
#define ABP_V3_FRAME_BYTES 131072
#define ABP_V3_MAGIC 61107
/* header[6]: VERSION - 2026000000, exact in float32 (schema_v3.version_word) */
#define ABP_V3_VERSION_WORD 111803
#define ABP_V3_HEADER 8
#define ABP_V3_H_MAGIC 0
#define ABP_V3_H_SIZE 1
#define ABP_V3_H_P 2
#define ABP_V3_H_E 3
#define ABP_V3_H_N 4
#define ABP_V3_H_S 5
#define ABP_V3_H_VERSION 6
#define ABP_V3_H_PRODUCER 7
#define ABP_V3_PRODUCER_ABPLUS 0
#define ABP_V3_PRODUCER_REP_J746 1
#define ABP_V3_PRODUCER_REP_PLUS 2
#define ABP_V3_PRODUCER_RECORDER 3

/* ---- F1: room canvas (per cell: word 0 bits, word 1 bits, grid type, variant, state) */
#define ABP_V3_CANVAS_H 16
#define ABP_V3_CANVAS_W 28
#define ABP_V3_ROOM_WORDS 5
#define ABP_V3_RC 21

#define ABP_V3_CELL 40

#define ABP_V3_NUM_CLAMP_MILLI 8000
#define ABP_V3_W0_INSIDE_SHIFT 0
#define ABP_V3_W0_INSIDE_BITS 1
#define ABP_V3_W0_COLLISION_SHIFT 1
#define ABP_V3_W0_COLLISION_BITS 3
#define ABP_V3_W0_SOLID_SHIFT 4
#define ABP_V3_W0_SOLID_BITS 1
#define ABP_V3_W0_PIT_SHIFT 5
#define ABP_V3_W0_PIT_BITS 1
#define ABP_V3_W0_DESTRUCTIBLE_SHIFT 6
#define ABP_V3_W0_DESTRUCTIBLE_BITS 1
#define ABP_V3_W0_HAZARD_SHIFT 7
#define ABP_V3_W0_HAZARD_BITS 1
#define ABP_V3_W0_DOOR_SHIFT 8
#define ABP_V3_W0_DOOR_BITS 1
#define ABP_V3_W0_DOOR_OPEN_SHIFT 9
#define ABP_V3_W0_DOOR_OPEN_BITS 1
#define ABP_V3_W0_DOOR_LOCKED_SHIFT 10
#define ABP_V3_W0_DOOR_LOCKED_BITS 1
#define ABP_V3_W0_DOOR_TARGET_SHIFT 11
#define ABP_V3_W0_DOOR_TARGET_BITS 6
#define ABP_V3_W0_VISITED_SHIFT 17
#define ABP_V3_W0_VISITED_BITS 1
#define ABP_V3_W0_CLEAR_SHIFT 18
#define ABP_V3_W0_CLEAR_BITS 1
#define ABP_V3_W0_EXIT_SHIFT 19
#define ABP_V3_W0_EXIT_BITS 1
#define ABP_V3_W0_TOTAL_BITS 20
#define ABP_V3_W1_DOOR_VARIANT_SHIFT 0
#define ABP_V3_W1_DOOR_VARIANT_BITS 6
#define ABP_V3_W1_DOOR_STATE_SHIFT 6
#define ABP_V3_W1_DOOR_STATE_BITS 4
#define ABP_V3_W1_RED_ROOM_SHIFT 10
#define ABP_V3_W1_RED_ROOM_BITS 1
#define ABP_V3_W1_RESERVED_A_SHIFT 11
#define ABP_V3_W1_RESERVED_A_BITS 6
#define ABP_V3_W1_RESERVED_B_SHIFT 17
#define ABP_V3_W1_RESERVED_B_BITS 6
#define ABP_V3_W1_TOTAL_BITS 23
#define ABP_V3_LOCAL_SIDE 9
#define ABP_V3_LOCAL 405

/* ---- F1: minimap (one float per cell) */
#define ABP_V3_MAP_SIDE 13
#define ABP_V3_MAP_ICONS 64
#define ABP_V3_MAP_SHOWN_SHIFT 0
#define ABP_V3_MAP_SHOWN_BITS 1
#define ABP_V3_MAP_VISITED_SHIFT 1
#define ABP_V3_MAP_VISITED_BITS 1
#define ABP_V3_MAP_CLEAR_SHIFT 2
#define ABP_V3_MAP_CLEAR_BITS 1
#define ABP_V3_MAP_CURRENT_SHIFT 3
#define ABP_V3_MAP_CURRENT_BITS 1
#define ABP_V3_MAP_ICON_SHIFT 4
#define ABP_V3_MAP_ICON_BITS 6
#define ABP_V3_MAP_RESERVED_SHIFT 10
#define ABP_V3_MAP_RESERVED_BITS 6
#define ABP_V3_MAP_TOTAL_BITS 16

/* ---- F1: sizes */
#define ABP_V3_FIXED 2417
#define ABP_V3_PF 192
#define ABP_V3_EF 64
#define ABP_V3_NF 8
#define ABP_V3_SF 24
#define ABP_V3_BODY 597
#define ABP_V3_CAP_ENTITY 128
#define ABP_V3_CAP_BODY 8
/* frame floats = ABP_V3_FIXED + p * ABP_V3_BODY + e * ABP_V3_EF + n * ABP_V3_NF + s * ABP_V3_SF */

/* ---- F1: columns (raw units on the wire; reserved columns 0) */
#define ABP_V3_P_X 0   /* num: canvas-frame px (Position.X - origin x) */
#define ABP_V3_P_Y 1   /* num: canvas-frame px (Position.Y - origin y) */
#define ABP_V3_P_VX 2   /* num: px/frame */
#define ABP_V3_P_VY 3   /* num: px/frame */
#define ABP_V3_P_SIZE 4   /* num: px */
#define ABP_V3_P_HEARTS 5   /* num: red half hearts (0 under Curse of the Unknown) */
#define ABP_V3_P_MAX_HEARTS 6   /* num: half hearts */
#define ABP_V3_P_SOUL 7   /* num: soul half hearts */
#define ABP_V3_P_BONE 8   /* num: bone hearts */
#define ABP_V3_P_ETERNAL 9   /* num: eternal hearts */
#define ABP_V3_P_GOLDEN 10   /* num: golden hearts */
#define ABP_V3_P_BROKEN 11   /* num: broken hearts (AB+: 0) */
#define ABP_V3_P_ROTTEN 12   /* num: rotten hearts (AB+: 0) */
#define ABP_V3_P_EXTRA_LIVES 13   /* num: lives */
#define ABP_V3_P_COINS 14   /* num: coins */
#define ABP_V3_P_BOMBS 15   /* num: bombs */
#define ABP_V3_P_KEYS 16   /* num: keys */
#define ABP_V3_P_GIGA_BOMBS 17   /* num: giga bombs (AB+: 0) */
#define ABP_V3_P_GOLDEN_BOMB 18   /* num: 0/1 (AB+: 0) */
#define ABP_V3_P_GOLDEN_KEY 19   /* num: 0/1 (AB+: 0) */
#define ABP_V3_P_POOP_MANA 20   /* num: poop mana (AB+: 0) */
#define ABP_V3_P_SOUL_CHARGE 21   /* num: GetEffectiveSoulCharge (AB+: 0) */
#define ABP_V3_P_BLOOD_CHARGE 22   /* num: GetEffectiveBloodCharge (AB+: 0) */
#define ABP_V3_P_DAMAGE 23   /* num: Damage */
#define ABP_V3_P_MAX_FIRE_DELAY 24   /* num: MaxFireDelay frames */
#define ABP_V3_P_SHOT_SPEED 25   /* num: ShotSpeed */
#define ABP_V3_P_RANGE 26   /* num: tear range px (AB+ 260 h / -23.75) */
#define ABP_V3_P_MOVE_SPEED 27   /* num: MoveSpeed */
#define ABP_V3_P_LUCK 28   /* num: Luck */
#define ABP_V3_P_CAN_FLY 29   /* num: 0/1 */
#define ABP_V3_P_INVULNERABLE 30   /* num: 0/1 (damage cooldown > 0) */
#define ABP_V3_P_CONTROLS 31   /* num: 0/1 ControlsEnabled */
#define ABP_V3_P_DEAD 32   /* num: 0/1 */
#define ABP_V3_P_HEAD_DIR 33   /* cat:direction: Direction -1..3 raw (direction_code) */
#define ABP_V3_P_FIRE_DIR 34   /* cat:direction: Direction -1..3 raw (direction_code) */
#define ABP_V3_P_MOVE_DIR 35   /* cat:direction: Direction -1..3 raw (direction_code) */
#define ABP_V3_P_SPRITE_FRAME 36   /* num: sprite frame */
#define ABP_V3_P_WEAPON_CHARGE 37   /* num: charge counter frames (known: P 51) */
#define ABP_V3_P_BODY_INDEX 38   /* num: index in the frame */
#define ABP_V3_P_LINKED_BODY 39   /* num: partner index + 1, 0 none */
#define ABP_V3_P_STALL_SHARE 40   /* num: decisions since the last progress / the stall limit, 0..1 (known: P 53) */
#define ABP_V3_P_GRID_W 41   /* num: GetGridWidth (cells; the room fills canvas columns 0..grid_w-1) */
#define ABP_V3_P_GRID_H 42   /* num: GetGridHeight (cells; the room fills canvas rows 0..grid_h-1) */
#define ABP_V3_P_HEALTH_KNOWN 48   /* known: not Curse of the Unknown */
#define ABP_V3_P_CONTROLLER_KNOWN 49   /* known: ControllerIndex present */
#define ABP_V3_P_ANIMATION_KNOWN 50   /* known: animation name known */
#define ABP_V3_P_WEAPON_CHARGE_KNOWN 51   /* known: P 37 read */
#define ABP_V3_P_BONE_SLOTS_KNOWN 52   /* known: IsBoneHeart readable (P 128..151) */
#define ABP_V3_P_STALL_KNOWN 53   /* known: the stall rule exists here (AB+ training 1; a producer without it 0) */
#define ABP_V3_P_POSITION_KNOWN 54   /* known: the body is a room entity (by InitSeed); 0: x / y / vx / vy and local patch 0 */
#define ABP_V3_P_PTYPE 56   /* cat:ptype: PlayerType + 2 (-1 POSSESSOR -> 1) */
#define ABP_V3_P_BODY_ROLE 57   /* cat:body_role: 1 main, 2 twin, 3 sub-player, 4 co-op baby, 5 co-op ghost */
#define ABP_V3_P_CONTROLLER 58   /* cat:controller: ControllerIndex + 2 */
#define ABP_V3_P_ANIMATION 59   /* cat:animation: index in the 14-name list + 1 (v2 order) */
#define ABP_V3_P_STAGE 60   /* cat:stage: LevelStage */
#define ABP_V3_P_STAGE_TYPE 61   /* cat:stage_type: StageType + 1 */
#define ABP_V3_P_ROOM_TYPE 62   /* cat:room_type: RoomType */
#define ABP_V3_P_DIFFICULTY 63   /* cat:difficulty: Difficulty + 1 */
#define ABP_V3_P_GAME_VERSION 64   /* cat:game_version: 1 AB+, 2 Rep, 3 Rep+ */
#define ABP_V3_P_CONTROL_SCHEME 65   /* cat:control_scheme: Rep+ JacobEsauControls + 1, else 0 */
#define ABP_V3_P_CURSE_FIRST 72
#define ABP_V3_P_CURSE_N 32
#define ABP_V3_P_BLACK_SLOT_FIRST 104
#define ABP_V3_P_BLACK_SLOT_N 24
#define ABP_V3_P_BONE_SLOT_FIRST 128
#define ABP_V3_P_BONE_SLOT_N 24
#define ABP_V3_P_WEAPON_FIRST 152
#define ABP_V3_P_WEAPON_N 24
#define ABP_V3_P_OVERFLOW_INTERACTABLE 176   /* num: entities dropped past the cap */
#define ABP_V3_P_OVERFLOW_MONSTER 177   /* num: entities dropped past the cap */
#define ABP_V3_P_OVERFLOW_FAMILIAR 178   /* num: entities dropped past the cap */
#define ABP_V3_P_OVERFLOW_PROJECTILE 179   /* num: entities dropped past the cap */
#define ABP_V3_P_OVERFLOW_OTHER 180   /* num: entities dropped past the cap */
#define ABP_V3_E_TYPE 0   /* id: EntityType (identity) */
#define ABP_V3_E_VARIANT 1   /* id: variant (identity) */
#define ABP_V3_E_SUBTYPE 2   /* id: subtype (identity; 0 for a pedestal under Curse of the Blind) */
#define ABP_V3_E_X 3   /* num: canvas-frame px (Position.X - origin x) */
#define ABP_V3_E_Y 4   /* num: canvas-frame px (Position.Y - origin y) */
#define ABP_V3_E_VX 5   /* num: px/frame */
#define ABP_V3_E_VY 6   /* num: px/frame */
#define ABP_V3_E_SIZE 7   /* num: px */
#define ABP_V3_E_SIZE_MX 8   /* num: SizeMulti x */
#define ABP_V3_E_SIZE_MY 9   /* num: SizeMulti y */
#define ABP_V3_E_COLL 10   /* num: EntityCollisionClass */
#define ABP_V3_E_GCOLL 11   /* num: GridCollisionClass */
#define ABP_V3_E_CDMG 12   /* num: CollisionDamage */
#define ABP_V3_E_SPRITE_FRAME 13   /* num: frame */
#define ABP_V3_E_AGE 14   /* num: FrameCount */
#define ABP_V3_E_KIND 15   /* cat:entity_kind: raw kind + 1: 1 other, 2 tear, 3 projectile, 4 laser, 5 bomb, 6 pickup, 7 npc, 8 knife, 9 familiar, 10 effect; 0 none */
#define ABP_V3_E_NPC_FLAGS 16   /* bits8: 1 IsEnemy, 2 IsVulnerableEnemy, 4 IsBoss, 8 CanShutDoors */
#define ABP_V3_E_ANIM 17   /* num: short animation list index */
#define ABP_V3_E_FLIP_X 18   /* num: 0/1 */
#define ABP_V3_E_CHAMPION 19   /* cat:champion: ChampionColorIdx + 2 */
#define ABP_V3_E_BOSS_HP 20   /* num: visible boss bar fraction */
#define ABP_V3_E_HEIGHT 21   /* num: Height */
#define ABP_V3_E_FALL 22   /* num: FallingSpeed */
#define ABP_V3_E_SCALE 23   /* num: Scale */
#define ABP_V3_E_L_COS 24   /* num: laser direction cos */
#define ABP_V3_E_L_SIN 25   /* num: laser direction sin */
#define ABP_V3_E_L_LEN 26   /* num: laser length px */
#define ABP_V3_E_L_EX 27   /* num: laser end x, canvas-frame px */
#define ABP_V3_E_L_EY 28   /* num: laser end y, canvas-frame px */
#define ABP_V3_E_L_RADIUS 29   /* num: laser radius px */
#define ABP_V3_E_L_CIRCLE 30   /* num: 0/1 */
#define ABP_V3_E_PRICE 31   /* cat:price: Price raw: coins > 0, devil deal < 0 (price_code) */
#define ABP_V3_E_IDENTITY_KNOWN 32   /* known: type / variant / subtype readable */
#define ABP_V3_E_FLAGS_KNOWN 33   /* bits8: 1 tear namespace, 2 projectile, 4 entity flags, 8 anim_id */
#define ABP_V3_E_TEAR_W_FIRST 34
#define ABP_V3_E_TEAR_W_N 8
#define ABP_V3_E_PROJ_W_FIRST 42
#define ABP_V3_E_PROJ_W_N 4
#define ABP_V3_E_EFLAG_W_FIRST 46
#define ABP_V3_E_EFLAG_W_N 4
#define ABP_V3_E_ANIM_ID 50   /* anim: hash(anm2 file, animation) mod 4095 + 1, 0 unknown */
#define ABP_V3_N_OWNER 0   /* num: body_index */
#define ABP_V3_N_ID 1   /* item:collectible: CollectibleType */
#define ABP_V3_N_COUNT 2   /* num: GetCollectibleNum */
#define ABP_V3_N_ID_KNOWN 3   /* known:  */
#define ABP_V3_N_DISPLAY_ORDER 4   /* num: HUD order */
#define ABP_V3_N_DISPLAY_ORDER_KNOWN 5   /* known:  */
#define ABP_V3_S_OWNER 0   /* num: body_index */
#define ABP_V3_S_FAMILY 1   /* cat:slot_family: 1 active, 2 trinket, 3 pill, 4 card, 5 poop spell, 6 crafting bag item, 7 crafting output */
#define ABP_V3_S_SLOT 2   /* num: active slot / pocket index / poop queue position */
#define ABP_V3_S_ID 3   /* item:by_family: id in the family namespace (trinket & 0x7fff; pill effect + 1 if identified) */
#define ABP_V3_S_OCCUPIED 4   /* num: 0/1 */
#define ABP_V3_S_SELECTED 5   /* num: 0/1 what the button uses now */
#define ABP_V3_S_CHARGE 6   /* num: active charge */
#define ABP_V3_S_MAX_CHARGE 7   /* num: MaxCharges */
#define ABP_V3_S_ID_KNOWN 8   /* known:  */
#define ABP_V3_S_SELECTED_KNOWN 9   /* known:  */
#define ABP_V3_S_CHARGE_KNOWN 10   /* known:  */
#define ABP_V3_S_PILL_COLOUR 11   /* item:pill_colour: PillColor & 0x7ff */
#define ABP_V3_S_BATTERY 12   /* num: GetBatteryCharge */
#define ABP_V3_S_GOLDEN 13   /* num: 0/1 trinket 0x8000 / PILL_GOLD */
#define ABP_V3_S_GIANT 14   /* num: 0/1 pill 0x800 */
#define ABP_V3_S_DISPLAY_ORDER 15   /* num: pocket order */
#define ABP_V3_S_DISPLAY_ORDER_KNOWN 16   /* known:  */
#define ABP_V3_S_CHARGE_TYPE 17   /* cat:charge_type: ItemConfig ChargeType + 1 */
#define ABP_V3_S_SUB_CHARGE 18   /* num: GetActiveSubCharge */
#define ABP_V3_S_SUB_CHARGE_KNOWN 19   /* known:  */

/* ---- F1: embedding tables and namespaces */
#define ABP_V3_IDENTITY_ROWS 65536
#define ABP_V3_IDENTITY_UNKNOWN 65535
#define ABP_V3_ITEM_ROWS 8192
#define ABP_V3_ITEM_UNKNOWN 8191
#define ABP_V3_CAT_ROWS 1024
#define ABP_V3_ANIM_ROWS 4096
#define ABP_V3_ITEM_NS_COLLECTIBLE_BASE 0
#define ABP_V3_ITEM_NS_COLLECTIBLE_SIZE 2048
#define ABP_V3_ITEM_NS_TRINKET_BASE 2048
#define ABP_V3_ITEM_NS_TRINKET_SIZE 512
#define ABP_V3_ITEM_NS_CARD_BASE 2560
#define ABP_V3_ITEM_NS_CARD_SIZE 256
#define ABP_V3_ITEM_NS_PILL_EFFECT_BASE 2816
#define ABP_V3_ITEM_NS_PILL_EFFECT_SIZE 128
#define ABP_V3_ITEM_NS_PILL_COLOUR_BASE 2944
#define ABP_V3_ITEM_NS_PILL_COLOUR_SIZE 64
#define ABP_V3_ITEM_NS_POOP_SPELL_BASE 3008
#define ABP_V3_ITEM_NS_POOP_SPELL_SIZE 64
#define ABP_V3_ITEM_NS_CRAFTING_BASE 3072
#define ABP_V3_ITEM_NS_CRAFTING_SIZE 128
#define ABP_V3_CAT_NS_PTYPE_BASE 0
#define ABP_V3_CAT_NS_PTYPE_SIZE 64
#define ABP_V3_CAT_NS_BODY_ROLE_BASE 64
#define ABP_V3_CAT_NS_BODY_ROLE_SIZE 16
#define ABP_V3_CAT_NS_CONTROLLER_BASE 80
#define ABP_V3_CAT_NS_CONTROLLER_SIZE 16
#define ABP_V3_CAT_NS_ANIMATION_BASE 96
#define ABP_V3_CAT_NS_ANIMATION_SIZE 32
#define ABP_V3_CAT_NS_STAGE_BASE 128
#define ABP_V3_CAT_NS_STAGE_SIZE 32
#define ABP_V3_CAT_NS_STAGE_TYPE_BASE 160
#define ABP_V3_CAT_NS_STAGE_TYPE_SIZE 16
#define ABP_V3_CAT_NS_ROOM_TYPE_BASE 176
#define ABP_V3_CAT_NS_ROOM_TYPE_SIZE 64
#define ABP_V3_CAT_NS_DIFFICULTY_BASE 240
#define ABP_V3_CAT_NS_DIFFICULTY_SIZE 16
#define ABP_V3_CAT_NS_GAME_VERSION_BASE 256
#define ABP_V3_CAT_NS_GAME_VERSION_SIZE 16
#define ABP_V3_CAT_NS_CONTROL_SCHEME_BASE 272
#define ABP_V3_CAT_NS_CONTROL_SCHEME_SIZE 16
#define ABP_V3_CAT_NS_ENTITY_KIND_BASE 288
#define ABP_V3_CAT_NS_ENTITY_KIND_SIZE 16
#define ABP_V3_CAT_NS_CHAMPION_BASE 304
#define ABP_V3_CAT_NS_CHAMPION_SIZE 64
#define ABP_V3_CAT_NS_SLOT_FAMILY_BASE 368
#define ABP_V3_CAT_NS_SLOT_FAMILY_SIZE 16
#define ABP_V3_CAT_NS_CHARGE_TYPE_BASE 384
#define ABP_V3_CAT_NS_CHARGE_TYPE_SIZE 16
#define ABP_V3_CAT_NS_PRICE_BASE 400
#define ABP_V3_CAT_NS_PRICE_SIZE 128
#define ABP_V3_CAT_NS_DIRECTION_BASE 528
#define ABP_V3_CAT_NS_DIRECTION_SIZE 8
#define ABP_V3_GAME_VERSION_ABPLUS 1
#define ABP_V3_GAME_VERSION_REP 2
#define ABP_V3_GAME_VERSION_REP_PLUS 3
#define ABP_V3_BODY_ROLE_MAIN 1
#define ABP_V3_BODY_ROLE_TWIN 2
#define ABP_V3_BODY_ROLE_SUB 3
#define ABP_V3_BODY_ROLE_COOP_BABY 4
#define ABP_V3_BODY_ROLE_COOP_GHOST 5
#define ABP_V3_SLOT_FAMILY_ACTIVE 1
#define ABP_V3_SLOT_FAMILY_TRINKET 2
#define ABP_V3_SLOT_FAMILY_PILL 3
#define ABP_V3_SLOT_FAMILY_CARD 4
#define ABP_V3_SLOT_FAMILY_POOP_SPELL 5
#define ABP_V3_SLOT_FAMILY_CRAFTING_ITEM 6
#define ABP_V3_SLOT_FAMILY_CRAFTING_OUTPUT 7
#define ABP_V3_ENTITY_KIND_OTHER 1
#define ABP_V3_ENTITY_KIND_TEAR 2
#define ABP_V3_ENTITY_KIND_PROJECTILE 3
#define ABP_V3_ENTITY_KIND_LASER 4
#define ABP_V3_ENTITY_KIND_BOMB 5
#define ABP_V3_ENTITY_KIND_PICKUP 6
#define ABP_V3_ENTITY_KIND_NPC 7
#define ABP_V3_ENTITY_KIND_KNIFE 8
#define ABP_V3_ENTITY_KIND_FAMILIAR 9
#define ABP_V3_ENTITY_KIND_EFFECT 10

/* ---- F1: flags (16-bit words) */
#define ABP_V3_FLAG_WORD_BITS 16
#define ABP_V3_TEAR_WORDS 8
#define ABP_V3_PROJ_WORDS 4
#define ABP_V3_EFLAG_WORDS 4
#define ABP_V3_PROJ_VISIBLE_MASK 0xfffffffcffffffffULL
#define ABP_V3_ENTITY_VISIBLE_MASK 0x075e000421001fe0ULL
#define ABP_V3_TEAR_AB_BITS 61
/* AB+ TearFlags bit b -> canonical (Rep TEARFLAG) bit */
static const unsigned char abp_v3_tear_ab_to_canon[ABP_V3_TEAR_AB_BITS] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 35, 30, 31, 32, 36, 37, 38, 39, 40, 41, 42, 43, 44, 33, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 127};

/* ---- F2: actions */
#define ABP_V3_N_HEADS 6
#define ABP_V3_N_LOGITS 22
#define ABP_V3_CRN_COLS 22
#define ABP_V3_N_ACTION_CODES 720
static const int abp_v3_head_sizes[ABP_V3_N_HEADS] = {9, 5, 2, 2, 2, 2};
static const int abp_v3_action_code_mul[ABP_V3_N_HEADS] = {1, 9, 45, 90, 180, 360};
#define ABP_V3_HEAD_MOVE 0
#define ABP_V3_HEAD_SHOOT 1
#define ABP_V3_HEAD_BOMB 2
#define ABP_V3_HEAD_ITEM 3
#define ABP_V3_HEAD_PILL 4
#define ABP_V3_HEAD_DROP 5
#define ABP_V3_BUTTON_ABP_LEFT 0
#define ABP_V3_BUTTON_ABP_RIGHT 1
#define ABP_V3_BUTTON_ABP_UP 2
#define ABP_V3_BUTTON_ABP_DOWN 3
#define ABP_V3_BUTTON_ABP_SHOOTLEFT 4
#define ABP_V3_BUTTON_ABP_SHOOTRIGHT 5
#define ABP_V3_BUTTON_ABP_SHOOTUP 6
#define ABP_V3_BUTTON_ABP_SHOOTDOWN 7
#define ABP_V3_BUTTON_ABP_BOMB 8
#define ABP_V3_BUTTON_ABP_ITEM 9
#define ABP_V3_BUTTON_ABP_PILLCARD 10
#define ABP_V3_BUTTON_ABP_DROP 11
#define ABP_V3_STEP_LINE_FIELDS 7   /* S rep move shoot bomb item pill drop */

/* ---- F4: records */
#define ABP_V3_ACTION_F 6
#define ABP_V3_V2_META 31
#define ABP_V3_TEACH_META 19
#define ABP_V3_V2_PEND0 0
#define ABP_V3_V2_PEND1 1
#define ABP_V3_V2_PEND2 2
#define ABP_V3_V2_PEND3 3
#define ABP_V3_V2_PEND4 4
#define ABP_V3_V2_PEND5 5
#define ABP_V3_V2_ACT0 6
#define ABP_V3_V2_ACT1 7
#define ABP_V3_V2_ACT2 8
#define ABP_V3_V2_ACT3 9
#define ABP_V3_V2_ACT4 10
#define ABP_V3_V2_ACT5 11
#define ABP_V3_V2_WEIGHT 12
#define ABP_V3_V2_RET 13
#define ABP_V3_V2_GAIN 14
#define ABP_V3_V2_SPREAD 15
#define ABP_V3_V2_TAKEN 16
#define ABP_V3_V2_BEST 17
#define ABP_V3_V2_J 18
#define ABP_V3_V2_N 19
#define ABP_V3_V2_DEPTH 20
#define ABP_V3_V2_HOLD 21
#define ABP_V3_V2_INTENT 22
#define ABP_V3_V2_KIND 23
#define ABP_V3_V2_POINT 24
#define ABP_V3_V2_WORKER 25
#define ABP_V3_V2_VERSION 26
#define ABP_V3_V2_VALUE 27
#define ABP_V3_V2_LOGP 28
#define ABP_V3_V2_REP 29
#define ABP_V3_V2_TRIG 30
#define ABP_V3_TEACH_PEND0 0
#define ABP_V3_TEACH_PEND1 1
#define ABP_V3_TEACH_PEND2 2
#define ABP_V3_TEACH_PEND3 3
#define ABP_V3_TEACH_PEND4 4
#define ABP_V3_TEACH_PEND5 5
#define ABP_V3_TEACH_DANGER0 6
#define ABP_V3_TEACH_DANGER1 7
#define ABP_V3_TEACH_DANGER2 8
#define ABP_V3_TEACH_DANGER3 9
#define ABP_V3_TEACH_DANGER4 10
#define ABP_V3_TEACH_DANGER5 11
#define ABP_V3_TEACH_DANGER6 12
#define ABP_V3_TEACH_DANGER7 13
#define ABP_V3_TEACH_DANGER8 14
#define ABP_V3_TEACH_MOVE 15
#define ABP_V3_TEACH_DEPTH 16
#define ABP_V3_TEACH_SAFE 17
#define ABP_V3_TEACH_PAD 18

/* ---- the map cells of a RoomShape (schema_v3.MAP_SHAPE_CELLS: offsets from GridIndex, -1 padding;
 * another shape: cell 0 only) */
#define ABP_V3_MAP_SHAPES 13
static const signed char ABP_V3_MAP_SHAPE_CELLS[ABP_V3_MAP_SHAPES][4] = {{-1, -1, -1, -1}, {0, -1, -1, -1}, {0, -1, -1, -1}, {0, -1, -1, -1}, {0, 13, -1, -1}, {0, 13, -1, -1}, {0, 1, -1, -1}, {0, 1, -1, -1}, {0, 1, 13, 14}, {1, 13, 14, -1}, {0, 13, 14, -1}, {0, 1, 14, -1}, {0, 1, 13, -1}};

/* ---- engine argument ranges, AB+ (schema_v3.ABP_RANGES; the producers loop only inside them) */
#define ABP_V3_ABP_WEAPON_TYPE_MAX 10
#define ABP_V3_ABP_HEART_SLOTS 24
#define ABP_V3_ABP_DOOR_SLOTS 8
#define ABP_V3_ABP_COLLECTIBLES 553
#define ABP_V3_ABP_PILLS 14
#define ABP_V3_ABP_POCKET_SLOTS 2
#define ABP_V3_ABP_TRINKET_SLOTS 2
#define ABP_V3_ABP_GRID_CELLS 448

/* ---- decorative effects never sent (schema_v3.DECORATIVE_EFFECTS; dropped only while CollisionDamage is 0) */
#define ABP_V3_DECORATIVE_N 48
static const int ABP_V3_DECORATIVE[ABP_V3_DECORATIVE_N] = {2, 3, 4, 5, 7, 11, 12, 13, 14, 15, 16, 17, 18, 21, 27, 33, 35, 38, 41, 43, 50, 58, 62, 63, 64, 66, 68, 69, 70, 75, 77, 79, 80, 85, 86, 87, 88, 95, 98, 99, 114, 130, 131, 132, 133, 135, 140, 145};

#endif
