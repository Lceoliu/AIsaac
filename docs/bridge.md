# Bridge protocol

The bridge is the part of the environment that runs inside the game. `abplus_gym/mod/abp_bridge.lua` (version
`abp-0.2.8`) uses the game's Lua API: it serves a line protocol over TCP, applies the agent's buttons and sends
observations.

The Python side:

| Module | Role |
|---|---|
| `env.py` | `IsaacBridgeEnv`, the protocol client |
| `training.py` | `IsaacTrainingEnv`, the client with the initial observation |
| `abplus.py` | `AbplusTrainingEnv`: version check, binary observations, the `lua` command, the episode resets |
| `abplus_obs.py` | the binary observation decoder |

The protocol is the IsaacRLBridge 0.2.0 line protocol with observation schema `combat_schema = 3`, plus the
commands `lua`, `format` and `profile`.

## Loading and configuration

The bridge is not installed as a mod: each instance's mods path is blocked on purpose, so the Workshop sync
cannot copy subscribed mods in. Instead:

- `engine/setup_runtime.sh` appends a hook to the runtime copy's `resources/scripts/main.lua`. When the game is
  started with `--luadebug`, the hook runs `dofile(ABP_LUA)`.
- `abplus.launch_abplus` sets `ABP_LUA` to the bridge shipped with the package (`abplus.BRIDGE_LUA`) and starts
  the game with `--luadebug --set-stage=1 --set-stage-type=0` (Basement I).
- `--luadebug` is also what lets the bridge load the LuaSocket library that ships with the game.

| Variable | Default | Meaning |
|---|---|---|
| `ISAAC_RL_PORT` | 27015 | TCP port on 127.0.0.1 (`launch_abplus` passes the instance's port) |
| `ISAAC_RL_PRIVILEGED` | off | `1` adds the privileged `info` block to every JSON observation (`launch_abplus` sets 0) |
| `ISAAC_RL_ENGINE_VEL` | off | `1` adds engine velocities (`vel`) to the player and entity records (`launch_abplus` sets 0) |
| `ISAAC_RL_BLOCK_LETHAL` | on | `0` disables the interception of lethal hits |

**The server** listens on 127.0.0.1 only and serves one client at a time. It binds lazily, on the first
`MC_POST_UPDATE`, because `main.lua` can also run in a Lua state that the game discards during start-up. A client
therefore retries connecting until the game has run its first logic frame; `IsaacBridgeEnv` waits up to 600 s.
Without a client, the game runs normally, and the bridge only keeps its counters.

## Lockstep

The bridge answers inside `MC_POST_UPDATE`, and the game is blocked while the bridge waits for the next command.

- A `step` with `repeat: k` holds the requested buttons for exactly k logic frames (30 per game second) and then
  sends the observation. The environment uses k = 2 and checks that `logic_frames` advanced by exactly that much.
- After `step` or `reset`, the game runs until the next observation.
- All other commands are answered at once, and the game stays blocked.

**Buttons.** Each move maps to one or two direction buttons, each shot to one shoot button. The bridge overrides
the player's input through `MC_INPUT_ACTION`. A button counts as *triggered* only on the first frame after it goes
from released to pressed. Keeping `bomb` at 1 over consecutive steps is therefore one continuous press, not one
press per step.

## Messages

One JSON object per line.

**Game → client**

| Message | When |
|---|---|
| `{"type":"hello","version":"abp-0.2.8","engine":"abplus-1.06","port":…,"privileged":…,"game_frame":…,"logic_frames":…}` | on connect |
| `{"type":"obs","event":"step"\|"reset"\|"query","seq":n,"obs":{…}}` | an observation in format 1 (JSON); with `ISAAC_RL_PRIVILEGED=1` it adds `"info"` |
| `B <bytes> <event> <seq>` + newline + `<bytes>` of payload | an observation in format 2 (binary) |
| `{"type":"ok","cmd":…}` | after `exec`, `lua` (with `"result"`), `format`, `control` and `profile` |
| `{"type":"info","info":{…}}` | after `info` |
| `{"type":"error","msg":…}` | bad JSON, an unknown command, a Lua error or a packing error; the client raises `BridgeError` |

**Client → game**

| Command | Effect | Reply |
|---|---|---|
| `{"cmd":"step","move":0-8,"shoot":0-4,"bomb":0\|1,"item":0\|1,"pill":0\|1,"drop":0\|1,"repeat":k}` | hold these buttons for k logic frames (default 4) | observation, event `step` |
| `{"cmd":"reset","commands":["goto s.boss.1010"],"settle":2,"wait_room":true}` | release all buttons, zero the counters, run the console commands, wait for `MC_POST_NEW_ROOM` (unless `wait_room` is false), then count down `settle` logic frames | observation, event `reset` |
| `{"cmd":"exec","command":"..."}` | run one console command | `ok` |
| `{"cmd":"lua","code":"..."}` | load and run a Lua chunk (protected); its return value comes back as a string | `ok` with `result`, or `error` |
| `{"cmd":"obs"}` | send the current observation again, without advancing | observation, event `query` |
| `{"cmd":"info"}` | the privileged state | `info` |
| `{"cmd":"format","version":1\|2,"validate":bool}` | switch the observation format (every new client starts at 1). `validate` sends the JSON observation before each binary one | `ok` with `version`, `validate` |
| `{"cmd":"profile","n":k}` | time every observation component k times, in CPU milliseconds | `ok` with `ms`, `entities`, `bytes` |
| `{"cmd":"control","enabled":bool}` | `false` stops overriding the input (keyboard play) | `ok` |
| `{"cmd":"close"}` | disconnect | – |

**Session.** Connect, receive `hello`, then an observation with event `step`; then send commands.
`IsaacTrainingEnv.connect` consumes both, and `AbplusTrainingEnv.connect` then checks the version and requests
format 2 when `binary_obs` is set.

The episode resets are built from these commands ([environment.md](environment.md#reset)): console `restart 0`,
`goto d.<variant>` and `goto s.boss.<variant>` through `reset`, and the setup chunks through `lua`.

## Observation

A JSON observation has these top-level keys; the binary format decodes to the same dict.

| Key | Content |
|---|---|
| `combat_schema` | 3 |
| `engine` | `"abplus-1.06"` |
| `logic_frames` | `MC_POST_UPDATE` calls since the bridge loaded (never reset) |
| `game_frame`, `paused` | the game's frame count and pause state |
| `events` | counters since the last `reset`: `damage` (hits on the player, including a cancelled lethal hit), `tears` (`MC_POST_FIRE_TEAR`), `npc_deaths` (`MC_POST_NPC_DEATH`), `clears` (`MC_PRE_SPAWN_CLEAN_AWARD`) |
| `players` | one record per player |
| `entities` | the visible entities; the player and effects outside a fixed whitelist are left out |
| `room` | `type`, `shape`, `gw`, `gh`, `top_left`, `bottom_right`, `clear`, `alive`, `frame`, `stage`, `stage_type`, `curses`, `room_idx`, and when known `variant`, `subtype`, `name` |
| `grid` | `[index, type, variant, state, collision_class, x, y]` for every grid entity except empty cells and decorations |
| `doors` | `slot`, `open`, `locked`, `pos`, `target_type` |
| `terrain` | `width`, `height`, `cells`: `[index, x, y, collision, inside, walkable, pit, hazard, solid, destructible]` per cell |
| `combat` | the combat block, below |

**Player record.** `id`, `pos`, `size`, `hearts`, `max_hearts`, `soul`, `black`, `bone`, `eternal`, `golden`,
`lives`, `coins`, `bombs`, `keys`, `damage`, `fire_delay_max`, `shot_speed`, `range`, `speed`, `luck`,
`can_fly`, `active`, `active_charge`, `active_ready`, `invulnerable` (damage cooldown > 0), `controls`,
`head_dir`, `fire_dir`, `move_dir`, `aframe`, `flip`, `dead`, `ptype`.

**Entity record.**

- Always: `id`, `type`, `variant`, `subtype`, `pos`, `size`, `size_multi`, `coll`, `gcoll`, `cdmg`, `aframe`,
  `flip`, `age` (frame count), and `anim` when an animation name was matched.
- Tears: `height`, `fall`, `scale`.
- Projectiles: `projectile`, `height`, `fall`, `scale`.
- Lasers: `laser` with `circle`, `radius`, `angle`, `length`, `width`, `end` and the polyline `samples`.
- Bombs: `bomb`. Pickups: `pickup`.
- NPCs: `enemy`, `vulnerable`, `boss`, `champion` (colour index), `boss_hp` (a boss's HP fraction), `lineage`
  and `blocking`.

**Privileged information.** The `info` command, and every JSON observation when `ISAAC_RL_PRIVILEGED=1`, carries
state that must never reach the actor:

- per NPC: HP, AI state and timers, and velocity;
- per player: the fire delay, damage cooldown and total damage taken;
- the run's start seed, and the room's spawn seed and clear count.

### Combat block

Settled every logic frame, from the game's own counters. In the binary format all 17 numeric fields are doubles.

| Field | Since | Meaning |
|---|---|---|
| `player_damage_events` | base protocol | frames in which the player's `GetTotalDamageTaken()` rose, plus a cancelled lethal hit |
| `player_damage` | base protocol | the sum of those rises in half hearts, plus the lethal hit's amount |
| `enemy_damage_events` | base protocol | HP drops of enemies with maximum HP > 0, per NPC and frame |
| `enemy_damage`, `enemy_damage_fraction` | base protocol | their HP lost, absolute and as fractions of each NPC's maximum |
| `blocking_hp` | abp-0.2.1 | the summed HP of the living NPCs that keep the doors shut (`Entity:CanShutDoors`, the engine's clear condition); a current value |
| `blocking_points` | abp-0.2.1 | their daily-run kill points, ⌈5 · MaxHP^0.2⌉ each; a current value |
| `blocking_count` | abp-0.2.2 | their number |
| `lineage_damage`, `lineage_kills` | abp-0.2.3 | HP lost by roster-lineage NPCs (each up to its budget) and their deaths ([rewards.md](rewards.md#roster-lineage)) |
| `lineage_count`, `lineage_hp` | abp-0.2.3 | the living lineage NPCs and their HP |
| `tear_hits` | abp-0.2.4 | player tears that damaged a living, vulnerable lineage NPC, once per tear |
| `blocked_hits` | abp-0.2.4 | hits on an invincible player that were cancelled |
| `tear_misses` | abp-0.2.5 | player tears that were gone without having damaged a lineage NPC |
| `miss_streak` | abp-0.2.5 | misses since the last tear hit |
| `miss_units` | abp-0.2.5 | at every miss, + the streak, capped at the miss cap from abp-0.2.6 on; a price per miss that grows linearly with the streak is c · Δ`miss_units` |
| `credits` | abp-0.2.7 | `[[fire_frame, damage, kills, miss_units], ...]` charged since the previous step observation, sorted by frame |

**Credits** (abp-0.2.7). Every tear the player fires records its fire frame: `logic_frames + 1` at
`MC_POST_FIRE_TEAR`, because `MC_POST_UPDATE`, which counts the logic frames, runs after the entities' update.

- **Damage:** a lineage NPC's HP loss goes to the tears that hit it, oldest first, each up to its damage. A hit
  whose HP loss has not shown up after 4 frames is dropped.
- **Kills:** a lineage death goes to the tear that hit it last, if that was at most 6 frames before.
- **Misses:** a miss goes to the missing tear.
- **Anything else** goes to the current frame.

A step observation hands the list over and clears it. The cumulative counters are unchanged.

## Binary observations (format 2)

Since abp-0.2.0, `{"cmd":"format","version":2}` switches the observations of the connection to a binary
payload packed with Lua 5.3's `string.pack`. `AbplusTrainingEnv` requests it when `binary_obs` is set. Training
and evaluation do so by default; `--json-obs` keeps JSON.

**Framing.** The line `B <bytes> <event> <seq>` is followed by `<bytes>` of payload. All other messages stay JSON
lines. The payload is little-endian, in this order:

| Section | Layout |
|---|---|
| header | u32 magic `0x32504241` ("ABP2"), u32 `logic_frames`, u32 `game_frame`, u8 `paused`, 4 × i64 `events` (damage, tears, npc_deaths, clears) |
| combat | 17 doubles, in the order of the table above (without `credits`) |
| credits | u16 count, then per record i64 fire frame and doubles damage, kills, miss units |
| room | i64 type, shape, gw, gh; 4 doubles top-left and bottom-right; u8 clear; i64 alive, frame, stage, stage_type, curses, room_idx |
| room data | u8 present; if 1: i64 variant, i64 subtype, name (u16 length + bytes) |
| doors | u8 count; per door u8 slot, open, locked; doubles x, y; i64 target type |
| terrain | u32 version, u8 present; if present, the terrain and grid as JSON (each u32 length + bytes) |
| players | u8 count; per player its record (i64 integers, doubles, u8 booleans), then u8 velocity flag (+ 2 doubles) |
| entities | u16 count; per entity i64 id, type, variant, subtype; doubles x, y, size, size multipliers; i64 collision classes; double contact damage; u8 has-animation and the name (u8 length + bytes); i64 frame, u8 flip, i64 age, u8 kind; u8 velocity flag (+ 2 doubles); then the kind's fields |

Kinds and their fields:

| Kind | Fields |
|---|---|
| 1 tear, 2 projectile | height, fall, scale (doubles) |
| 3 laser | u8 circle; doubles radius, angle, length, width, end x, end y; i64 n and n sample points (2 doubles each) |
| 4 bomb, 5 pickup, 0 other | – |
| 6 NPC | u8 enemy, vulnerable, boss; i64 champion; u8 has-HP, double HP fraction; u8 lineage, blocking |

**Decoding** (`abplus_obs.ObsDecoder`, one per connection).

- It produces the same dict as `json.loads` of the format-1 message: the same keys, the same key presence
  (`anim` only when matched, `boss_hp` only for bosses) and the same values. Every consumer therefore runs
  unchanged.
- It checks the magic and rejects trailing bytes.
- Integers travel as int64, because the engine reports some unsigned values (a player's `Index` is `0xFFFFFFFF`
  right after a restart). Doubles are exact where JSON printed `%.14g`.

**When the terrain and grid are sent.** They are static within a room, so a payload includes them only:

- in observations whose event is not `step` (`reset` and `query`);
- in the first observation after a `reset`, `exec`, `lua` or `format` command, a new connection or a room change
  (`MC_POST_NEW_ROOM`);
- when the terrain signature changes: the player's flight or size, or the grid collision class of any cell (for
  example a destroyed rock).

Every resend increments the terrain version. In between, the decoder reuses its cached terrain and grid, and
`VisibleHistory` reuses its terrain channels. A version that arrives without its block is an error.

**Hazards.** The resent terrain carries only the static hazards (spikes). The decoder adds the dynamic part as
the Lua code computes it: the cells within size + 28.3 px of a visible, whitelisted effect with contact damage,
with the distance in float32 like the engine's `Vector.Distance`.

**Validation.** With `validate: true`, the bridge sends each observation twice: the JSON message first, then
the binary frame of the same state with the same `seq`. An `AbplusTrainingEnv` with `binary_obs` and
`validate_obs` set requests this, compares every pair (`abplus_obs.compare`) and counts mismatches in its
`validation` dict.

**Why.** Resending the static terrain and encoding JSON in pure Lua made up about 75% of the per-step
observation cost, while reading the fields is cheap: 0.01–0.15 ms per step for the entity fields. `string.pack`
costs about 0.26 µs per record. Reading the engine's memory natively would save little and would depend on
structure offsets, so the bridge does not do it.

## Version history

| Version | Adds |
|---|---|
| abp-0.2.0 | the protocol on AB+, with the commands `lua`, `format` (binary observations, format 2) and `profile` |
| abp-0.2.1 | `combat.blocking_hp`, `combat.blocking_points` |
| abp-0.2.2 | `combat.blocking_count` |
| abp-0.2.3 | the roster lineage: `AbpRosterMark(mode)` with modes 0–2; `combat.lineage_damage`, `lineage_kills`, `lineage_count`, `lineage_hp`; the NPC flags `lineage` and `blocking` |
| abp-0.2.4 | `AbpSetInvincible(on)`; `combat.tear_hits`, `combat.blocked_hits` |
| abp-0.2.5 | lineage mode 3; `combat.tear_misses`, `miss_units`, `miss_streak` |
| abp-0.2.6 | `AbpSetMissCap(k)` |
| abp-0.2.7 | `combat.credits` (credit at the firing step) |
| abp-0.2.8 | a lineage NPC that dies and lives on as the same entity (a Gaper's Gusher or Pacer) joins the lineage again |

Each version after abp-0.2.0 only adds combat fields, NPC flags and setup functions (abp-0.2.8 changes the
lineage rule only). **The client requires the
exact version:** `AbplusTrainingEnv.connect` compares `hello.version` with `abplus.BRIDGE_VERSION` (`abp-0.2.8`)
and refuses any other, because the binary layout and the rewards depend on it. `scripts/train.py` also records a
hash of `mod/abp_bridge.lua` in `config.json`.

## Setup functions

The bridge defines global Lua functions for the episode's setup chunk. `reset` turns invincibility and the miss
cap off again, and zeroes all counters.

| Function | Effect |
|---|---|
| `AbpRosterMark(mode)` | starts the lineage: the living door-blocking NPCs become the roster, with the successor `mode` 0–3. It resets the lineage and tear accounting (hits, misses, credits) and returns the roster size |
| `AbpSetInvincible(on)` | while on and a client is connected, every hit on the player is cancelled in `MC_ENTITY_TAKE_DMG` and counted in `blocked_hits` |
| `AbpSetMissCap(k)` | with k > 0, a miss adds min(streak, k) to `miss_units` (0: no cap). `miss_streak` itself is not capped |
| `AbpLineageStats` | a table of diagnostics for the successor rule, readable through `lua` |

## AB+ specifics

- **Animations.** `Sprite:GetAnimation` does not exist in AB+. The bridge finds the current animation with
  `IsPlaying`/`IsFinished` over the animation names of Monstro (type 20) and bombs (type 4), the only kinds whose
  animation reaches the policy. Other kinds report no `anim`.
- **Range.** `EntityPlayer.TearRange` does not exist. `range` is reported in Repentance-equivalent units,
  260 × `TearHeight` / −23.75: exact for base Isaac, proportional otherwise.
- **No rewind.** A dead player cannot be restored. While a client is connected, the bridge cancels a hit that
  would kill the player in `MC_ENTITY_TAKE_DMG`. A hit is lethal when the player has no extra life and the damage
  is at least red + soul + eternal half hearts + 2 × bone hearts. The cancelled hit counts as the final damage
  event, with its amount, and the player is reported as `dead`. The episode ends at the same lethal hit, and the
  next reset starts from a living player. The hearts of that last frame are not reduced, so count damage with
  `combat.player_damage`. `ISAAC_RL_BLOCK_LETHAL=0` disables this.
- **Console.** The console has `restart` but neither a Lua command nor rewind; the `lua` command fills the gap.
- **Damage sources.** Reading `EntityRef.Type` or `SpawnerType` aborts AB+ (a LuaBridge assertion), so the bridge
  reads a damage source through `source.Entity`. Player tears have no `SpawnerEntity`; in the rooms used here,
  only the player fires tears.
- **Death spawns.** AB+ leaves the `SpawnerEntity` of the NPCs a death leaves behind unset. Lineage successors are
  therefore matched by frame and place (60 px).
- **Deaths that morph.** A Gaper that loses its head fires the NPC death callback and then lives on as the same
  entity (same `Index` and `InitSeed`), now a Gusher or Pacer. Up to abp-0.2.7 its lineage entry was closed at
  that death and never reopened, so hits on it earned nothing and tears on it counted as misses; from abp-0.2.8 it
  joins again in the frame after its death, with its HP then as the budget.
