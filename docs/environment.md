# Environment

This page describes what the agent plays: the episode, the task kinds, how a reset builds and reproduces a room,
the observation, the actions and the Gymnasium interface. Related pages:

- [bridge.md](bridge.md): the in-game bridge and its protocol;
- [rewards.md](rewards.md): the reward profiles;
- [training.md](training.md): the PPO baseline;
- [engine/README.md](../engine/README.md): installation, `abp_turbo` and the render modes.

## Episodes

An episode is one fight in one room of the unmodified engine. At every reset the player, Isaac (the base
character), gets a fixed template:

- no collectibles, keys or coins, and no curses on the level;
- 6 red half hearts (fewer with the training start randomisation; any of 1–6 can be requested);
- 1 bomb, or a number drawn per seed (the hit-rate reward family starts without bombs);
- the shot is ready and there are no invulnerability frames.

The doors are closed and barred. The episode ends with one of these outcomes:

| Outcome | When |
|---|---|
| `win` | the room is clear: no NPC that keeps the doors shut is left, and the player is alive |
| `death` | the player takes a hit that would kill it. The bridge cancels that hit and reports the player as dead, because AB+ cannot rewind a death ([bridge.md](bridge.md#ab-specifics)) |
| `time_limit` | the deadline has passed: 120 game seconds by default, 180 for the hit-rate reward family |

Training adds two more outcomes; see [Episode outcomes](#episode-outcomes).

The agent decides every 2 logic frames. The game runs 30 logic frames per game second, so there are 15
decisions per game second. All game time in the logs is decisions × 2 / 30.

## Tasks

A tasks file (`--tasks-file`, JSON) lists the rooms and the weight of each task kind:

```json
{"weights": {"arena": 0.2, "normal": 0.45, "boss": 0.35},
 "normal": [0, 1, 3, 4],
 "boss": [1010, 1011, 1012],
 "target": null}
```

`abplus_tasks.TaskSampler.choose(seed)` draws the kind by weight, then an entrance door slot (0 left, 1 up,
2 right, 3 down) and a room of that kind, all from the episode seed alone. Training, evaluation and replays
therefore agree on the room of every seed. During training, Prioritized Level Replay can take over the room
choice ([training.md](training.md#prioritized-level-replay)).

| Kind | Room | Enemies |
|---|---|---|
| `arena` | one of the Monstro boss rooms 1010, 1012, 1037, 1038 | one plain (non-champion) Monstro at a generated position |
| `normal` | a Basement I normal room (`goto d.<variant>`) | the ones its layout spawns |
| `boss` | a boss room (`goto s.boss.<variant>`) | its own boss, champion roll included |

The observation encoder needs a 1×1 room (a 15 × 9 grid). Every room in the mixture files has this shape.

### Monstro arena

`abplus.sim_arena(seed)` is a fixed generator (xorshift32). It draws:

- the layout;
- the entrance, among the layout's doors whose entry point is clear;
- a Monstro position on a cell with 42 px of clearance, at least 200 px from the player.

The reset then cleans the room up:

- every entity except the player is removed;
- the special rocks of the room generator (tinted, bomb, alt and super-secret rocks) become plain rocks;
- only the entrance door exists;
- Monstro is spawned at the generated position.

The same seed always gives the same layout, entrance and positions.

### Normal and boss rooms

The room keeps the enemies its layout spawns. A boss room rolls its boss champion as the game does. Some rooms
cannot host the episode of a seed:

- the room accepts none of the four entrance slots;
- it is clear at the start, or after the first frame;
- a target arena finds no valid placement;
- a mortal player is hurt while a target arena settles.

Such a room is replaced by the next candidate from `TaskSampler.choose(seed, retry)`, which is deterministic
too. After 8 candidates the reset fails. The instance is not restarted for this.

### Room catalog

The room lists come from the running engine, not from room files. `tools/room_catalog.py` runs
`goto d.<id>` and `goto s.boss.<id>` over the id ranges and records what the engine loads. The files are in
`abplus_gym/catalog/`:

| File | Content |
|---|---|
| `abplus_basement1_rooms.json` | the probe. 1,022 normal rooms of Basement I (637 of them 1×1) and the 431 boss rooms of the special-room table (all floors), each with its shape, doors, spawned enemies and grid kinds |
| `abplus_basement1_boss_pool.json` | the boss rooms that 300 generated Basement I levels used: 82 rooms of 13 bosses, 77 of them 1×1 |
| `mixture_basement1.json` | the default training mixture. The arena (0.2); 495 normal rooms (0.45): 1×1, not clear at the start, at least one enemy other than a fireplace; 77 boss rooms (0.35): the 1×1 rooms of the boss pool |
| `mixture_normal_rooms.json` | the same 495 normal rooms only |
| `room_classes.json` | a scripted sweep of the 495 normal rooms with an invincible player and no bombs. Per room: whether standing at the entrance and shooting clears it (`turret`), whether walking to a firing position is needed (`needs_positioning`), how many starting enemies chase the player, and how much the room's spawners summon (`spawn_income`) |
| `mixture_positioning_rooms.json` | 202 normal rooms that need positioning or whose enemies do not chase. It is the union of the two classes (205 rooms) minus three rooms where farming the spawns pays more than clearing at a reachable hit rate under `combat-hitrate-miss`; `excluded` gives the reasons |
| `mixture_round1_monstro_horf.json` | a small mixture: the arena (0.25), the 13 Monstro boss rooms (0.25) and the 42 normal rooms with a Horf (0.5) |
| `mixture_target_*.json`, `eval_detour_seeds_tier4.json` | the target arenas and their test sets, below |

### Target arenas

When the tasks file has a `target`, every normal-room task becomes a target arena:

1. The room is entered as usual, and every entity except the player is removed.
2. The player and one target NPC are placed on cells chosen from the seed.
3. The target is spawned after the episode reseed, so the spawn replays. While it is a champion it is spawned
   again, at most 8 spawns in all; extra NPCs are handled the same way.
4. The game runs 6 more frames (`TARGET_SETTLE_FRAMES`) before the episode starts, because a spawned NPC is
   invisible for its first 4 frames.

The doors are barred and the room is set uncleared, so killing the target (and any extra NPCs) clears it.

| `target` key | Meaning |
|---|---|
| `type`, `variant` | the target NPC (`variant` defaults to 0) |
| `types` | a list of `{type, variant}`. One is drawn per episode, uniformly, from the seed (`abplus.target_kind`) |
| `min_cells` | minimum Chebyshev distance between the player's and the target's cell (default 3) |
| `obstacles` | keep the room's grid. Both go on walkable interior cells, and the player must be able to walk to a firing position (`abplus.target_cells_walkable`). Without it, any interior cells are used (`abplus.target_cells`), which suits rooms without grid entities |
| `detour_min` | px. The start's walking distance to a firing position must exceed the straight one by at least this much (default 0) |
| `trap_min` | px. Heading straight for the target from the start must run into a dead end at least this deep (default 0) |
| `attempts` | placement tries per seed before the room counts as unusable (default 64) |
| `arms` | a list of specs, each with a `weight`, its own `rooms` and the keys above. Each seed draws one arm (`abplus_tasks.target_arm`), then a room of that arm; a room retry keeps the arm. Training needs `--room-sampling mixture` |
| `extras` | `{counts, types, min_cells, attempts}`: extra NPCs, on the target or on an arm (`abplus.target_extras`). The number is drawn uniformly from `counts`, each type uniformly from `types`. Each one goes on a walkable interior cell at least `min_cells` from the player and 2 from every other NPC, from which a firing position can be walked to |

Placements with obstacles never put the player on spikes.

**Trap depth** (`abplus_geometry.trap_depth`):

1. From the start cell, step to the neighbouring walkable cell nearest to the target (straight line), until no
   neighbour is nearer.
2. If a firing band crosses the cell where this stops, the depth is 0.
3. Otherwise the depth is how much farther from the target the player must first go before it can reach a cell
   that a firing band crosses.

Firing bands and walking distances are defined in [rewards.md](rewards.md#firing-geometry).

| File | Rooms | Target | Placement |
|---|---|---|---|
| `mixture_target_horf.json` (tier 1) | the 63 1×1 normal rooms without grid entities | Horf (12.0) | interior cells, ≥ 3 apart |
| `mixture_target_tier2.json` | the same 63 | one of Horf, Clotty (15.0), Mulligan (16.0), Gusher (11.0) | as tier 1 |
| `mixture_target_tier3.json` | the same 63 | tier 2 plus Gaper (10.1; 10.0 is the Frowning Gaper) and Attack Fly (18.0) | as tier 1 |
| `mixture_target_tier4.json` | 428 1×1 normal rooms with obstacles (no pressure plates or trapdoors), layout kept | the six tier-3 types | `obstacles` |
| `mixture_target_tier5.json` | the 207 tier-4 rooms where at least 3% of random player/target pairs need a detour | Horf | `detour_min` 60, `attempts` 600 |
| `mixture_target_tier6.json` | three `arms`: tier 4 (weight 0.4, 428 rooms), detour (0.3, tier 5's setup), trap (0.3, 111 rooms, Horf, `trap_min` 30, `attempts` 1500) | per arm | per arm |
| `mixture_target_tier7.json` | tier 6's arms | tier 6, plus 1 or 2 extra NPCs of the six types | extras ≥ 3 cells from the player |
| `mixture_target_tier8.json` | tier 6's arms | tier 7 with 0, 1 or 2 extra NPCs | as tier 7 |
| `mixture_target_dodge.json` | tier 1's 63 rooms | 1–4 ranged NPCs: the target plus 0–3 extras, each Horf, Round Worm (244.0) or Pooter (14.0); meant for a mortal player | extras ≥ 3 cells from the player |
| `mixture_target_trap.json` | the 111 trap rooms | Horf, trap starts only | a test set; use the seeds `range:2147493000:24` |
| `eval_detour_seeds_tier4.json` | – | – | a seeds file: 12 tier-4 seeds whose Horf start needs a detour of ≥ 60 px |

The detour share of a room is the fraction of random player/target cell pairs whose walking distance to a firing
position is at least 60 px longer than the straight one. It was measured by a scan of the engine. With
`--room-sampling mixture` the room is drawn uniformly from the seed; with PLR (the training default) PLR draws it.
To evaluate a checkpoint of another tier on these test sets, pass the test's tasks file and `--target-from-tasks`
([training.md](training.md#manual-evaluation)).

## Reset

`reset(options={'arena_seed': seed})` calls `AbplusTrainingEnv.reset_monstro(seed)`. It builds the episode of
that seed in about 0.1 s of wall time:

1. **New run.** Reseed the global RNG, run `restart 0` and wait 2 frames. A new run recreates the player object:
   a `goto` alone would keep player state across episodes, such as which eye fires next and the player's RNG.
2. **Task.** Choose the task from the seed.
3. **Room.**
   - Set `Level.LeaveDoor`, so that the `goto` enters through the chosen entrance and creates only that door.
   - Reseed, run the `goto` and wait 8 frames (`GOTO_SETTLE_FRAMES`), because a room spawns its own boss 3–4
     frames after the goto.
   - The arena takes the next room seed while the room's own Monstro rolled a champion (at most 16 attempts).
   - A room task tries the next entrance slot while the room does not accept the slot (at most 4).
4. **Setup.** A Lua chunk sent with the bridge's `lua` command:
   - applies the player template and the task's changes (the arena clean-up; the Boss HP start fraction; the
     target arena);
   - closes and bars the doors;
   - reseeds the global RNG with the episode seed, before spawning Monstro or the target;
   - sets the per-episode bridge switches `AbpRosterMark`, `AbpSetInvincible` and `AbpSetMissCap`
     ([bridge.md](bridge.md#setup-functions)).
5. **Check.** The `goto` has already been checked for the room variant and the single entrance door, and the
   setup chunk reports that no curse is left.
   - The arena steps single frames (at most 90) until a plain Monstro at the generated position is the only
     visible enemy. Then the player template, Monstro's HP fraction and the rocks (cell for cell against the
     layout) are checked.
   - Rooms advance one frame (target arenas 6). The player template is checked, and the room must not be clear.

A failed check raises `BridgeError`. A content problem raises `RoomUnusable` and moves on to the next candidate
room.

**Why it is reproducible**

- The game seeds its global MT19937 only once, at start-up. Among other things, Monstro's AI and the render path
  draw from it.
- `abp_turbo` intercepts `getenv`. When game code (the bridge's `os.getenv`) asks for `ABP_RESEED:<n>`, it
  calls the game's own `init_genrand(n)` and returns `"1"`. The reset refuses to continue without that answer
  (`require_reseed`).
- The seeds of a new room (layout spawns, champion rolls, decorations) come from the global MT19937. The reseed
  before each `goto` therefore makes the room a function of the seed; `abplus.room_seed(seed, attempt)` derives
  the value per attempt.
- The reseed in the setup chunk makes the episode's own randomness (spawns, AI) a function of the seed.
- The bridge zeroes its counters at every `reset` command.

With the same seed and the same actions, the observations are identical frame by frame across instances and over
time, apart from entity ids and frame counters.

## Observation

`transformer_obs.VisibleHistory` turns the bridge's raw observations into a window of the last 64 frames (4.3
game seconds). The first `n` rows hold the last `n` frames, oldest first, and padding follows. `history_mask`
marks the rows in use. Every key below has this leading time axis.

| Key | Per frame | Content |
|---|---|---|
| `player` | 23 float32 | the player fields below |
| `player_anim` | 32 int32 | bytes of the player's animation name (always blank) |
| `active_kind` | 1 int32 | active item id (0: none) |
| `entities` | 256 × 31 float32 | one row per visible entity or laser segment, below |
| `entity_kind` | 256 × 3 int32 | type, variant, subtype |
| `entity_anim` | 256 × 32 int32 | bytes of the animation name (Monstro and bombs only) |
| `entity_mask` | 256 float32 | 1 for rows in use |
| `terrain` | 7 × 9 × 15 float32 | grid channels, below |
| `previous_action` | 4 or 18 float32 | the last action: (joint, bomb, item, 1), or with factored actions the one-hot of move 9 + shoot 5 + bomb 2 + item 2; zeros before the first action |
| `time` | float32 | game seconds since the episode's first frame |
| `history_mask` | float32 | 1 for frames that exist |

The policy only uses `time` for the temporal position encoding, relative to the oldest frame in the window, so it
has no absolute clock unless the profile adds `remaining_time`. Each profile adds optional keys:

| Key | Per frame | Profiles | Content |
|---|---|---|---|
| `remaining_time` | float32 | `combat-v1`–`v3` | max(0, 1 − time / 120) |
| `combat` | 2–4 float32 | `combat-v3` and later | room-state fields, below |
| `entity_flags` | 256 × 2 float32 | `combat-v5`, hit-rate family | per entity row: `lineage` (the NPC earns hit and kill rewards) and `blocking` (it keeps the doors shut) |
| `fire_distance` | float32 | same | distance to the nearest firing position / 40, at most 15 (600 px). It is the straight distance for `combat-v5` and `combat-hitrate`, and the walking distance for the other hit-rate profiles. Only the critic reads it as an input; the auxiliary head learns to predict it |
| `aim_label` | float32 | same | the shot that hits a target the player is aligned with: 1 up, 2 right, 3 down, 4 left, 0 none. It is a label for the auxiliary head, not a policy input |
| `approach` | 9 float32 | same | per move, 1 if a 10 px step that way shortens the distance. It is a label for diagnostics, not a policy input |

`abplus_worker.observation_options(profile)` gives the options of a profile:

| Profile | `remaining_time` | `combat` fields | Geometry | `previous_action` |
|---|---|---|---|---|
| `combat-v1`, `combat-v2` | yes | – | – | joint |
| `combat-v3` | yes | `blocking_count`, `engaged`, `blocking_fraction`, `since_hit` | – | joint |
| `combat-v4` | – | `blocking_count`, `blocking_fraction` | – | joint |
| `combat-v5` | – | `blocking_count`, `blocking_fraction` | straight distance | factored |
| `combat-hitrate` | – | `blocking_count`, `blocking_fraction`, `hit_rate` | straight distance | factored |
| `combat-hitrate-walk` | – | as `combat-hitrate` | walking distance | factored |
| `combat-hitrate-miss`, `-fire`, `-hurt` | – | as `combat-hitrate`, plus `miss_streak` | walking distance | factored |

### Player fields

| Field | Value |
|---|---|
| `x`, `y` | position relative to the room's top-left corner, divided by the room's width and height |
| `vx`, `vy` | displacement per logic frame since the previous frame, same scale; 0 on the first frame |
| `motion_valid` | 1 when there is a previous frame |
| `size` | collision radius / room width |
| `hearts`, `max_hearts`, `soul` | half hearts / 6 |
| `bombs`, `keys` | count / 10 |
| `coins` | count / 100 |
| `damage` | tear damage / 10 |
| `speed`, `shot_speed` | as reported |
| `fire_delay_max` | frames / 30 |
| `range` | tear range in px / room width |
| `can_fly`, `active_ready` | 0 or 1 |
| `active_charge` | charge / 12; 0 without an active item |
| `animation_frame`, `flip` | always 0 (cosmetic animation is blanked) |
| `dt` | logic frames since the previous frame / 30 |

### Entity rows

The rows cover every visible entity the bridge reports: NPCs, tears, projectiles, lasers, bombs, pickups and
others. The player and effects outside a fixed whitelist are left out. More than 256 rows raise an error;
nothing is truncated.

| Fields | Value |
|---|---|
| `dx`, `dy` | position relative to the player / room width, height |
| `vx`, `vy`, `motion_valid` | displacement per logic frame of the same entity (same id, type, variant, subtype and a continuous age); 0 otherwise |
| `size`, `size_x`, `size_y` | collision radius / room width; the size multipliers |
| `height`, `scale` | height / room height and scale of tears and projectiles (0 and 1 for other kinds) |
| `collision`, `grid_collision` | entity collision class / 5, grid collision class / 7 |
| `damage` | contact damage / 10 |
| `enemy`, `boss` | flags |
| `boss_hp`, `has_boss_hp` | a boss's HP fraction (its health bar) and whether it is present |
| `animation_frame`, `flip` | frame / 60 and flip, for Monstro and bombs; 0 for other kinds |
| `end_dx`, `end_dy`, `angle_sin`, `angle_cos`, `laser_length`, `ring_radius`, `circle` | laser geometry. A curved laser becomes one row per segment of its sampled polyline |
| `airborne`, `body_visible`, `shadow_dx`, `shadow_dy`, `shadow_valid` | Monstro only, from its current animation and frame: whether it is in the air, whether its body is on screen, and its shadow (ground) position relative to the player. Other entities get (0, 1, 0, 0, 0) |

### Terrain channels

| Channel | 1 when |
|---|---|
| 0 inside | the cell centre is inside the room for the player's size |
| 1 walkable | inside and passable for the player (no collision, or flying over pits, objects and solids when it can fly) |
| 2 solid | the cell has a grid collision other than a pit |
| 3 pit | the cell is a pit |
| 4 destructible | solid rock, poop or TNT |
| 5 hazard | spikes, or the cell centre is within the effect's size + 28.3 px of a visible, whitelisted effect with contact damage |
| 6 closed door | the cell nearest to a closed door |

### Room-state fields (`combat`)

| Field | Value |
|---|---|
| `blocking_count` | NPCs that keep the doors shut / 10 (at most 30 counted) |
| `engaged` | 1 once their HP has fallen in this episode |
| `blocking_fraction` | their HP / their HP at the start, at most 3 |
| `since_hit` | seconds since their HP last fell (or since the start) / 60, at most 2 |
| `hit_rate` | the running tear hit rate of the last 3 s ([rewards.md](rewards.md#hit-rate)) |
| `miss_streak` | misses since the last tear hit / 20 (at most 100 counted) |

The reward and the observation compute `hit_rate` and the walking distance from the same observations, so both
see the same values at every step.

The actor never receives the bridge's privileged `info` block (NPC HP, AI state, seeds). That block is only sent
when an instance runs with `ISAAC_RL_PRIVILEGED=1`, and `launch_abplus` sets it to 0.

## Actions

The Gymnasium environment has `MultiDiscrete([45, 2, 2])`:

| Component | Values |
|---|---|
| joint | move × 5 + shoot. Move: 0 stop, 1 up, 2 up-right, 3 right, 4 down-right, 5 down, 6 down-left, 7 left, 8 up-left. Shoot: 0 none, 1 up, 2 right, 3 down, 4 left |
| bomb | 1 presses the bomb button |
| item | 1 presses the active-item button |

- `env.action_masks()` returns 49 booleans: the 45 joint actions (always allowed), then bomb 0/1, then item 0/1.
  The bomb needs bombs and the item needs a charged active item. The setup removes all collectibles, so the item
  is never available.
- A masked bomb or item raises `ValueError`.
- A button is held for the whole decision. The bridge reports it as newly pressed only on the first frame after it
  goes from released to pressed, so keeping `bomb` at 1 over consecutive decisions presses it once.
- The protocol also has pill/card and drop buttons; the environment does not use them.

The PPO baseline's vector environment uses factored heads for `combat-v5` and the hit-rate family:
`MultiDiscrete([9, 5, 2, 2])` = (move, shoot, bomb, item). `transformer_obs.factored_to_joint` converts actions
to the bridge's joint layout and `factored_masks` converts the masks. The other profiles keep `[45, 2, 2]`.

## Gymnasium interface

`abplus.AbplusTransformerEnv` is a `gymnasium.Env` over one running instance. `launch_abplus` starts that
instance: an isolated copy of the game with its own save data and port, serving the bridge on
`127.0.0.1:<port>`.

```python
import numpy as np
from abplus_gym.abplus import AbplusTransformerEnv, launch_abplus, stop_abplus
from abplus_gym.abplus_reward import REWARDS
from abplus_gym.abplus_tasks import TaskSampler
from abplus_gym.abplus_worker import observation_options

profile = 'combat-hitrate-miss'
proc = launch_abplus('demo', 27950)                # mode 'exact' (render-lite) by default
env = AbplusTransformerEnv(port=27950, max_episode_frames=180 * 30, **observation_options(profile))
env.bridge.binary_obs = True                       # binary observations; the default is JSON
env.bridge.lineage_mode = 3                        # this profile's lineage mode
env.bridge.miss_cap = 20                           # and its miss cap
env.bridge.tasks = TaskSampler.from_file('abplus_gym/catalog/mixture_positioning_rooms.json')
reward = REWARDS[profile]()
try:
    obs, info = env.reset(options={'arena_seed': 2147490000, 'bombs': 0})
    reward.reset(env.raw_obs, info['task'])
    frames = 0
    while True:
        action = np.array([env.np_random.integers(45), 0, 0])
        obs, _, terminated, truncated, info = env.step(action)
        parts = reward.step(env.raw_obs, info['outcome'], info['elapsed_frames'] - frames)
        frames = info['elapsed_frames']
        if terminated or truncated:
            break
    print(info['outcome'], reward.totals)
finally:
    env.close()
    stop_abplus(proc, 'demo')
```

[examples/random_agent.py](../examples/random_agent.py) is a complete version.

**Constructor.** `AbplusTransformerEnv(port, max_episode_frames=3600, deadline=True, combat_state=False,
geometry=False, factored_actions=False, history=64, entity_capacity=256)`. `observation_options(profile)` fills
in the observation options of a profile. The defaults (`deadline=True`) give the `combat-v1`/`combat-v2`
layout.

**Settings on `env.bridge`** (an `AbplusTrainingEnv`):

| Attribute | Default | Meaning |
|---|---|---|
| `tasks` | `None` | a `TaskSampler` (anything with `choose(seed, retry)`); `None` plays the Monstro arena |
| `target` | `None` | a target-arena spec, normally the tasks file's `target` |
| `lineage_mode` | 1 | roster lineage mode ([rewards.md](rewards.md#roster-lineage)) |
| `invincible` | `False` | the player takes no damage |
| `miss_cap` | 0 | cap on the growth of the miss penalty (0: none) |
| `binary_obs` | `False` | request binary observations (format 2) when connecting |
| `validate_obs` | `False` | with `binary_obs`: also receive every JSON observation and compare it with the binary one (`env.bridge.validation`) |

**`reset(seed=None, options=None)`.** The `seed` argument only seeds `env.np_random`; the options choose the
episode:

| Option | Default | Meaning |
|---|---|---|
| `arena_seed` | 0 | the episode seed, for every task kind |
| `start` | (6, 1.0) | player half hearts (1–6) and Boss HP fraction (0, 1] |
| `bombs` | 1 | bombs at the start (0–99) |

The reset `info` always has `task` (`arena`, `normal` or `boss`), `room_variant` and `room_attempts`. Room
tasks add `entrance`, `room_retries`, `target_arm`, `target_extras` and `room_setup` (the setup chunk's
summary); the arena adds `arena` (the generated layout and positions) and `arena_setup`.

**`step(action)`** advances 2 logic frames. It returns `info` with `outcome` (`running`, `win`, `death`,
`time_limit`), `elapsed_frames` and `logic_frames_advanced`. The step reward is the bridge's legacy reward:

- −1 per player damage event;
- +0.05 per enemy damage event;
- plus the enemies' HP lost as fractions of their maximum;
- +1 at a win.

The documented profiles are separate classes (`abplus_reward.REWARDS`) that read `env.raw_obs`, as in the
example.

**Other members.** `env.raw_obs` is the last raw observation. `env.action_masks()` gives the masks.
`env.close()` removes the room's enemies, so the instance idles harmlessly, and disconnects.
`stop_abplus(proc, name)` ends the instance.

## Episode outcomes

| Outcome | Gymnasium environment | Training workers |
|---|---|---|
| `win` | terminated | terminal |
| `death` | terminated | terminal |
| `time_limit` | truncated | `combat-v1`–`v3`: terminal (the deadline is part of the task). `combat-v4`, `v5` and the hit-rate family: truncated, and the learner bootstraps the value |
| `hurt` | – | only with `--hurt-ends-episode`: the first damage ends the episode, terminal (no bootstrap). It needs a mortal player. Evaluation keeps the game rules |
| `error` | an exception (`BridgeError`, `OSError`) | an engine or bridge failure. The episode is truncated at the last good frame, and the instance is relaunched |

The Gymnasium environment also raises an error when the room changes during an episode, or when a step advances a
different number of logic frames than requested.

## Determinism notes

- The environment is deterministic given the seed and the action sequence (see [Reset](#reset)). Each reset
  checks key parts of the start state it built and raises an error when they differ.
- Episode outcomes are reproducible per seed. `scripts/evaluate.py --repeat N` plays every seed N times and
  records a trajectory hash per episode.
- Greedy trajectories can still differ on a few seeds between two evaluations of the same checkpoint, because of
  floating-point ties. When two actions' logits are equal up to rounding, the arg-max depends on the summation
  order (CPU or GPU, batch shape, CUDA graph or eager path), and the trajectories diverge from that step on.
- The render mode matters. `exact` (render-lite, the default) is trajectory-identical to real rendering; `skip`
  is faster but not frame-by-frame identical. Train and evaluate in the same mode.
- Under PLR the room of a training episode depends on PLR's distribution at that time. Evaluation always plays
  the seed's fixed room.
