# Rewards

A reward profile turns the bridge's counters into per-step reward components. The profiles live in
`abplus_gym/abplus_reward.py` (`REWARDS[profile]`); the legacy `combat-v1` lives in `combat_reward.py`. Training
selects one with `--reward-profile` (default `combat-v5`).

Every profile class has the same interface:

- `reset(obs, kind)` starts an episode (`kind`: `arena`, `normal` or `boss`);
- `step(obs, outcome, frames)` returns the components of one step as a dict;
- `totals`, `components` and `scale`.

Training multiplies the sum of the components by `scale`. The logs report the components unscaled. No profile
reads the bridge's privileged `info` block.

The baseline uses the **hit-rate family** (`combat-hitrate*`). The configuration shown in
[training.md](training.md#worked-example) is `combat-hitrate-miss` with a mortal player and
`--hurt-ends-episode`. The earlier profiles are still available and are documented at the end.

## Overview

| Profile | Components | Scale | Deadline (training default) | Player (training default) | Lineage mode |
|---|---|---|---|---|---|
| `combat-hitrate` | hit, kill, time | 0.1 | 180 s, truncation | invincible, 0 bombs | 1 |
| `combat-hitrate-walk` | + align | 0.1 | 180 s, truncation | invincible, 0 bombs | 1 |
| `combat-hitrate-miss` | + miss | 0.1 | 180 s, truncation | invincible, 0 bombs | 3 |
| `combat-hitrate-fire` | as `-miss`; each tear's terms credited to the step it was fired in | 0.1 | 180 s, truncation | invincible, 0 bombs | 3 |
| `combat-hitrate-hurt` | `-miss` + hurt, death | 0.1 | 180 s, truncation | mortal, 0 bombs | 3 |
| `combat-v5` | hit, kill, align, hurt, death, clear, clear_health, clear_bombs | 0.1 | 120 s, truncation | mortal, bombs `0.5:3` | 1 |
| `combat-v4` | hit, kill, hurt, death, clear, clear_health, clear_bombs | 0.1 | 120 s, truncation | mortal, bombs `0.5:3` | – |
| `combat-v3` | hurt, death, time, idle, bomb, hit, kill, clear, timeout | 0.25 | 120 s, termination | mortal, bombs `0.5:3` | – |
| `combat-v2` | hurt, death, time, bomb, clear, timeout, progress | 1 | 120 s, termination | mortal, bombs `0.5:3` | – |
| `combat-v1` | legacy hurt, hit, damage, clear; win bonus; timeout | 1 | 120 s, termination | mortal, bombs `0.5:3` | – |

- **Truncation:** the deadline cuts the episode, and the learner bootstraps the value of the last frame.
- **Termination:** the deadline is a terminal outcome of the task, and the policy observes the remaining time.
- **Overrides:** `--episode-seconds`, `--invincible`/`--no-invincible`, `--start-bombs` and `--lineage-mode`.
  The termination profiles assume the 120 s deadline.
- **Bombs:** `0.5:3` means no bombs in half the episodes and 1–3 in the other half, drawn from the seed. With 0
  bombs, the bomb action is masked.

**Bridge fields behind the terms** ([bridge.md](bridge.md#combat-block)):

| Field | Used by |
|---|---|
| `combat.lineage_damage`, `combat.lineage_kills` | hit and kill of `combat-v5` and the hit-rate family |
| `events.tears`, `combat.tear_hits` | the hit rate (hit-rate family) |
| `combat.miss_units` | miss (`-miss`, `-fire`, `-hurt`) |
| `combat.credits` | the firing-step credit (`-fire`) |
| `combat.player_damage` | hurt (`combat-v2`, `v3`, `-hurt`), clear_health (`v4`, `v5`), `--hurt-ends-episode` |
| `combat.player_damage_events` | hurt (`combat-v1`, `v4`, `v5`) |
| `players[0]` hearts, soul, eternal and bone hearts | the health `h` of the health curve |
| `players[0].bombs` | bomb (`v2`, `v3`), clear_bombs (`v4`, `v5`) |
| `combat.blocking_hp`, `combat.blocking_count` | hit and kill (`v3`, `v4`), progress (`v2`), the time price (`v3`) |
| `combat.blocking_points` | the clear bonus (`v2`) |
| `combat.enemy_damage_events`, `combat.enemy_damage_fraction` | `combat-v1` |
| entity flags `lineage`/`blocking`, grid, terrain, the player's `range` | the firing geometry of align |

## Shared definitions

### Roster lineage

The lineage decides which NPCs earn hit and kill rewards (bridge abp-0.2.3).

- **Roster.** When the room is ready, the setup chunk calls `AbpRosterMark(mode)`. Every living NPC that keeps
  the doors shut (`Entity:CanShutDoors`) joins, with its current HP as its budget.
- **Counters.** The bridge counts `combat.lineage_damage`: the HP a member loses from any source (own bombs and
  other enemies included), up to its budget, so regrown HP earns nothing new. It also counts
  `combat.lineage_kills`, the members' deaths.
- **Morphs.** A morph keeps the entity, so a transformed NPC stays a member. A morph that follows a death (a
  Gaper that becomes a Gusher or Pacer) joins again with its HP then as the budget (bridge abp-0.2.8).

| Mode | Who joins after the setup |
|---|---|
| 0 | nobody |
| 1 | the door-blocking NPCs initialised in the frame of a member's death within 60 px of where it died, e.g. what a Nest, a Big Spider or a Mulligan leaves behind |
| 2 | the same, but only when the death left exactly one such NPC (a transformation) |
| 3 | every door-blocking NPC, from the first frame it is seen, spawns of living NPCs included (bridge abp-0.2.5) |

- **Spawns of living NPCs.** In modes 0–2 they never join. They still keep the doors shut, so they cost time
  until the room is clear.
- **Matching.** Successors are matched by frame and place because AB+ leaves the `SpawnerEntity` of death spawns
  unset.

### Hit rate

`hit_rate.HitRate` measures the running hit rate over the last 90 logic frames (3 s): tear hits / tears fired,
capped at 1, and 0 when no tear was fired in that window.

- **Tears fired:** `events.tears`, the bridge's count of `MC_POST_FIRE_TEAR`.
- **Tear hits:** `combat.tear_hits`, the player tears that damaged a living, vulnerable lineage NPC, once per
  tear.
- **Lag:** hits count when they land and shots when they are fired. The rate therefore lags by a tear's flight
  time (up to about 0.9 s at range 260) when firing starts or stops.

The reward and the observation (`combat` field `hit_rate`) each run a `HitRate` over the same observations, timed
by `logic_frames`, so both see the same value.

### Firing geometry

`abplus_geometry.fire_geometry` measures how far the player is from a position where its tear would hit a
target.

**Targets.** The living lineage NPCs (entity flag `lineage`), or every door-blocking NPC when none is visible.

**Firing bands.** A target at (ex, ey) with collision radius r has the tolerance τ = r + 8.16 (the base tear
radius).

- Its horizontal band is |y − ey| ≤ τ, with x within the player's tear range R (260 for base Isaac) on either
  side of the target.
- The band is cut at the first grid entity on the target's row that stops tears for good: rocks that are not
  rubble, metal blocks, locks and statues. Poop, TNT and pits do not cut it.
- The vertical band is the same along the target's column.

**d_fire.** The distance from the player to the nearest band of any target, at most 600 px. Line of sight off the
target's row and column and invulnerable phases are ignored. While no target is visible, d_fire keeps its last
value.

**d_walk** (`walk=True`) is the distance the player has to walk to a firing position:

1. Every walkable cell that a band crosses is a source, starting at the straight distance from its centre to the
   band.
2. A shortest path runs from the sources over the walkable cells: 8 neighbours, no corner cutting past a blocked
   cell.
3. The player's value is the best over its own and the adjacent cells: the straight distance to the cell's centre
   plus the cell's value. If a band crosses the player's own cell, it is the straight distance to the band.
4. Unreachable positions get 600 px, where the potential is flat.

Along the shortest path every step shortens d_walk, so unlike d_fire it has no local minimum in front of rocks.
It costs about 0.3 ms per step (up to about 0.7 ms). The observation and the reward share one computation per
step.

### Health curve

The hurt terms of `combat-v2`, `combat-v3` and `combat-hitrate-hurt` use the health value

    V(h) = W · f(h / 6)          for h ≤ 6,   f(x) = (x + 1 − (1 − x)^4) / 2
    V(h) = W + (h − 6)           for h > 6

`f` is OpenAI Five's health curve, and W = 1 / (1 − f(5/6)) ≈ 11.94.

- **Health `h`:** red + soul + eternal half hearts + 2 × bone hearts, as the bridge's lethal check counts them.
- **Cost:** losing n half hearts from h costs V(h) − V(h − n); n is the increase of `combat.player_damage`.
- **Full health:** for a player with 3 hearts, losing the half hearts one by one costs:

| Half hearts | 6 → 5 | 5 → 4 | 4 → 3 | 3 → 2 | 2 → 1 | 1 → 0 |
|---|---|---|---|---|---|---|
| Cost | 1.00 | 1.06 | 1.29 | 1.80 | 2.70 | 4.09 |

**What counts as damage.** `combat.player_damage` follows the game's own `GetTotalDamageTaken()`, which adds up
the damage amounts of `TakeDamage`.

- It leaves out self-inflicted red-heart damage (flag 0x20) and curse-room doors (flag 0x10000).
- Own bomb blasts count.
- A lethal hit that the bridge cancels is added with its amount. The bridge ends the episode at that hit, before
  the frame's hearts are updated, so the rewards use the damage counter, not the last frame's hearts.

## The hit-rate family

All five profiles pay every term at the step where it happens; nothing is settled at the end of an episode.
Training scales them by 0.1. There is no clear bonus: clearing the room pays by ending the time price. The
observation, the factored action heads and the auxiliary geometry head are those of `combat-v5`
([training.md](training.md#the-learner)).

### combat-hitrate

| Component | Per step | Option (default) |
|---|---|---|
| hit | +Δ`lineage_damage` / 5: a 3.5-damage tear earns +0.7 | `--hit-hp` (5) |
| kill | +0.25 per lineage death (Δ`lineage_kills`) | – |
| time | −price(rate) × game seconds of the step, price(rate) = c_miss + (c_hit − c_miss) × rate | `--time-cost-miss` (2), `--time-cost-hit` (0.5) |

With the defaults, time costs 2 per second at a hit rate of 0 and 0.5 at a hit rate of 1. The player is
invincible by default: the setup calls `AbpSetInvincible(true)`, and the bridge cancels every hit on the player
(`combat.blocked_hits` counts them).

### combat-hitrate-walk

`combat-hitrate` plus a potential-based alignment term:

    align = γ · Φ(s') − Φ(s),   Φ(s) = −0.2 · d_walk(s) / 40

- **Weight:** 0.2 per 40 px cell (`--align-coef`), so Φ ranges over [−3, 0].
- **Potential at the end:** Φ(s') = 0 after a win or a death, so the potential is paid out (`combat-hitrate-hurt`
  keeps it at a death). At a truncated deadline Φ(s') keeps its value (the learner bootstraps).
- **Discount:** γ must equal the learner's discount; `scripts/train.py` passes `--gamma`.
- **Ranking:** along any episode the term sums to γ^T Φ(s_T) − Φ(s_0), so it changes no ranking of outcomes.
- **Observation:** the critic's `fire_distance` and the `approach` label use the same walking distance.

### combat-hitrate-miss

`combat-hitrate-walk` with two changes.

**Every enemy counts.** Lineage mode 3 is the default here, so hits, kills and tear hits count on every
door-blocking NPC, spawns included. Each NPC's hits still count only up to the HP it had when it joined.

**Misses cost.** A player tear that is gone without having damaged a (living, vulnerable) lineage NPC is a miss.
It is charged at the step the tear disappears:

    miss = −0.01 · Δ combat.miss_units

- **Growth:** the k-th miss in a row adds min(k, cap) to `miss_units`. The bridge applies the cap, which the
  setup sets per episode with `AbpSetMissCap(k)`.
- **Reset:** a tear hit resets the streak.
- **Options:** `--miss-cost` (0.01) sets the price of the first miss; `--miss-cap` (20; 0 means no cap) sets the
  cap.
- **Without a cap,** n misses in a row cost 0.01 · n(n + 1) / 2.
- **Observation:** the `combat` input adds `miss_streak` / 20.

Spawners could in principle be farmed for hit and kill rewards; the time price (at least 0.5 per second) is the
check. `mixture_positioning_rooms.json` leaves out the three rooms where farming pays at a reachable hit rate
([environment.md](environment.md#room-catalog)).

### combat-hitrate-fire

The same components and step rewards as `combat-hitrate-miss`, but each tear's hit, kill and miss are credited
to the step in which the tear was fired. A tear lands 0–14 steps after it is fired.

1. **Bridge** (abp-0.2.7). Every tear records its fire frame. The bridge charges:
   - an NPC's HP loss to the tears that hit it, oldest first, each up to its damage;
   - a lineage death to the tear that hit it last, if that hit was at most 6 frames before;
   - a miss to the missing tear;
   - anything without a tear to the current frame.

   Each step observation carries `combat.credits`, a list of `[fire_frame, damage, kills, miss_units]`.
2. **Reward** (`CombatHitRateFire`). A credit is worth damage / hit_hp + 0.25 × kills − miss × miss_units. It is
   assigned to the transition whose logic frames contain the fire frame, j = 1–32 steps back, and stored
   (scaled) in the frame record's `credit[j − 1]`.
3. **Learner** (`GpuHistoryRolloutBuffer.apply_credits`). Before GAE, every credit moves from the step where it
   was observed to its firing step. Credits whose firing step lies before the current rollout stay where they
   were observed. Episode totals are unchanged. The log shows `train/credit_moved` and `train/credit_kept`.

### combat-hitrate-hurt

`combat-hitrate-miss` with a mortal player (the training default for this profile) and two more terms:

| Component | Per step |
|---|---|
| hurt | −(V(h) − V(h − n)): the [health curve](#health-curve), from 1.00 for the first of six half hearts to 4.09 for the last |
| death | at the lethal hit: −(c_miss × seconds left until the deadline + 5) |

- **Death versus waiting:** a death costs the rest of the deadline at the no-hit price (2 per second by default)
  plus 5. It is therefore never cheaper than standing until the deadline without hitting.
- **Potential at a death:** the walking potential is not paid out; Φ keeps its value, which can only make a death
  worse. At a clear it is paid out as usual.
- **Start health:** a start randomisation such as `--player-hp-prob 0.5 --player-hp-min 3` makes half the
  episodes start with 3–5 half hearts. Evaluation always starts at full health.
- **Evaluation:** `scripts/evaluate.py --mortal` evaluates a checkpoint that was trained invincible with damage
  on.

### Damage options

| Option | Effect |
|---|---|
| `--no-invincible` | the player takes damage, for any profile. `combat-hitrate`, `-walk`, `-miss` and `-fire` have no hurt or death term: damage costs nothing, and a death just ends the episode and with it the time price (the walking potential is paid out, as at a win) |
| `--no-death-cost` | `combat-hitrate-hurt` only. The lethal hit still ends the episode, and its half hearts still cost the health curve, but a death costs nothing more; like a clear, it ends the time price |
| `--hurt-ends-episode` | training only, with a mortal player. The first damage ends the episode with outcome `hurt`, terminal and without bootstrap. The ending itself adds no charge (a profile's own hurt term still applies, and the potential is kept), but the rest of the room's rewards are lost. It is usually combined with `combat-hitrate-miss --no-invincible`, which has no hurt or death term. Evaluation keeps the game rules: the player can take several hits and die |

## Earlier profiles

### combat-v5

Principles: hiding earns nothing, within a room every clear beats every non-clear, nothing is charged per step,
and the deadline truncates.

| Component | Value |
|---|---|
| hit | +Δ`lineage_damage` / 5 (`--hit-hp`), lineage mode 1 |
| kill | +0.25 per lineage death |
| align | γΦ(s') − Φ(s), Φ = −0.2 · d_fire / 40 (straight distance; `--align-coef`); Φ(s') = 0 after a win or a death |
| hurt | −0.1 per damage event (flat, for credit assignment) |
| death | −0.5 |
| clear | +30 at a win |
| clear_health | −0.5 per half heart lost, at a win |
| clear_bombs | −0.5 per bomb used, at a win |

- **Spawns:** spawns, regrowth and transformations earn nothing; they are not charged either.
- **Largest room:** boss room 1047 has 415 lineage HP (hit + kill up to about 83). The ranking within a room still
  holds, because a non-clear gets at most the same hit and kill total.
- **Deadline:** 120 s, truncated, with no elapsed-time input.

### combat-v4

| Component | Value |
|---|---|
| hit | +1 per 20 HP the door-blocking NPCs lose (Δ`blocking_hp`) |
| kill | +0.25 per door-blocking NPC fewer (Δ`blocking_count`) |
| hurt | −0.1 per damage event |
| death | −0.5 |
| clear, clear_health, clear_bombs | +30, −0.5 per half heart lost, −0.5 per bomb used, all at the clear |

- **Telescoping:** hit and kill telescope, so NPCs and HP that appear (spawns, regrowth) count negative when they
  appear.
- **Clear bonus:** 30 is more than any room's hit and kill total (the largest start, boss room 1047, has 415 HP,
  a hit total of 20.75) and more than what 6 half hearts and 3 bombs cost (4.5). Every clear beats every
  non-clear.
- **Deadline:** 120 s, truncated, no penalty.
- **Observation:** the room state is `blocking_count` and `blocking_fraction`.

### combat-v3

Clearing the room is the goal, and waiting costs.

| Component | Value |
|---|---|
| hurt | the health curve |
| time | per second −(1/120 + n/60) × (1 + (t/60)²), with n door-blocking NPCs alive at game time t |
| idle | after 20 s without a door-blocking NPC losing HP (from the start or the last hit): −10, then −1/6 per second until the next hit |
| hit | +1 per 20 HP the door-blocking NPCs lose (telescoping) |
| kill | +1 per door-blocking NPC fewer (telescoping) |
| bomb | −0.1 per bomb used |
| clear | +3 normal room, +6 boss room and arena |
| timeout | −20 at 120 s, a termination |
| death | −25, minus the time and idle cost that the rest of the 120 s would have had from the current state without another hit |

- **Ranking:** clear > timeout > death, so dying is never cheaper than waiting for the timeout.
- **Scale:** 0.25 in training.
- **Observation:** the room state is `blocking_count`, `engaged`, `blocking_fraction` and `since_hit`, plus
  `remaining_time`.

### combat-v2

Calibrated on the game's daily-run score. One unit is the first half heart lost, about 200 score points.

| Component | Value |
|---|---|
| hurt | the health curve |
| death | −5 on top of the health lost |
| time | −1/170 per game second, every step (about −0.71 over 120 s) |
| bomb | −0.08 per bomb used |
| clear | (room points + kill points of the door-blocking NPCs present at the start + floor points) / 200, at a win |
| timeout | −1 at 120 s, a termination |
| progress | +1 per 70 HP the door-blocking NPCs lose (a 3.5-damage tear +0.05); spawns and regrown HP count negative; any terminal step pays out the remaining potential |

**Clear bonus.** The points come from the game's own score sheet:

- room points are 40 for a normal room and 100 for a boss room, and a boss room adds the Basement I floor bonus
  of 500 (the arena counts as a boss room);
- kill points are ⌈5 · MaxHP^0.2⌉ per enemy (`combat.blocking_points` at the start). The game itself counts them
  only for enemies of a first visit that have a spawn grid index.

Normal rooms get about 0.24–0.8 from the clear, boss rooms 3.1–3.5.

**Progress total.** Every episode of a room earns the same progress total (its start HP / 70), so the term only
speeds up learning.

### combat-v1

The legacy reward of the bridge components (it is also the reward that the Gymnasium environment's `step`
returns):

- −1 per player damage event;
- +0.05 per enemy damage event;
- + the enemies' HP lost as fractions of their maximum;
- +1 at a win.

`combat-v1` adds 2 plus a speed bonus max(0, 1 − frames / 3600) at a win, and −1 at the 120 s timeout (a
termination).

## Logging and evaluation

- **`episodes.jsonl`:** every finished training episode has `reward_components`, the unscaled totals per
  component. Its `r` is the scaled return that the learner saw.
- **`progress.csv`:** `reward/<component>` is the mean over the episodes that finished in the rollout.
- **Evaluation** (`scripts/evaluate.py`) reports `combat-v2` for every checkpoint (`reward_v2` and
  `reward_v2_components`) as a common yardstick. Next to it, it reports the checkpoint's own profile as
  `reward_<profile>`, e.g. `reward_hitrate_miss` with `reward_hitrate_miss_components`.

## Changing the reward of a run

`--resume` refuses a checkpoint with a different reward profile. To change the reward, start a new run with
`--warm-start <checkpoint>`, which takes the weights only ([training.md](training.md#checkpoints)).
