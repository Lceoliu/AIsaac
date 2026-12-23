# Training

`abplus_gym/scripts/train.py` trains the PPO baseline on many game instances in parallel. This page covers:

- the pipeline and the learner;
- the collection options;
- logs, checkpoints and evaluation;
- the replay viewer and the dashboard;
- operations (Steam, instance recycling, errors, stopping);
- a worked example.

The environment is described in [environment.md](environment.md) and the rewards in [rewards.md](rewards.md).

**Requirements**

- Linux, a CUDA GPU for the learner, and `pip install -e ".[baseline]"`.
- The installation built by `engine/setup_runtime.sh` (`$ABP_HOME`, default `~/isaac-abplus`; see
  [engine/README.md](../engine/README.md)).
- An X display.
- A running, logged-in Steam client ([Steam client](#steam-client)).

**Commands.** Run the tools as `python -m abplus_gym.scripts.train|evaluate|replay_view|dashboard`. The console
scripts `abplus-train`, `abplus-eval`, `abplus-replay` and `abplus-dashboard` do the same. Without `--train`,
`train.py` only prints the run configuration.

## Pipeline

```text
learner process (the only CUDA user): GpuMaskablePPO + AbplusFrameVecEnv (abplus_vec.py)
  per step: one batched policy call per chunk (--chunks 1: all environments at once)
            -> 13 bytes to every worker (b'S' + joint, bomb, item as int32) -> wait for every reply
            -> copy each environment's newest frame record from shared memory into a pinned slot
            -> asynchronous upload to the GPU
worker process x N (abplus_worker.py, does not import torch): one environment slot = two AB+ instances
  active instance:  plays the current episode, 2 logic frames per step
  standby instance: is reset for the next episode's seed in a background thread
AB+ instance x 2N: render-lite 'exact' mode, binary observations
```

**Per step.** The worker advances its active instance by one decision.

- It encodes the newest frame exactly as `VisibleHistory` would; `encode` gives the same row as the last row of
  `append`'s window.
- It writes the frame and the step's reward and bookkeeping into shared memory as a frame record
  (`frames.FRAME_DTYPE`: 72,664 bytes, plus the room-state and geometry fields of the profile). At the end of an
  episode it also writes the next episode's first frame.
- It answers with one byte.

The learner keeps the 64-frame windows on the GPU, so only one record per environment crosses the process
boundary. A second shared array carries per-environment metadata: seeds, timings, error and recycle counters,
and the finished episode's reward components and behaviour statistics.

**Standby instances.** An episode boundary is a switch to the standby instance, which takes 0.02–0.04 ms,
instead of a reset of about 0.1 s that would stall every environment of the batch. The instance that just
finished then prepares the episode after the next one.

**Chunks.** `--chunks K` splits the environments into K groups with their own policy call and CUDA streams, run
from a thread pool. With 1 (the default), every environment goes into one batch.

**Seeds.** Environment i plays seed `--seed + i + N·k` in its k-th episode (`--seed` defaults to 1).

- Training seeds must stay below 2³¹; the vector environment checks every new episode.
- Seeds from 2³¹ up are held out. Periodic evaluation uses the block from 2147490000 (`--eval-seed-start`).
- Seeds from 2147500000 up are kept for final tests.

**Start randomisation** (training only, drawn from the seed):

- `--boss-hp-prob 0.5`, `--boss-hp-min 0.1`: in half of the episodes the bosses start at one HP fraction, drawn
  uniformly from [0.1, 1).
- `--player-hp-prob 0.25`, `--player-hp-min 3`: a quarter of the episodes start with 3–5 half hearts.
- `--start-bombs ZERO_PROB:MAX`: 0 bombs with probability ZERO_PROB, else 1–MAX. The default is `0.5:3`, and `0`
  for the hit-rate family; `none` gives the game's 1.
- Evaluation starts at full health, with the same bomb draw per seed as training.

## The learner

`GpuMaskablePPO` (`gpu_ppo.py`) is a subclass of sb3-contrib's `MaskablePPO`.

- **GPU buffer.** `GpuHistoryRolloutBuffer` keeps the raw frame records of the rollout on the GPU, plus the last
  64 frames of the previous one. Each sample's 64-frame causal window is gathered from it. No learned features are
  cached: every minibatch encodes its windows again with the current weights.
- **Frame-deduplicated segment minibatches.** A minibatch consists of whole segments of `--segment-length` (32)
  consecutive steps of one environment. Every frame that a segment needs is encoded once and shared by the windows
  that contain it, while each sample still sees exactly its own window.
- **Batch sizes.** `--batch-size` (1024 samples) is the effective minibatch, and advantages are normalised over
  it. `--micro-batch` (256) only bounds activation memory, by gradient accumulation. The segment length must
  divide `--n-steps` and `--micro-batch`, the micro-batch must divide `--batch-size`, and the batch size must
  divide envs × n-steps.
- **Defaults.**
  - Rollouts: 16 environments (32 instances) × 1024 steps = 16,384 samples, 2 epochs.
  - Optimisation: learning rate 3e-4, γ = 0.9995, entropy coefficient 0.003; the other PPO hyper-parameters are
    sb3-contrib's defaults.
  - Precision: strict FP32; TF32 is switched off, because it would change rounding with the batch shape between
    collection and training.

**Policy** (`transformer_policy.py`). `CombatTransformer` encodes each frame into 256 features:

- the player token (player fields, animation and active-item embeddings, `remaining_time` and the `combat`
  fields when present);
- four learned queries, conditioned on the player token, attending over the entity tokens (entity fields and
  flags, embeddings of type, variant, subtype and animation name);
- a small CNN over the 7 terrain channels;
- the previous action.

A 4-layer causal Transformer (8 heads, no dropout) runs over the 64-frame window, with a sinusoidal encoding of
the time elapsed since the window's first frame. The output at the newest frame feeds policy and value MLPs of
256 units.

`combat-v5` and the hit-rate family use `GeometryPolicy`:

- **Factored heads:** move 9, shoot 5, bomb 2 and item 2. Log-probabilities and entropies are summed over the
  heads. The workers keep the joint layout; the learner converts the actions before sending them.
- **Critic input:** `fire_distance` bypasses the Transformer and is appended to the features. `SplitMlpExtractor`
  gives it to the value branch only.
- **Auxiliary geometry head:** a small MLP on the actor features predicts the 5-way `aim_label` and d / 40. Its
  loss, `--aux-coef` (0.2) × (cross-entropy + `--aux-distance-coef` (1) × squared error), is trained together
  with PPO.
- **`--aux-balance`** gives aligned and unaligned frames equal weight in the cross-entropy. With a single small
  target, only about 8% of the frames are aligned, and the unbalanced head learns "not aligned" everywhere.
  For the target arenas, `--aux-coef 1.0 --aux-distance-coef 0 --aux-balance` trains the aim label alone.

The other profiles use a `MultiInputPolicy` with the same feature extractor and the joint 45-way head.

**Masks.** The bomb is allowed only when the newest frame has bombs; the active item is never allowed.
`--block-moves` adds terrain masks ([Blocked-move masks](#blocked-move-masks)). **Entropy:** `--ent-coef`
applies to the summed entropy; `--ent-coef-heads move=0.005,shoot=0.002` weights heads separately (factored
heads only; unnamed heads keep `--ent-coef`).

## CUDA-graph sampler

`--sampler graph` (the default, `graph_sampler.py`) replays each chunk's per-step inference as CUDA graphs.

**Why.** The eager step (`--sampler eager`) needs many host-device synchronisations and kernel launches:

- `encode_frames` compacts entities with boolean indexing, `.item()` and `nonzero()`;
- the masked distributions validate their arguments.

For 16 environments on an RTX 3080 Ti, the eager step takes about 10.8 ms and the graph step about 1.7 ms.

**How.**

- `CombatTransformer.encode_frame_static` runs all 256 entity slots and masks the padding in the attention
  instead of compacting it. Shapes are fixed, and nothing synchronises.
- Actions are sampled by Gumbel-max, from the same distribution.
- Per chunk, two graphs are captured at the start of a rollout: *encode the newest frames* and *sample the
  actions*. They read the sampling policy's parameters in place, so weight updates need no new capture.
- Single-environment resets, value estimates and deterministic actions stay on the eager path.

**Self-check.** Every `--graph-check-every` (1024) steps the graph path is compared with the eager path. The
largest differences are logged as `sampler/graph_*`; they come only from the order of floating-point sums (about
1e-5).

## Asynchronous training

`--async-train` overlaps each PPO update with the next rollout.

**Schedule.**

- A copy of the policy, the actor, collects the rollout. The learner trains on a snapshot of the previous rollout
  in a background thread, on its own low-priority CUDA stream. The snapshot is a second rollout buffer, about
  1.26 GB with the default sizes.
- At every rollout boundary the update is joined and the session checkpoints and evaluates. Then the actor copies
  the learner's weights in place (the captured graphs stay valid), the finished rollout is copied into the
  snapshot, and the next update starts.
- The collection streams have high priority. While asynchronous training runs, the GIL switch interval is
  0.5 ms instead of Python's default 5 ms, so the collection thread does not wait long for the GIL.

**Objective.** The policy that collects lags one update behind, so the update uses the decoupled PPO objective
(IMPACT, Luo et al. 2019; Hilton et al. 2021).

- The ratio and its clipping are taken against the proximal policy, the weights the update starts from. Their
  log-probabilities are recomputed without gradient before the update, which takes about 1.5 s.
- Each sample's policy loss is weighted by π_proximal / π_behaviour, truncated at 2.
- Clipping against the behaviour log-probabilities instead would anchor the trust region one update back.
- Without lag, the objective is standard PPO.

**Logs.** `async/collect_s`, `async/update_s`, `async/join_wait_s` (the time the collector waited for the update),
`train/lag_kl` and `train/lag_weight_truncated`. Asynchronous training also logs `train/kl_full` and
`train/ratio_outlier_share` ([Logging](#logging)).

**Checkpoint caveat.** A checkpoint holds the weights after update k, when rollout k + 1 has already been
collected. A resume from it discards that rollout.

## Near-greedy actors

`--greedy-actors N --greedy-temperature T` (default 0.25) makes the first N environments sample every head from
softmax(logits / T). Their trajectories stay close to the arg-max policy, so the training data contains the
states where the deterministic policy gets stuck.

- Their stored behaviour log-probabilities are the tempered ones, and the decoupled update's weights
  π_proximal / π_behaviour correct for that. The option therefore needs `--sampler graph` and `--async-train`.
- A temperature of 1 is the policy's own distribution, bit for bit.

## Blocked-move masks

`--block-moves` (`combat-v5` and the hit-rate family) masks the moves that the terrain stops dead
(`abplus_geometry.blocked_moves`).

- **Orthogonal moves** are blocked when three points 1 px beyond the player's collision circle in that direction
  (straight ahead and ±0.7 radius to the side) all lie on cells that are not walkable.
- **Diagonal moves** are blocked when both orthogonal parts are, in an inner corner; along a straight wall the
  player slides.
- **Accuracy:** checked against the measured movement on replays, precision is 0.99 and recall about 0.79.

The workers write the result per frame into the record's `move_block` field, which is not a network input. The
sampler adds it to the masks, and the masks are stored with the samples, so the update uses the same ones.

A checkpoint trained with it is evaluated with the same mask; `evaluate.py --block-moves` forces the mask for
other checkpoints. `behavior/move_blocked_share` is the share of steps with at least one masked move.

## Prioritized Level Replay

`--room-sampling plr` (the default) draws the rooms of `--tasks-file` by Prioritized Level Replay (`plr.py`;
Jiang, Grefenstette and Rocktäschel, ICML 2021). A level is one room: the arena, one normal room or one boss room.

**Scores.** After every rollout, each finished episode is scored by its positive value loss: the mean of max(GAE
advantage, 0) over its steps. Episodes that span rollouts accumulate over them. The score replaces the room's
previous score.

**Distribution.** The kinds keep the mixture's weights (`--tasks-file`, `--task-weights`); PLR only decides which
room of a kind is played:

    P(room) = w_kind · P_kind(room)
    P_kind  = (1 − floor) · [(1 − u) · ((1 − ρ) · P_rank + ρ · P_stale) + u · U_unseen] + floor · U_kind

| Symbol | Meaning |
|---|---|
| `P_rank` | (1 / rank of the score)^(1/β) over the kind's rooms played so far; β = `--plr-beta` (1) |
| `P_stale` | episodes since the room last finished, normalised over the played rooms; ρ = `--plr-staleness` (0.3) |
| `u` | the fraction of the kind's rooms not played yet; they are tried uniformly first |
| `floor` | `--plr-floor` (0.1), a uniform share that keeps every room of the kind in the distribution |

The paper uses β = 0.1–0.3. With 16 environments and 1–2 episodes per environment per rollout, such a sharp
ranking would put most of every rollout into one or two rooms.

**Operation.**

- The learner writes P into shared memory after every rollout, and the workers draw from it at every episode
  start. Before the first update, P is the kind weights, uniform within each kind.
- The state is saved as `plr.json` with every checkpoint and restored on resume, with the kind weights of the
  new command line.
- Evaluation always plays the seed's fixed room.
- The log has `plr/share_<kind>`, `plr/effective_<kind>` (the effective number of rooms), `plr/seen`,
  `plr/finished`, `plr/max_p`, `plr/effective_levels` and `plr/score_mean`.

`--room-sampling mixture` draws rooms by the fixed weights from the seed. A tasks file whose `target` has `arms`
(tiers 6–8) needs it.

## Learning-rate schedule

`--lr-schedule linear|cosine --lr-final X` lowers the learning rate from `--learning-rate` to X over the run's
`--game-hours`; X defaults to 0.1 × the learning rate.

- The schedule is `gpu_ppo.LearningRateSchedule`, a picklable SB3 schedule of the training progress.
- The current value is logged as `train/learning_rate`.
- The default is `constant`. The schedules need `--game-hours`.

## Logging

A run directory (`--out`, which must not exist yet) contains:

| File | Content |
|---|---|
| `config.json` | the full configuration: flags, reward description, observation options, model, task spec, and the sha256 prefixes of the sources and of `libabp_turbo.so` |
| `progress.csv` | the SB3 log, one row per rollout (also printed to stdout) |
| `episodes.jsonl` | one line per finished episode: `episode`, `worker`, `seed`, `task`, `level`, `layout` (room variant), `outcome`, `frames`, `truncated`, `r` (scaled return), `l`, `start` (player HP, Boss HP fraction, bombs), `reward_components`, `stats` |
| `checkpoints/` | see [Checkpoints](#checkpoints) |
| `evaluations/<checkpoint>/` | periodic evaluations, see [Periodic evaluation](#periodic-evaluation) |
| `tasks_spec.json` | the task spec the evaluations use |
| `migration.json` | what `--warm-start` loaded |
| `kl_probe.jsonl` | `--kl-probe` output |
| `STEAM_DOWN` | present while the Steam client is not running |
| `result.json` | written at the end: episodes, timesteps, updates, game hours, final checkpoint |

The stdout log also carries JSON events: `checkpoint`, `evaluation_started`, `evaluation_skipped`, `steam_down`,
`steam_up` and `instance_start_failed`.

Main `progress.csv` keys, in addition to SB3's `time/*`, `rollout/*` and PPO keys (`train/approx_kl`,
`train/clip_fraction`, `train/value_loss`, `train/explained_variance`, `train/learning_rate`, …):

| Group | Keys |
|---|---|
| game time | `game/hours_this_run`, `game/hours_total` (decisions × 2 / 30 / 3600), `game/decisions_per_s`, `game/speed_x_realtime` (decisions per second / 15) |
| workers | `abplus/worker_step_ms`, `abplus/worker_step_ms_max`, `abplus/step_cycle_ms`, `abplus/exchange_ms`, `abplus/switch_wait_ms_max` (waiting for a standby at an episode boundary), `abplus/reset_ms_mean`, `abplus/worker_errors`, `abplus/instance_recycles`, `abplus/instance_start_failures`, `abplus/recycle_deferrals`, `abplus/steam_ok` |
| tasks | `task/<kind>/episodes`, `win_rate`, `return`, `death_rate`, `timeout_rate`, `hurt_rate` (with `--hurt-ends-episode`), `win_rate_0bombs`, `win_rate_bombs` |
| rewards | `reward/<component>`: the mean unscaled component over the episodes finished in the rollout |
| behaviour | `behavior/hit_rate` (tear hits / tears fired), `behavior/miss_share`, `behavior/shots_per_s`, `behavior/first_hit_s`, `behavior/no_hit_by_60s`, `behavior/longest_no_hit_s`, `behavior/camp_20s` (share with 20 s or more in one spot), `behavior/cells` (40 px cells visited), `behavior/bomb_use` |
| policy diagnostics | `train/entropy_<head>`; `aux/aim_ce`, `aux/aim_accuracy`, `aux/aim_accuracy_aligned`, `aux/aligned_share`, `aux/distance_mse`; `behavior/mode_aim_rate` (with an aligned target, how often the shoot head's arg-max is the aim label), `behavior/mode_approach_rate` (when farther than a cell, how often the move head's arg-max shortens the distance), `behavior/far_share`, `behavior/move_blocked_share`; `train/hit_advantage_gap` (mean advantage of hit steps minus the rest, in advantage standard deviations), `train/hit_step_share` |
| KL (with `--async-train`) | `train/kl_full`: the exact KL(π_proximal ‖ π_new) of the full distributions, summed over the heads; `train/ratio_outlier_share`: the share of samples with \|log ratio\| > 5 |
| other | `plr/*`, `sampler/graph_*`, `async/*`, `train/lag_*`, `train/credit_moved`, `train/credit_kept` (`combat-hitrate-fire`) |

**Which KL to watch.** `train/approx_kl` only looks at the sampled action. With several enemies, a few tied states
(several directions hit, and the policy flips between them with high confidence) can dominate it. `train/kl_full`
and `train/ratio_outlier_share` measure the whole distributions.

**`--kl-probe`.** A diagnostic that writes, per update, the 20 samples with the largest π_new / π_proximal to
`kl_probe.jsonl`. It forces host synchronisations and needs `--async-train`, which computes the proximal pass.

## Checkpoints

Every `--checkpoint-every` (10) completed PPO updates, whenever an evaluation is due, and at the end, a
checkpoint is written:

- `checkpoints/update-<updates:8>-step-<timesteps:12>-update/` (at the end, `-final`) holds `model.zip`
  (weights and optimizer), `continuation.pt.gz` (RNG state and the last frames), `state.json` (the
  configuration and counters) and `plr.json` with PLR.
- A checkpoint is written to a hidden directory and renamed when complete.
- `checkpoints/latest.json` names the newest one.

**`--warm-start DIR`** loads the weights only; the optimizer, counters, RNG and PLR start fresh. It is the way to
change the reward profile, and the usual way to move on to the next task of a curriculum.

- The observation layout must match, with one exception: one added player-token input, such as one more
  `combat` field, starts as a zero column.
- `migration.json` records what was loaded.

**`--resume DIR | checkpoints/latest.json`** continues a run into a new `--out`.

- It restores weights, optimizer, counters and RNG, and PLR from `plr.json`.
- Episodes restart fresh; the rooms in progress are not rebuilt.
- The reward profile must be the same.
- The environment and collection options, `--batch-size`, `--n-epochs`, `--ent-coef`, the auxiliary-loss
  options and a non-constant learning-rate schedule come from the new command line. `--n-steps`, `--gamma` and a
  constant learning rate stay those of the checkpoint.
- `game/hours_total` continues, while `game/hours_this_run` and the `--game-hours` budget count the new run only.

## Periodic evaluation

At every `--eval-every` (20) updates, the learner saves a checkpoint and starts `scripts/evaluate.py` as a
separate CPU process, so the learner keeps the GPU to itself.

- **Instances:** `--eval-instances` (2), on ports from `--port` − 200. It uses about 3 CPU cores.
- **Seeds:** `--eval-seeds-count` (64; 0 disables evaluation) held-out seeds from `--eval-seed-start`, through the
  run's task mixture (`--eval-mode mixture`). `--eval-mode arena --eval-seeds-file FILE` evaluates on arena
  seeds instead.
- **Policies:** first the greedy policy, then (`--eval-sampled`, on by default) the sampled one with
  `--sample-seed 0`. Each records `--eval-replays` (8) replays, and `evaluations/<checkpoint>/replays.html`
  shows both.
- **Game settings:** those of the checkpoint (deadline, invincibility, miss cap, target arena, block masks), from
  full health, and with the game's rules even when training used `--hurt-ends-episode`.
- **Skips:** an evaluation is skipped while Steam is down or while the previous evaluation still runs. The final
  checkpoint waits for a running evaluation to finish and is then evaluated.

Layout: `evaluations/<checkpoint>/{results.jsonl, meta.json, replays/, run.log, replays.html}`, and the sampled
policy in `evaluations/<checkpoint>/sampled/`.

## Manual evaluation

```bash
python -m abplus_gym.scripts.evaluate --checkpoint RUN/checkpoints/<checkpoint> \
    --tasks-file abplus_gym/catalog/<tasks>.json --seeds range:2147500000:200 \
    --out RUN/test --instances 6 --device cpu --replays 16
```

Each worker process owns one instance and a copy of the policy. The policy runs incrementally, as in training:
each new frame is encoded once, and the causal Transformer runs over the cached window.

| Flag | Default | Meaning |
|---|---|---|
| `--checkpoint DIR` | required | a checkpoint directory (the one holding `state.json`) |
| `--seeds` | required | `range:START:COUNT`, or a JSON file: a list, or `{"seeds": [{"seed": n}, ...]}` |
| `--out DIR` | required | results directory |
| `--tasks-file` | `none` | the room mixture; `none` plays the Monstro arena |
| `--target-from-tasks` | off | take the target arena from `--tasks-file` instead of the checkpoint's config. A tasks file without `target` evaluates a target-arena checkpoint in ordinary rooms |
| `--episode-seconds` | the checkpoint's | another deadline, also for the death cost of `combat-hitrate-hurt`, e.g. `180` for a checkpoint from 30 s target arenas evaluated in normal rooms |
| `--mortal` | off | damage on for a checkpoint trained invincible |
| `--block-moves` | off | the terrain masks for a checkpoint trained without them |
| `--stochastic`, `--sample-seed` | greedy, 0 | sample from the policy (seeded per episode seed) |
| `--instances` | 4 | game instances and worker processes |
| `--device` | `cuda` if available | the policy's device |
| `--replays N` | 0 | keep the raw observations of the first N seeds (`replays/seed-<seed>-<i>.jsonl.gz`) |
| `--repeat N` | 1 | play every seed N times (reproducibility check with the trajectory hash) |
| `--verify-steps N` | 0 | for the first N steps of an episode, compare the incremental policy with a full-window forward pass (`verify_max_logit_diff`) |
| `--limit N` | 0 | only the first N seeds |
| `--mode`, `--json-obs` | `exact`, binary | render mode; JSON observations |
| `--port`, `--name` | 27200, `beval` | ports and instance names; while a training run evaluates on its own ports (27200 with the default `--port`), pick others |
| `--torch-threads` | 1 | threads per worker |

**Outputs.**

- `meta.json` describes the evaluation.
- `results.jsonl` gets one line per episode, appended as episodes finish. A rerun skips the seeds that already
  finished, and retries errors.
- Each line has the outcome, frames, damage taken, behaviour statistics, `reward_v2` and the checkpoint's own
  reward ([rewards.md](rewards.md#logging-and-evaluation)), and a `trajectory` hash.
- The summary on stdout splits outcomes by task and by start bombs.

**Device.** Use `--device cpu` while training holds the GPU. Processes that share a busy GPU are time-sliced,
about 30 ms per inference step. On the CPU a step takes 7–9 ms on one lightly loaded thread, and about 12 ms with
6 workers busy.

**Test sets.** To evaluate a checkpoint of another tier on the target-arena test sets, add
`--target-from-tasks`:

- the detour seeds: `--tasks-file abplus_gym/catalog/mixture_target_tier4.json --seeds
  abplus_gym/catalog/eval_detour_seeds_tier4.json`;
- the trap starts: `--tasks-file abplus_gym/catalog/mixture_target_trap.json --seeds range:2147493000:24`.

## Replay viewer

```bash
python -m abplus_gym.scripts.replay_view OUT.html RUN_DIR=LABEL [RUN_DIR=LABEL ...] [--notes notes.json] [--title T] [--subtitle S]
```

Each `RUN_DIR` is an `evaluate.py --out` directory. The page is a single self-contained HTML file and draws the
recorded engine state step by step (one step = 1/15 s); nothing is re-simulated. It shows:

- the room grid;
- the player with its move and shot input;
- NPCs by name, tears, projectiles, bombs and creep;
- the door-blocking HP and the player's hearts over time.

Episodes of different runs with the same seed can be switched side by side. `notes.json` maps `"LABEL|SEED"` or
`"SEED"` to a note shown with the episode.

## Dashboard

```bash
python -m abplus_gym.scripts.dashboard --train-dir runs [--host 127.0.0.1] [--port 8790]
```

It is a live, read-only view of the runs under `--train-dir`, in the style of Weights & Biases. The server uses
only the standard library; the page loads uPlot from cdn.jsdelivr.net.

**What it reads.** Per run: `progress.csv`, `config.json`, `episodes.jsonl`,
`evaluations*/<checkpoint>/[sampled/]results.jsonl` and the evaluations' `replays.html`. Run and checkpoint names
must be plain directory names under the train directory. Nothing else is read, and nothing is written.

**What it shows.**

- A run list. The selected runs are overlaid, and each run keeps a fixed colour.
- Charts grouped by topic, with a choice of x axis (game hours, updates, wall clock), a debiased EMA smoothing
  over the faint raw values, and cursors synced across the charts.
- For the focused run: progress, speed, the estimated time left and the configuration.
- The evaluations per checkpoint (greedy and sampled) with links to their replay pages.
- The last 200 episodes.
- The machine's GPU, CPU, memory, disk and Steam state.

The page refreshes itself every 10, 20 or 60 s. The server reads the page file on every request, so page changes
need no restart.

**API.** `/api/runs`, `/api/run?run=R&since=N`, `/api/episodes?run=R&tail=N`, `/api/evals?run=R`, `/api/system`
and `/replay?run=R&eval=GROUP/CHECKPOINT`.

**Security.** The dashboard binds 127.0.0.1 by default and has no authentication. To view it from another
machine, tunnel the port (for example `ssh -L 8790:127.0.0.1:8790 <training host>`), or bind another address
only on a network you trust.

## Operations

### Steam client

**The requirement.** The game executable's DRM wrapper needs a running, logged-in Steam client at every process
start. Without one, it runs `steam.sh steam://run/250900` and exits.

- Instances that are already running are not affected.
- Every new start fails: the training start, instance recycling, relaunches after errors and evaluations.

**Symptoms.**

- An evaluation finishes 0 episodes.
- The instance's log (`$ABP_HOME/instances/<id>/stdout.log`) says `SteamAPI_IsSteamRunning() did not locate a
  running instance of Steam`.

**The check.** Once per rollout, the learner checks for the client (`steam_watch.py`): a process of the same user
named `steam` whose executable ends in `/ubuntu12_32/steam`. A client that runs but is signed out (for example
signed in on another machine) is not visible to this check. It shows up as failed instance starts instead.

**Alerts.**

- JSON events in the training log (`steam_down`, `steam_up`, `instance_start_failed`);
- `abplus/steam_ok` in `progress.csv`;
- a `STEAM_DOWN` file in the run directory while the client is down;
- a desktop notification (`notify-send`);
- the shell command in `$ABP_ALERT_CMD`, if set, with the message in `$ABP_ALERT_MESSAGE`. Set it before starting
  the training, for example to push to a phone:

  ```bash
  export ABP_ALERT_CMD='curl -s -d "$ABP_ALERT_MESSAGE" https://ntfy.sh/<your-topic>'
  ```

An alert goes out when the client stops, every 10 minutes while it stays down, and once when it is back. While
it is down, evaluations are skipped and instance recycles are deferred by 50 episodes. `evaluate.py` itself
exits with status 3 when no Steam client runs.

### Instance recycling

Each instance is replaced after `--recycle-episodes` (200; 0 = never) episodes, as a guard against slow memory
leaks ([engine/README.md](../engine/README.md)). The replacement happens in the background, while that instance
is the standby, so the batch does not wait.

- **Start before stop.** The new process starts under the instance's second identity: the name plus `x`, on the
  port plus 2 × `--envs`. The old process is stopped only once the new one serves the bridge (within 30 s). The
  old process gets SIGTERM, and SIGKILL if it has not exited after 20 s.
- **Failure.** A replacement that exits or does not come up counts in `abplus/instance_start_failures` and
  raises the `instance_start_failed` alert. The old process keeps playing, and the next attempt comes 50 episodes
  later.
- **No Steam.** Without a Steam client, the recycle is deferred (`abplus/recycle_deferrals`).
- **Successes** count in `abplus/instance_recycles`.

**Instance names and ports.** With `--name tr --port 27400` and N environments:

- worker i runs `tr<i>a` on 27400 + 2i and `tr<i>b` on 27401 + 2i;
- the second identities (`tr<i>ax`, `tr<i>bx`) use the next 2N ports;
- save data and logs live in `$ABP_HOME/instances/<name>/`.

### Errors

- **Failed step.** A step that fails in the engine or the bridge ends the episode as a truncation at the last
  good frame (outcome `error`, value bootstrapped). The instance is relaunched, and the worker continues with the
  standby. `abplus/worker_errors` counts these.
- **Failed standby reset.** It is retried up to 3 times, relaunching the instance each time.

### Stopping a run

Send SIGTERM to the learner process (`kill <pid>`), not Ctrl-C. A process started in the background (`nohup`,
`&`) ignores SIGINT, so Python never raises `KeyboardInterrupt`. After SIGTERM, the workers see their pipe close
and stop their own instances. Continue later with `--resume` from the last checkpoint.

## Worked example

This example trains a mortal player in the 202 positioning rooms (`mixture_positioning_rooms.json`) with
`combat-hitrate-miss`:

- `--no-invincible` makes the player take damage;
- `--hurt-ends-episode` ends an episode at the first damage.

It warm-starts from the final checkpoint of a target-arena run; drop that line to start from scratch, and add
`--block-moves` if the previous stage trained with it.

```bash
python -m abplus_gym.scripts.train --train --out runs/positioning-mortal \
    --warm-start "$(ls -d runs/tier8/checkpoints/*-final)" \
    --tasks-file abplus_gym/catalog/mixture_positioning_rooms.json \
    --reward-profile combat-hitrate-miss --no-invincible --hurt-ends-episode \
    --episode-seconds 180 --game-hours 100 \
    --sampler graph --async-train --envs 16
```

The profile's other defaults apply:

- no bombs;
- lineage mode 3;
- miss price 0.01 with a cap of 20;
- walking-distance potential 0.2 per cell;
- PLR over the 202 rooms;
- a 25% start randomisation of the player's health.

The log reports `task/normal/hurt_rate` next to the win and timeout rates. Periodic evaluations play 64 held-out
seeds under the game's rules, where the player can take several hits.

**Follow the run:**

```bash
python -m abplus_gym.scripts.dashboard --train-dir runs          # http://127.0.0.1:8790/
tail -f runs/positioning-mortal/progress.csv
```

**Evaluate the final checkpoint** on the final-test block, greedy and sampled:

```bash
CKPT=$(ls -d runs/positioning-mortal/checkpoints/*-final)
python -m abplus_gym.scripts.evaluate --checkpoint "$CKPT" \
    --tasks-file abplus_gym/catalog/mixture_positioning_rooms.json \
    --seeds range:2147500000:200 --out runs/positioning-mortal/test \
    --instances 6 --device cpu --replays 16
python -m abplus_gym.scripts.evaluate --checkpoint "$CKPT" \
    --tasks-file abplus_gym/catalog/mixture_positioning_rooms.json \
    --seeds range:2147500000:200 --out runs/positioning-mortal/test/sampled \
    --instances 6 --device cpu --replays 16 --stochastic --sample-seed 0
```

**Build one replay page** with both:

```bash
python -m abplus_gym.scripts.replay_view runs/positioning-mortal/test/replays.html \
    runs/positioning-mortal/test=greedy runs/positioning-mortal/test/sampled=sampled \
    --title "positioning rooms, mortal"
```

## Flag reference (`train.py`)

| Topic | Flags (defaults) |
|---|---|
| run | `--train`, `--out DIR` (required, new), `--game-hours H`, `--episodes N` (10⁹), `--seed` (1), `--device` (`cuda`), `--torch-threads` (2) |
| instances | `--envs` (16), `--chunks` (1), `--mode exact\|skip\|render` (`exact`), `--nice` (0), `--name` (`tr`), `--port` (27400), `--recycle-episodes` (200), `--json-obs` |
| task | `--tasks-file` (`abplus_gym/catalog/mixture_basement1.json`; `none` = arena only), `--task-weights arena=…,normal=…,boss=…`, `--room-sampling plr\|mixture` (`plr`), `--plr-beta` (1), `--plr-staleness` (0.3), `--plr-floor` (0.1) |
| episode | `--episode-seconds` (120; 180 for the hit-rate family), `--start-bombs` (`0.5:3`; `0` for the hit-rate family), `--boss-hp-prob` (0.5), `--boss-hp-min` (0.1), `--player-hp-prob` (0.25), `--player-hp-min` (3), `--invincible`/`--no-invincible`, `--hurt-ends-episode` |
| reward | `--reward-profile` (`combat-v5`), `--hit-hp` (5), `--align-coef` (0.2), `--time-cost-hit` (0.5), `--time-cost-miss` (2), `--miss-cost` (0.01), `--miss-cap` (20), `--lineage-mode 0-3`, `--no-death-cost` |
| PPO | `--n-steps` (1024), `--batch-size` (1024), `--n-epochs` (2), `--micro-batch` (256), `--segment-length` (32), `--learning-rate` (3e-4), `--lr-schedule` (`constant`), `--lr-final`, `--gamma` (0.9995), `--ent-coef` (0.003), `--ent-coef-heads`, `--aux-coef` (0.2), `--aux-distance-coef` (1), `--aux-balance` |
| collection | `--sampler graph\|eager` (`graph`), `--graph-check-every` (1024), `--async-train`, `--greedy-actors` (0), `--greedy-temperature` (0.25), `--block-moves`, `--kl-probe` |
| checkpoints, evaluation | `--checkpoint-every` (10), `--eval-every` (20), `--eval-seeds-count` (64), `--eval-seed-start` (2147490000), `--eval-instances` (2), `--eval-mode mixture\|arena`, `--eval-seeds-file`, `--eval-sampled`/`--no-eval-sampled`, `--eval-replays` (8), `--warm-start DIR`, `--resume DIR` |
