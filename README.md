# isaac-abplus-gym

English | [简体中文](README.zh-CN.md)

![Platform](https://img.shields.io/badge/Platform-Linux%20x86--64-informational)
![Game](https://img.shields.io/badge/Game-Afterbirth%2B%20v1.06.T1-success)
![SDK](https://img.shields.io/badge/SDK-0.2.0-blue)
[![License](https://img.shields.io/badge/License-GPL--3.0-lightgrey)](LICENSE)

Gymnasium environments running on the **real Linux binary** of *The Binding of Isaac: Afterbirth+*—with a virtual clock, pixel-free rendering, live `fork()` branching, deterministic disk replay, and paired benchmark evaluation.

## Why This Exists

Try training RL on the actual *Binding of Isaac* binary and you hit four walls immediately:

1. **Locked to 30 ticks a second**: A hundred hours of game time takes a hundred real hours. Good luck iterating on rewards or hyperparameters.
2. **Most of the work draws pixels nobody reads**: Even headless, the render path hammers GL draw calls when your policy only wants entity lists and grid tiles.
3. **Slow resets, zero branching**: Want to test two actions from the exact same room frame, or fan out multiple rollouts mid-fight? The stock game doesn't give you snapshots or forks—you start over and wait.
4. **DIY simulators always drift**: Hand-rolled Python clones miss subtle enemy AI, tear physics, knockback, and room quirks. Your policy dominates the fake game and dies on contact with the real one.

**isaac-abplus-gym** leaves the real game logic untouched and replaces the clock, rendering output, and state lifecycle around it via `LD_PRELOAD` and an in-game Lua bridge:

- **Real engine, virtual clock, no pixels**: `sdk/engine/abp_turbo.c` injects a virtual clock and skips pixel generation while keeping the render loop and simulation trajectories identical to normal rendering.
- **Full `Discrete(720)` controls & `visible-v3` observations**: Move (`9`) × shoot (`5`) × bomb × active item × pill/card × drop as a single integer `0..719`. Observations come over a 131,072-byte `visible-v3` wire buffer (`Dict(frame, length)` in little-endian `float32`) containing only what the player can see—no internal RNG, seeds, or labels leaked to the policy.
- **Live POSIX `fork()` branching**: `env.unwrapped.fork()` spawns an independent child process directly from the running game with cold takeover semantics (keeps game state, resets segment timer/reward ledger/horizon; your model clears its own RNN/KV state).
- **`.abps` disk snapshots & S4 SQLite pools**: ABPS v1 records deterministic action tapes (seed, character, replay parameters, inputs, interventions, frame count, and state witness—not bulky RAM dumps). On cold restore it replays the prefix and raises `StateMismatch` if anything diverges. `StatePool` and `Scheduler` sit on SQLite to balance sampling across floors/builds/runs and reuse live prefixes.
- **Vectorized & streaming batches (`IsaacBatch`)**: Wraps Gymnasium `AsyncVectorEnv` with `spawn` and shared observation memory. Keep a slot's live anchor with `park=True` and jump back with `reuse=True`, or switch to non-blocking streaming (`submit_reset` / `receive` / `submit_step`) so fast rooms don't sit around waiting for slow ones.
- **Paired evaluation (`IsaacBench v1`)**: `isaac_bridge.late_eval` runs your policy head-to-head against the fixed `patrol` baseline from identical anchors (`IsaacBench/ABP-Late-v1` and `IsaacBench/ABP-Natural-v1`), then lets anyone re-run the recorded actions with `--verify` to confirm outcomes match.

> [!TIP]
> **SDK 0.2.0 (`isaacrl-abp`) vs. legacy 0.1.0 (`abplus_gym`)**
> - Install from `sdk/` (or use the Docker image below) for the current **720-action** interface (`isaacrl-abp==0.2.0`, Gymnasium ID `IsaacRL/ABP-v0`, obs wire `visible-v3 / 2026111803`, eval spec `IsaacBench v1`).
> - Installing from the repository root gives you the legacy **180-action** `abplus_gym` package and its GPU PPO baseline. Don't mix the two packages or add another checkout's `isaac_bridge` to the same virtualenv.

## Quick Start (SDK 0.2.0)

### Docker: two-step check

On Linux/amd64, load the release image archive or build it locally from the repo root (where `Dockerfile`, `sdk/`, and `docs/` live):

```bash
docker load -i isaacrl-abp-0.2.0-linux-amd64.tar.gz
# or build from source:
# docker build --platform linux/amd64 -t isaacrl/abp:0.2.0 .

IMAGE=isaacrl/abp:0.2.0
docker run --rm --network=none "$IMAGE"
```

The default command does not launch the game. Expect:

```text
... 720 actions + ABPS round trip OK (offline, no engine)
```

Next, mount **your own prepared AB+ runtime directory** read-only and run the live smoke test:

```bash
RUNTIME="$HOME/isaac-abplus/runtime"
RUN=(docker run --rm --init --network=none --read-only
     --tmpfs /tmp:rw,exec,size=512m,mode=1777 --shm-size=256m
     --cap-drop=ALL --security-opt=no-new-privileges
     --mount "type=bind,src=$RUNTIME,dst=/game,readonly")
"${RUN[@]}" "$IMAGE" python3 smoke.py
```

If everything checks out, you'll see `S4 OK`, `single OK`, `batch OK`, and `stream OK` in order—testing cold `.abps` restore after killing the original game and fork, S4 SQLite scheduling, two-slot `IsaacBatch` timeout + parked-anchor reuse, and streaming submit/receive.

### Linux source install

On a clean Linux x86-64 machine (Python 3.10–3.12, `gcc`, glibc headers, OpenGL/Mesa, OpenAL, and an X display):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./sdk
python sdk/examples/check_api.py

export ABP_HOME="$HOME/isaac-abplus"
bash sdk/engine/setup_runtime.sh --home "$ABP_HOME" --game-dir "/absolute/path/to/Afterbirth+"
python sdk/examples/smoke.py
```

`sdk/engine/setup_runtime.sh` copies your game into `$ABP_HOME/runtime`, verifies the binary build, injects the Lua bridge hook into that **copy**, and compiles the native tools into `$ABP_HOME/tools`. It leaves your original install untouched and won't overwrite an existing `runtime/`.

### Minimal Python example

```python
from contextlib import closing
import gymnasium as gym
from isaac_bridge.isaac_gym import ENV_ID, decode  # registers IsaacRL/ABP-v0 on import
from isaac_bridge.runtime import launch
from isaac_bridge.schema_v3 import action_code

with closing(launch("solo", 28100)) as root, \
     gym.make(ENV_ID, instance=root, task="floor", horizon=512) as env:
    obs, info = env.reset(options={"game_seed": 57})
    print(decode(obs)["P"].shape, info["schema"])
    action = action_code(3, 1, 0, 0, 0)  # move right, shoot up
    obs, reward, terminated, truncated, info = env.step(action)
    if not (terminated or truncated):
        state = env.unwrapped.save_state()  # ABPS bytes (pass a path to also write disk)
        child, initial, start_info = env.unwrapped.fork()
        with child:
            a = child.step(10)
        restored, _ = env.reset(options={"state": state})
        b = env.step(10)
```

> [!WARNING]
> **What is and isn't supported**
> - **Unofficial.** This project is not affiliated with Nicalis, Inc. or Edmund McMillen.
> - **No game assets included.** Neither this repo nor the Docker image contains game files, a Steam client or credentials, personal saves, unlock profiles, evaluation packs, trainers, or model weights.
> - **Exact build required.** Native hooks target **Linux x86-64 Afterbirth+ v1.06.T1 (Steam build 22878971)** only. Windows `.exe`, Repentance, and Repentance+ will not work. Your mounted `/game` must contain `isaac.x64`, `lib64/`, and `resources/` with the `ABP_LUA` loader hook in `resources/scripts/main.lua`. If your copy requires a live desktop Steam session to launch, run it on that host instead of an isolated container.
> - **CPU-only base image.** The Docker image ships Python 3.10, Gymnasium 1.2.3, NumPy 1.26.4, Xvfb, Mesa software GL, `libabp_turbo.so`, the Lua bridge, the SDK, and examples—no PyTorch, no CUDA, no network ports. Default user is `10001:10001`, so mounted game files must be readable and `isaac.x64` executable.

## SDK 0.2.0 Docs & Examples

Start with **[docs/gym.md](docs/gym.md)** for the full guide: single-env lifecycle, `visible-v3` field specs, reward formula, sync/streaming `IsaacBatch`, S4 `StatePool`/`Scheduler`, and `IsaacBench v1` (`late_eval` + `--verify`).

- Offline contract check: [`sdk/examples/check_api.py`](sdk/examples/check_api.py)
- Live end-to-end smoke test (save/restore, fork, S4, batch, streaming): [`sdk/examples/smoke.py`](sdk/examples/smoke.py)
- Example policy adapter (fixed patrol baseline for wiring checks): [`sdk/examples/agent.py`](sdk/examples/agent.py)
- Core modules: [`schema_v3.py`](sdk/isaac_bridge/schema_v3.py) · [`isaac_gym.py`](sdk/isaac_bridge/isaac_gym.py) · [`batch_gym.py`](sdk/isaac_bridge/batch_gym.py) · [`disk_pool.py`](sdk/isaac_bridge/disk_pool.py) · [`late_eval.py`](sdk/isaac_bridge/late_eval.py) · [`late_suite.py`](sdk/isaac_bridge/late_suite.py)

<details>
<summary>Legacy 0.1.0: <code>abplus_gym</code> (180 actions + GPU PPO baseline)</summary>

The original 0.1.0 package stays intact at the repository root. It exposes a **180-action** interface (`move 9 × shoot 5 × bomb × active`), up to 256 visible entities + `7×9×15` terrain + 64-frame history, Basement I room catalogs (495 normal / 77 boss), 202 positioning rooms, aiming curriculum tiers 1–8, a mortal dodging arena, the Monstro arena, and a `GpuMaskablePPO` baseline (Transformer policy, CUDA-graph sampler, Prioritized Level Replay, HTML replay viewer, and read-only training dashboard).

Recorded baseline throughput on Linux: roughly 4,500–7,000 logic frames/s per core on a single instance, and about 80× real time with 16 envs (32 game instances) — around 40 minutes for 50 game hours on a 16-core machine with one GPU.

**Extra requirements:** a running, logged-in Steam client, Python ≥ 3.10, X display, `gcc`, and a CUDA GPU for PPO training (evaluation runs on CPU too).

```bash
pip install -e ".[baseline]"      # or `pip install -e .` for the env alone
engine/setup_runtime.sh           # prepares ~/isaac-abplus/runtime (see engine/README.md)
python examples/random_agent.py --episodes 3
```

Training, evaluation, replays, and dashboard:

```bash
# Tier 1: one Horf in rock-free rooms, invincible, 30 s episodes
python -m abplus_gym.scripts.train --train --out runs/tier1 \
  --tasks-file abplus_gym/catalog/mixture_target_horf.json --room-sampling mixture --episode-seconds 30 \
  --game-hours 40 --reward-profile combat-hitrate-miss --miss-cost 0.01 --miss-cap 20 --align-coef 1.0 \
  --aux-coef 1.0 --aux-distance-coef 0 --aux-balance --sampler graph --async-train \
  --envs 16 --eval-instances 6 --eval-replays 8

python -m abplus_gym.scripts.evaluate --checkpoint runs/tier1/checkpoints/<checkpoint> \
  --tasks-file abplus_gym/catalog/mixture_target_horf.json --seeds range:2147490000:64 \
  --out runs/tier1/eval --instances 6 --device cpu --replays 16
python -m abplus_gym.scripts.replay_view runs/tier1/eval/replays.html runs/tier1/eval=greedy
python -m abplus_gym.scripts.dashboard --train-dir runs     # http://127.0.0.1:8790/ (read-only, no auth)

python -m unittest discover -s tests                       # legacy unit tests, no game required
```

Docs: [environment.md](docs/environment.md) · [rewards.md](docs/rewards.md) · [training.md](docs/training.md) · [bridge.md](docs/bridge.md) · [engine/README.md](engine/README.md)

</details>

## Repository Layout

| Path | Content |
| --- | --- |
| `sdk/isaac_bridge/` | **SDK 0.2.0** (`isaacrl-abp`): `IsaacRL/ABP-v0`, `visible-v3`, `IsaacBatch`, ABPS v1, S4 `StatePool`/`Scheduler`, `IsaacBench v1` (`late_eval` / `late_suite`) |
| `sdk/engine/` | 0.2.0 native layer (`abp_turbo.c`, `abp_v3_native.c`, headers, GL lists, `setup_runtime.sh`, `run_instance.sh`) |
| `sdk/examples/` | `check_api.py`, `smoke.py`, `agent.py` |
| `Dockerfile` | CPU-only Linux/amd64 image for SDK 0.2.0 and `IsaacBench v1` |
| `docs/gym.md` | Full SDK 0.2.0, Docker, S4, and `IsaacBench v1` guide |
| `abplus_gym/` | Legacy 0.1.0 env (180 actions), catalogs, Lua bridge (`mod/`), `GpuMaskablePPO` baseline, `scripts/` |
| `engine/` | Legacy 0.1.0 `abp_turbo.c`, GL lists, setup/launch scripts, [engine/README.md](engine/README.md) |
| `examples/` | Legacy 0.1.0 [`random_agent.py`](examples/random_agent.py) |
| `tools/` | [`room_catalog.py`](tools/room_catalog.py) for probing rooms from the live engine |
| `docs/` | Legacy docs: `environment.md`, `rewards.md`, `training.md`, `bridge.md` |
| `tests/` | Legacy unit tests (no game needed) |

## License

GPL-3.0; see [LICENSE](LICENSE). *The Binding of Isaac* and its assets belong to their owners. This project only interacts with a copy of the game you own.
