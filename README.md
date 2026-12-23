# AIsaac

English | [简体中文](README.zh-CN.md)

![Platform](https://img.shields.io/badge/Platform-Linux%20x86--64-informational)
![Game](https://img.shields.io/badge/Game-Afterbirth%2B%20v1.06.T1-success)
![SDK](https://img.shields.io/badge/SDK-0.2.0-blue)
[![License](https://img.shields.io/badge/License-GPL--3.0-lightgrey)](LICENSE)

Reinforcement learning Gymnasium environment and paired benchmark runner built on the native Linux engine of *The Binding of Isaac: Afterbirth+*—with virtual-clock acceleration, pixel-free rendering, live `fork()` branching, deterministic disk restore points, and streaming multi-process batching.

## What We Do

Running reinforcement learning directly on the stock Windows build of *The Binding of Isaac* hits these bottlenecks:

1. **Locked to 30 Ticks/s**: The engine ties gameplay logic to real time (30 logic ticks/s inside a 60 Hz frame loop). At stock speed, a single run takes at least half an hour.
2. **GL Rendering Overhead**: Even when a policy doesn't need pixels at all, the stock engine still rasterizes frames, uploads textures, and swaps buffers every tick, burning significant CPU and GPU cycles.
3. **No Snapshot or Restore Support**: Seeds can only restart a run from the first floor. There is no way to freeze a room, branch two different actions from the same frame for comparison, or save a mid-run state for reproduction and benchmarking.
4. **Re-implementations Drift from Real Physics**: Hand-written Python/Rust simulators inevitably diverge from the real engine's enemy AI, tear physics, hitbox quirks, item synergies, and room-transition edge cases.

**AIsaac** leaves the unmodified Linux `isaac.x64` binary in charge of the full simulation and wraps control and acceleration around it:

- **Virtual Clock & Render-Lite (`abp_turbo.c` + `abp_bridge.lua`)**: An `LD_PRELOAD` library ([`sdk/engine/abp_turbo.c`](sdk/engine/abp_turbo.c)) intercepts the main thread's clock reads and skips pixel output while keeping the render path intact, paired with an in-game Lua bridge ([`sdk/isaac_bridge/data/abp_bridge.lua`](sdk/isaac_bridge/data/abp_bridge.lua)). Trajectories match normal rendering without paying for pixels or waiting on real time.
- **Strict Visible-Only Contract (`IsaacRL/ABP-v0`)**: `Discrete(720)` actions (`move × shoot × bomb × item × pill × drop`) and a fixed 131,072-byte `visible-v3` binary observation buffer (`canvas`, `minimap`, `P`, `local`, `E`, `N`, `S`). **No maphack or privileged peeking**—no RNG state, seeds, or hidden floor-map internals leak into the policy input.
- **Live POSIX `fork()` Branching**: Split a running game into independent branches at any living decision step. Game state stays intact while each child gets cold-takeover semantics—its own zeroed step counter, reward ledger, and horizon budget—so counterfactual rollouts start cleanly from the exact same instant.
- **Deterministic `.abps` Tapes & S4 Pool**: Disk saves ([`disk_state.py`](sdk/isaac_bridge/disk_state.py)) record only the seed, inputs, interventions, frame count, and a state witness verified on cold cross-process restore. [`StatePool` & `Scheduler`](sdk/isaac_bridge/disk_pool.py) index tapes in SQLite and reuse shared prefixes across same-seed requests.
- **Non-Blocking Batching (`IsaacBatch`)**: Built on Gymnasium's `AsyncVectorEnv` (`spawn` + shared memory, auto-reset off) with `park=True`/`reuse=True` live anchors. Alongside synchronous `step()`/`reset()`, streaming `submit_reset()` / `receive()` / `submit_step()` decouple slow cold replays from fast slots so one resetting worker never stalls the batch.
- **Paired Benchmark (`IsaacBench v1`)**: [`isaac_bridge.late_eval`](sdk/isaac_bridge/late_eval.py) runs your policy and a fixed patrol baseline from the exact same room anchor in isolated containers, reporting donor/seed-clustered bootstrap confidence intervals, plus `--verify` to deterministically replay both arms' recorded action logs.

## Quick Start (SDK 0.2.0)

### Docker (Two-Step Check)

On Linux/amd64, load a distributed image or build locally from the repository root:

```bash
docker load -i isaacrl-abp-0.2.0-linux-amd64.tar.gz
# or build locally from the repo root:
# docker build --platform linux/amd64 -t isaacrl/abp:0.2.0 .

IMAGE=isaacrl/abp:0.2.0
docker run --rm --network=none "$IMAGE"
```

The default command never starts the game. Seeing `720 actions + ABPS round trip OK (offline, no engine)` confirms registration, action encoding/decoding, bundled data files, and ABPS round-trip serialization.

Then mount your prepared `runtime/` directory read-only to verify against the real engine:

```bash
RUNTIME="$HOME/isaac-abplus/runtime"
docker run --rm --init --network=none --read-only \
  --tmpfs /tmp:rw,exec,size=512m,mode=1777 --shm-size=256m \
  --cap-drop=ALL --security-opt=no-new-privileges \
  --mount "type=bind,src=$RUNTIME,dst=/game,readonly" \
  "$IMAGE" python3 smoke.py
```

A passing run prints `S4 OK`, `single OK`, `batch OK`, and `stream OK`—killing the original root and child processes midway, replaying from `.abps` into a fresh engine, verifying observation and next-step equality, and exercising dual-slot parked reuse and streaming dispatch.

### Linux Source Install

Requires Python 3.10–3.12, GCC, glibc headers, Mesa/OpenGL, OpenAL, and an X display:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./sdk
python sdk/examples/check_api.py

export ABP_HOME="$HOME/isaac-abplus"
bash sdk/engine/setup_runtime.sh --home "$ABP_HOME" --game-dir "/absolute/path/to/Afterbirth+"
python sdk/examples/smoke.py
```

[`sdk/engine/setup_runtime.sh`](sdk/engine/setup_runtime.sh) copies your game directory to `$ABP_HOME/runtime`, verifies the executable checksum, patches only the copy's `resources/scripts/main.lua` with the `ABP_LUA` hook (keeping `main.lua.orig`), and compiles `libabp_turbo.so`. It leaves your Steam directory untouched.

### Minimal Python Example

```python
from contextlib import closing
import gymnasium as gym
from isaac_bridge.isaac_gym import ENV_ID, decode  # registers on import
from isaac_bridge.runtime import launch
from isaac_bridge.schema_v3 import action_code

with closing(launch("solo", 28100)) as root, \
     gym.make(ENV_ID, instance=root, task="floor", horizon=512) as env:
    obs, info = env.reset(options={"game_seed": 57})
    print(decode(obs)["P"].shape, info["schema"])
    action = action_code(3, 1, 0, 0, 0)  # move right, shoot up
    obs, reward, terminated, truncated, info = env.step(action)
    if not (terminated or truncated):
        state = env.unwrapped.save_state()   # ABPS bytes (or pass a path)
        child, initial, start_info = env.unwrapped.fork()
        with child:
            a = child.step(10)
        restored, _ = env.reset(options={"state": state})
        b = env.step(10)
```

Close in order: branch → scheduler (if used) → root instance. `env.close()` does not terminate `root`.

> [!TIP]
> **SDK 0.2.0 (`./sdk`) vs. Legacy 0.1.0 (repo root)**
> - Install from `./sdk` (`pip install ./sdk`) for **`isaacrl-abp==0.2.0`**, which registers `IsaacRL/ABP-v0` with **720 actions** and `visible-v3` observations.
> - Installing from the repository root (`pip install .`) installs the original **`abplus_gym` 0.1.0** package with **180 actions**. Keep the two separate, and do not add another worktree's `isaac_bridge` onto `PYTHONPATH`.

> [!WARNING]
> **Requirements & Legal Notice**
> - **Exact build required**: Afterbirth+ **v1.06.T1 for Linux x86-64** (Steam build `22878971`, `isaac.x64` SHA-256 `4cf33d83b79338bf4b302a3d8b554d88a96c017c0a7bec0deb625bbaac1f0f15`). `abp_turbo` checks bytes at fixed offsets and refuses to patch other builds; Windows executables, Repentance, and Repentance+ are not supported.
> - **Unofficial project**: Not affiliated with or endorsed by Nicalis, Inc. or Edmund McMillen. Neither this repository nor the Docker image contains game binaries, assets, Steam credentials, save files, benchmark packs, or model weights.
> - **Container runtime**: The base image is CPU-only (no CUDA, no exposed ports) and runs as `10001:10001`. Your mounted `/game` directory must be readable and `isaac.x64` executable. If your game copy requires a desktop Steam session, run natively where you are signed in.

## Documentation & Examples

- Full SDK guide (Chinese): [docs/gym.md](docs/gym.md) — lifecycle, `visible-v3` fields, reward formula, `IsaacBatch`, S4 pools, and FAQ
- Paired evaluation protocol: [IsaacBench v1](docs/gym.md#benchmark) (`isaac_bridge.late_eval` & `--verify`)
- Runnable examples:
  - [sdk/examples/check_api.py](sdk/examples/check_api.py) — offline interface, 720-action bijection, and ABPS check
  - [sdk/examples/smoke.py](sdk/examples/smoke.py) — end-to-end engine, live fork, disk replay, S4, batch, and streaming check
  - [sdk/examples/agent.py](sdk/examples/agent.py) — deterministic patrol baseline implementing `act_batch(obs, ids, first)`
- Core SDK modules:
  - [isaac_gym.py](sdk/isaac_bridge/isaac_gym.py) — `IsaacRL/ABP-v0` registration, rewards, and termination
  - [batch_gym.py](sdk/isaac_bridge/batch_gym.py) — `IsaacBatch` synchronous and streaming vector env
  - [schema_v3.py](sdk/isaac_bridge/schema_v3.py) — `visible-v3` specs (`P_SPEC`, `E_SPEC`, `N_SPEC`, `S_SPEC`) and action codecs
  - [disk_state.py](sdk/isaac_bridge/disk_state.py) — `.abps` action-tape format and `StateMismatch` checks
  - [disk_pool.py](sdk/isaac_bridge/disk_pool.py) — SQLite `StatePool` and prefix-reusing `Scheduler`
  - [late_eval.py](sdk/isaac_bridge/late_eval.py) / [late_suite.py](sdk/isaac_bridge/late_suite.py) — paired runner and cluster-bootstrap scoring
  - [runtime.py](sdk/isaac_bridge/runtime.py) — root instance lifecycle launcher

<details>
<summary>Legacy 0.1.0 (<code>abplus_gym</code> — 180-action env &amp; PPO baseline)</summary>

The repository root still ships the original `isaac-abplus-gym==0.1.0` package ([`pyproject.toml`](pyproject.toml)) with a 180-action interface and the `GpuMaskablePPO` training baseline.

```bash
pip install -e ".[baseline]"
python -m unittest discover -s tests -v
```

Train on the 202 positioning rooms (warm-started example from [docs/training.md](docs/training.md#worked-example)):

```bash
python -m abplus_gym.scripts.train --train --out runs/positioning-mortal \
  --warm-start "$(ls -d runs/tier8/checkpoints/*-final)" \
  --tasks-file abplus_gym/catalog/mixture_positioning_rooms.json \
  --reward-profile combat-hitrate-miss --no-invincible --hurt-ends-episode \
  --episode-seconds 180 --game-hours 100 \
  --sampler graph --async-train --envs 16
```

Follow training or evaluate a checkpoint:

```bash
python -m abplus_gym.scripts.dashboard --train-dir runs
python -m abplus_gym.scripts.evaluate --checkpoint "$CKPT" \
  --tasks-file abplus_gym/catalog/mixture_positioning_rooms.json \
  --seeds range:2147500000:200 --out runs/positioning-mortal/test \
  --instances 6 --device cpu --replays 16
```

Legacy docs: [environment.md](docs/environment.md) · [rewards.md](docs/rewards.md) · [training.md](docs/training.md) · [bridge.md](docs/bridge.md) · [engine/README.md](engine/README.md) · [examples/random_agent.py](examples/random_agent.py)

</details>

## Repository Layout

| Path | Description |
| --- | --- |
| [`sdk/`](sdk/pyproject.toml) | `isaacrl-abp==0.2.0` package (`isaac_bridge`), native `abp_turbo.c` / `abp_v3_native.c`, setup script, and examples |
| [`Dockerfile`](Dockerfile) | CPU-only Linux/amd64 container image (`isaacrl/abp:0.2.0`) running as `10001:10001` |
| [`docs/`](docs/gym.md) | SDK 0.2.0 guide (`gym.md`) and legacy 0.1.0 reference docs |
| [`abplus_gym/`](abplus_gym/) | Legacy 0.1.0 180-action env, `GpuMaskablePPO` baseline, scripts, and room catalogs |
| [`engine/`](engine/README.md) | Legacy 0.1.0 engine setup scripts, `abp_turbo.c`, and render-lite symbol lists |
| [`examples/`](examples/random_agent.py) | Legacy 0.1.0 random agent example |
| [`tests/`](tests/) | Unit tests runnable without game binaries (`python -m unittest discover -s tests -v`) |
| [`tools/`](tools/) | Room catalog utility (`room_catalog.py`) |

---

Released under [GPL-3.0](LICENSE). Unofficial project; no game data, Steam files, saves, or model weights are distributed here.
