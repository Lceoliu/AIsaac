# Engine layer

The environment runs the unmodified game binary. Two things make it usable for reinforcement learning:

- the bridge mod, `abplus_gym/mod/abp_bridge.lua`, which runs inside the game's Lua API;
- `abp_turbo`, an `LD_PRELOAD` library that controls the frame loop in memory.

Nothing on disk is patched except one hook appended to the runtime copy's `main.lua`. The game still checks
for a running Steam client at every start.

**Supported build:** The Binding of Isaac: Afterbirth+ v1.06.T1 for Linux, Steam build 22878971, `isaac.x64`
sha256 `4cf33d83b79338bf4b302a3d8b554d88a96c017c0a7bec0deb625bbaac1f0f15`. `abp_turbo` patches fixed
addresses of this build and refuses to patch when the bytes differ.

## Setup

```bash
engine/setup_runtime.sh [--game-dir "<Steam library>/steamapps/common/The Binding of Isaac Rebirth"] [--home ~/isaac-abplus]
```

The script builds the installation `$ABP_HOME` (default `~/isaac-abplus`), which holds three directories:

| Directory | Content |
|---|---|
| `runtime/` | a copy of your game directory. The Steam directory is only read. `resources/scripts/main.lua` gets the hook that runs `dofile(os.getenv("ABP_LUA"))` when the game starts with `--luadebug`; the original is kept as `main.lua.orig`. |
| `tools/` | `libabp_turbo.so` (built with gcc), `null_render_e.txt`, `stub_render_f.txt`, `run_instance.sh` |
| `instances/<id>/` | per-instance save data: its own `XDG_DATA_HOME` and `options.ini` (muted, 480×270 window, no VSync, SteamCloud and mods off) |

The mods directory of every instance is a plain file, so the Workshop sync cannot copy subscribed mods in. The
bridge is loaded through `ABP_LUA` instead. Set `ABP_HOME` in the environment if you install elsewhere.

**Runtime requirements**
- a running Steam client that is logged in;
- an X display, because the game needs a window and a GL context even when nothing is drawn. From an ssh
  session, export `DISPLAY` and `XAUTHORITY` of the logged-in desktop session. `run_instance.sh` tries
  `/run/user/$UID/gdm/Xauthority` when `XAUTHORITY` is unset.

## What `abp_turbo` does

The switches are environment variables, set by `abplus.launch_abplus` from the mode:

| Variable | Effect |
|---|---|
| `ABP_TURBO=1` | **Virtual clock.** Time reads made by game code see a frozen clock. It advances by exactly one loop period (1/60 s) when the frame limiter sleeps, and the sleep returns at once, so the game runs as fast as the CPU allows. Other threads (Steam, audio, GL driver) keep real time. |
| `ABP_RENDER_EVERY=N` | Renders every Nth loop iteration; 0 never renders. |
| `ABP_NULLGL=1`, `ABP_NULLGL_LIST` | **Null drawing.** GL calls that only produce pixels (draws, clears, uploads, blits, swaps) become no-ops. The window, context, objects, state and queries stay real. |
| `ABP_STUB_LIST` | Functions that only prepare pixels return at once (render-lite). |
| `ABP_X11CACHE=1` | Window-attribute replies are served from the first real reply, which saves one X round trip per frame. |
| `getenv("ABP_RESEED:<n>")` | Called from game code (the bridge), it reseeds the game's global MT19937 with `n`. Episode resets use it to be reproducible. |
| `ABP_FIXED_TIME=N` | `time()` returns N and the clock starts at N s, so two runs with the same inputs can be compared frame by frame. |
| `ABP_STATS`, `ABP_PROF` | Per-second counters and a sampling profiler of the main thread. |

**Modes of `launch_abplus(mode=...)`**

| Mode | What runs | Equivalence |
|---|---|---|
| `exact` (default, render-lite) | the render path runs, pixels are not produced | trajectories identical to real rendering, at about 80% of `skip`'s speed |
| `skip` | the render path is skipped | faster, but not frame-by-frame identical (some game logic runs inside rendering) |
| `render` | real rendering at turbo speed | for visual inspection |

**Speed:** one instance runs about 4,500–7,000 logic frames per second per core, and 43,000–47,000 frames/s
on an 8-core / 16-thread CPU. The game is CPU-bound, with about 270 MiB of RAM per instance. The PPO baseline
reaches about 80× real time: 16 environments with 32 instances on a 16-core machine and one GPU.

**Instance recycling:** a stubbed function (`apply_frame_images`) once caused a slow memory leak.
`stub_render_f.txt` explains why that function must stay unstubbed. The training workers still restart each
instance every 200 episodes as a guard.

## Legal

This repository contains no game files. You need your own copy of The Binding of Isaac: Rebirth with the
Afterbirth+ DLC on Steam for Linux. The project is not affiliated with or endorsed by Nicalis, Inc. or Edmund
McMillen.
