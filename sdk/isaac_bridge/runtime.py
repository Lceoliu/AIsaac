"""Create the Linux engine used by both the single and vector Gym."""
from contextlib import ExitStack
import json
import os
from pathlib import Path

from .abplus import ABP_HOME, FORK_ENV
from .abplus_goexplore import GxConfig, Instance
from .bench_profile import init_profile


def launch(name="gym", port=28100, *, native=False):
    """Start one private root. The caller owns it; close it after its environments."""
    runtime = ABP_HOME / "runtime" / "isaac.x64"
    if not runtime.is_file():
        raise FileNotFoundError(
            f"No AB+ Linux runtime at {runtime}. Mount the prepared runtime directory "
            "read-only at /game in Docker, or run sdk/engine/setup_runtime.sh on Linux."
        )
    os.environ.update(FORK_ENV)
    for key, val in {"ABP_FAST": "3", "ISAAC_RL_PU_SKIP": "1", "ABP_FORK_LITE": "1"}.items():
        os.environ.setdefault(key, val)
    os.environ.update(ISAAC_RL_LEAN_ITEMS="1", ISAAC_RL_VISIBLE_V3="2", ISAAC_RL_TRIGGER_ONCE="1")
    data = Path(__file__).resolve().parent / "data"
    cfg = GxConfig(bridge_lua=str(data / "abp_bridge.lua"), preload="", nice=0,
                   mode="render" if native else "exact", stub_list="" if native else str(ABP_HOME / "tools" / "stub_render_g.txt"), die_with_parent=True)
    tasks = data / "scaling_normal_rooms.json"
    raw = json.loads(tasks.read_text(encoding="utf-8"))
    spec = dict(name="normal", spec={k: raw[k] for k in ("weights", "normal", "boss")},
                target=raw.get("target"), seconds=180., tasks=str(tasks))
    profile = os.environ.get("ISAAC_ABP_FULL_PROFILE")
    instance = Instance("bench" + name if profile else name, port, cfg, spec)
    if profile:
        with ExitStack() as setup:
            setup.callback(instance.close)
            init_profile(instance, profile)
            setup.pop_all()
    return instance
