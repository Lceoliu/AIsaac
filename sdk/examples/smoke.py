"""Exercise real Linux AB+ roots. Run as a script, not in a notebook."""
from contextlib import closing
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import gymnasium as gym
import numpy as np

from isaac_bridge.batch_gym import IsaacBatch
from isaac_bridge.bench_profile import NO_408
from isaac_bridge.disk_pool import Scheduler, StatePool
from isaac_bridge.disk_state import Tape
from isaac_bridge.entry_pool import build_id
from isaac_bridge.isaac_gym import ENV_ID, decode
from isaac_bridge.runtime import launch


def single():
    with TemporaryDirectory() as folder:
        state = Path(folder) / "start.abps"
        with closing(launch("solo", 28110)) as root, gym.make(ENV_ID, instance=root) as env:
            obs, info = env.reset(options={"game_seed": 57})
            assert env.observation_space.contains(obs) and info["frames"] == 0
            assert decode(obs)["canvas"].shape == (16, 28, 5)
            env.step(3)
            tape = Tape.decode(env.unwrapped.save_state(state))
            game_obs = env.unwrapped.game.obs
            point = (len(tape.words), tape.frames, game_obs.room[5], game_obs.room[4],
                     build_id(game_obs), not game_obs.clear, tape.check)
            db = Path(folder) / "pool.db"
            with StatePool(db) as pool:
                pool.add(tape, "smoke", [point])
            child, initial, start = env.unwrapped.fork()
            with child:
                reference = child.step(10)
            assert start["steps"] == 0 and env.unwrapped.t == 1
        # The old root, game and child have all exited. Replay into another engine.
        with closing(launch("fresh", 28111)) as root, gym.make(ENV_ID, instance=root) as env:
            obs, info = env.reset(options={"state": state})
            assert info == start
            np.testing.assert_array_equal(obs["frame"], initial["frame"])
            actual = env.step(10)
            np.testing.assert_array_equal(actual[0]["frame"], reference[0]["frame"])
            assert actual[0]["length"] == reference[0]["length"] and actual[1:] == reference[1:]
            with StatePool(db, readonly=True) as pool, closing(Scheduler(pool, root)) as loader:
                address = pool.plan(1, seed=57)[0][0]
                with gym.make(ENV_ID, instance=root, scheduler=loader) as via_pool:
                    restored, _ = via_pool.reset(options={"address": address})
                    np.testing.assert_array_equal(restored["frame"], initial["frame"])
                    print("S4 OK | cold address", address)
            print("single OK | saved bytes", state.stat().st_size, "| live fork == fresh root replay", actual[4])


def batch():
    profile = NO_408 if os.getenv("ISAAC_ABP_FULL_PROFILE") else None
    starts = [{"game_seed": seed, "park": True} for seed in (57, 58)]
    with IsaacBatch(2, task="floor", horizon=2, profile=profile) as vec:
        initial, _ = vec.reset(options={"starts": starts})
        assert np.all(initial["length"] > 0)
        assert len(vec.save_states()) == 2
        vec.step_async(np.array([3, 0]))
        _, _, term, trunc, _ = vec.step_wait()
        assert not (term | trunc).any()
        _, _, term, trunc, info = vec.step(np.array([0, 3]))
        assert trunc.all() and not term.any()
        obs, _ = vec.reset(options={"reset_mask": term | trunc, "reuse": True})
        np.testing.assert_array_equal(initial["frame"], obs["frame"])
        print("batch OK | two timeouts, frames", info["frames"].tolist(), "| parked reset OK")
        vec.submit_reset({0: {"reuse": True}, 1: {"reuse": True}})
        finished = set()
        while vec.inflight:
            for i, r, term, trunc, meta in vec.receive(minimum=1):
                assert vec.observations["length"][i] > 0
                if r is None:
                    vec.submit_step([i], [3])
                else:
                    assert meta["steps"] == 1
                    finished.add(i)
        assert finished == {0, 1}
        print("stream OK | both slots reset, stepped and drained")


if __name__ == "__main__":
    single()
    batch()
