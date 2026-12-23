"""Offline interface checks: no game, engine, CUDA or weights."""
from importlib.resources import files
import gymnasium as gym
from isaac_bridge import __version__
from isaac_bridge.batch_gym import IsaacBatch
from isaac_bridge.disk_state import Tape
from isaac_bridge.isaac_gym import ENV_ID
from isaac_bridge.runtime import launch
from isaac_bridge.schema_v3 import VERSION, FRAME_BYTES, action_code, action_of_code


def main():
    data = files("isaac_bridge") / "data"
    assert all((data / f).is_file() for f in ("abp_bridge.lua", "scaling_normal_rooms.json"))
    with gym.make(ENV_ID, instance=None) as env:
        assert env.action_space.n == 720
        assert env.observation_space["frame"].shape == (FRAME_BYTES,) == (131072,)
        assert env.observation_space["length"].n == FRAME_BYTES + 1
        tape = Tape(57, 0, 0)
        for k in range(720):
            assert action_code(*action_of_code(k)) == k
            tape.append(k, k % 4 + 1)
        assert list(Tape.decode(tape.encode()).commands()) == list(tape.commands())
    print(f"SDK {__version__} | {ENV_ID} | visible-v3 {VERSION}/{FRAME_BYTES} | "
          f"{IsaacBatch.__name__} | 720 actions + ABPS round trip OK (offline, no engine)")


if __name__ == "__main__":
    main()
