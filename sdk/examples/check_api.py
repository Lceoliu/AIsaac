"""Offline interface checks: no game, engine, CUDA or weights."""
from importlib.resources import files
import gymnasium as gym
from isaac_bridge import __version__
from isaac_bridge.batch_gym import IsaacBatch
from isaac_bridge.disk_state import Tape
from isaac_bridge.isaac_gym import ENV_ID
from isaac_bridge.runtime import launch
from isaac_bridge.schema_v3 import VERSION, FRAME_BYTES, action_code, action_of_code


def full_contract():
    """Cross-version round trip. Not a Rep+ runtime test."""
    from isaac_bridge import schema_full as F
    from isaac_bridge.isaac_gym import decode
    import numpy as np

    p = np.zeros((2, 192))
    p[:, 64] = F.BACKENDS['rep_plus'][1]
    entities = np.zeros((1024, 64))
    entities[:, :3] = [9001, 301, 65537]
    inventory = np.zeros((513, 8))
    inventory[:, 0] = np.arange(513) % 2
    inventory[:, 1] = np.arange(220, 733)
    inventory[:, 2:4] = [41, 1]
    slots = np.zeros((36, 24))
    slots[:, 0] = 1
    slots[:, 1] = F.SLOT_FAMILY['trinket']
    slots[:, 2] = np.arange(len(slots))
    slots[:, 3:5] = [189, 1]
    slots[:, [8, 13]] = 1
    fields = dict(canvas=np.zeros((16, 28, 5)), minimap=np.zeros(169), P=p,
                  local=np.zeros((2, 9, 9, 5)), E=entities, N=inventory, S=slots,
                  grid_visual=np.zeros((16, 28, 2)), resources=np.full((13, 13), -1))
    fields['minimap'][1:4] = 3
    fields['resources'][0, 3] = F.ICON_BITS['heart'] | (F.HEART_ICONS.index('soul') << 11)
    fields['resources'][0, 1:3] = [0, F.ICON_BITS['battery'] | F.ICON_BITS['key']]
    frame = F.pack('rep_plus', **fields)
    assert len(frame) > FRAME_BYTES
    obs = dict(frame=frame, length=len(frame))
    with gym.make(ENV_ID, instance=None, observation='full') as env:
        assert env.observation_space.contains(obs)
    # The viewer must work from an installed wheel without a game, Tk or Pillow.
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from isaac_bridge.replay import Trace
    with TemporaryDirectory() as tmp:
        trace = Trace(label="</script>").start(obs, {"frames": 0})
        trace.step(18, obs, 0., False, True, {"frames": 4})
        target = trace.html(Path(tmp) / "room.html")
        html = target.read_text(encoding="utf8")
        assert "function mount(" in html and "function draw(" in html
        assert r"\u003c/script>" in html and trace.rows[0]["action"] == 18
    got = decode(obs)
    for name, field in fields.items():
        np.testing.assert_array_equal(got[name], field)
    known, icons = F.resource_planes(got['resources'])
    assert known.sum() == 3 and not icons[~known].any() and icons.sum() == 3
    hearts, chests = F.resource_variants(got['resources'])
    assert F.HEART_ICONS[hearts[0, 3]] == 'soul' and not chests.any()
    assert icons[0, 2, F.ICONS.index('battery')]
    with np.testing.assert_raises(ValueError):
        F.unpack(frame[:-4])
    with np.testing.assert_raises(ValueError):
        F.pack('abplus', **fields)
    with np.testing.assert_raises(ValueError):
        F.pack('rep_plus', **dict(fields, minimap=np.zeros(169)))
    entities[-1, 0] = 2**24+1
    with np.testing.assert_raises(ValueError):
        F.pack('rep_plus', **fields)
    print(f"full {F.VERSION} | {len(frame)} B | E1024 N513 S36 | adapter round trip OK")


def main():
    full_contract()
    data = files("isaac_bridge") / "data"
    assert all((data / f).is_file() for f in ("abp_bridge.lua", "scaling_normal_rooms.json"))
    for unit in ("session", "world", "lean", "visible", "transport", "control"):
        assert (data / f"bridge_{unit}.lua").is_file()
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
