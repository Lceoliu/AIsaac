"""Compare the same commands on a training branch and two fresh render roots.

Use a saved ABPS prefix, not an observation. This audit requests one tick at a
time; it does not silently substitute this input timing for the four-tick policy.
"""
import argparse
from contextlib import closing, nullcontext
from itertools import zip_longest
from hashlib import blake2b
from pathlib import Path

from isaac_bridge.disk_state import DiskState
from isaac_bridge.native import NativeState, Recorder
from isaac_bridge.replay import Trace
from isaac_bridge.runtime import launch
from isaac_bridge.schema_v3 import action_of_code


def run(state, commands, name, port, native):
    cls = NativeState if native else DiskState
    with closing(launch(name, port, native=native)) as root:
        with closing(cls.load_state(root, state)) as game:
            keys = [game._key()]
            pixels = []
            with closing(Recorder(game)) if native else nullcontext(game) as engine:
                for action in commands:
                    engine.step(action_of_code(action), 1)
                    o = game.obs
                    keys.append((game.tape.frames, game._key(), o.monsters_hp, o.dead, o.clear))
                    if native:
                        pixels.append(blake2b(engine.rgb, digest_size=16).digest())
                    if o.dead:
                        break
    return keys, pixels


def check(args):
    rows = Trace.load(args.trace).rows
    commands = [row["action"] for row, nxt in zip(rows, rows[1:])
                for _ in range(nxt["f"] - row["f"])][:args.frames]
    if not commands:
        raise ValueError("need a non-empty command trace")
    reference, _ = run(args.state, commands, "witness", args.port, False)
    print("headless:", len(reference)-1, "ticks")
    for n in (1, 2):
        keys, pixels = run(args.state, commands, "render"+str(n), args.port+n, True)
        if keys != reference:
            index = next(i for i, (a, b) in enumerate(zip_longest(reference, keys)) if a != b)
            raise RuntimeError(f"native {n} first game mismatch at tick {index}")
        print(f"native {n}: reset + {len(keys)-1} logic ticks match")
        if n == 1:
            first = pixels
    mismatch = [i for i, (x, y) in enumerate(zip(first, pixels), 1) if x != y]
    print(f"RGB: {len(mismatch)} mismatches in {len(pixels)} raw frames")
    if mismatch:
        raise RuntimeError(f"first RGB mismatch at tick {mismatch[0]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state", type=Path)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--frames", type=int, default=96)
    parser.add_argument("--port", type=int, default=28300)
    check(parser.parse_args())
