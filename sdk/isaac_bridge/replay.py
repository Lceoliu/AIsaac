"""Opt-in visual recording for IsaacEnv and individual IsaacBatch slots.

The trace is a projection of the Gym observation, *not* a restorable save state.
The only clock is info['frames']; the command on row i runs up to row i+1.
Importing the recorder does not import a renderer, Tk, torch, or the game.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import gymnasium as gym
import numpy as np

from .schema_v3 import action_of_code, action_code

FORMAT = "isaac-room/1"
FPS = 30
# Numeric positions and sizes in canvas pixels, velocities in pixels/logic frame.
BODY = (
    "x",
    "y",
    "vx",
    "vy",
    "size",
    "red",
    "soul",
    "invulnerable",
    "fire_dir",
    "charge",
    "health_known",
    "position_known",
    "role",
)
ENTITY = (
    "type",
    "variant",
    "subtype",
    "x",
    "y",
    "vx",
    "vy",
    "size",
    "kind",
    "npc_flags",
    "laser_x",
    "laser_y",
)
_B = [0, 1, 2, 3, 4, 5, 7, 30, 34, 37, 48, 54, 57]
_E = [0, 1, 2, 3, 4, 5, 6, 7, 15, 16, 27, 28]


def _wire(obs, slot):
    if slot is None:
        return obs
    return {k: obs[k][slot] for k in ("frame", "length")}


class Trace:
    """One episode. Use one object per active slot, before resubmitting that slot."""

    def __init__(self, label="", case=""):
        self.label, self.case = str(label), str(case)
        self.grids, self.rows = [], []
        self._last_grid = None

    def start(self, obs, info, *, slot=None):
        if self.rows:
            raise ValueError("use a fresh Trace for each episode")
        self._append(_wire(obs, slot), info, 0.0, "")
        return self

    def step(self, action, obs, reward, terminated, truncated, info, *, slot=None):
        a = int(action)
        if not self.rows or self.rows[-1]["end"]:
            raise gym.error.ResetNeeded()
        if not 0 <= a < 720:
            raise ValueError(action)
        end = (
            "clear"
            if info.get("success")
            else "death"
            if info.get("death")
            else "left"
            if info.get("left_room")
            else "timeout"
            if truncated
            else "done"
            if terminated
            else ""
        )
        self._append(_wire(obs, slot), info, float(reward), end)
        self.rows[-2]["action"] = a
        return self

    def _append(self, obs, info, reward, end):
        from .isaac_gym import decode

        frame = int(info["frames"])
        if self.rows and frame < self.rows[-1]["f"]:
            raise ValueError("non-monotonic Gym clock")
        row = dict(
            f=frame,
            action=None,
            reward=reward,
            end=end,
            damage=float(info["step_damage"]) if "step_damage" in info else None,
            hurt=float(info["step_hurt"]) if "step_hurt" in info else None,
            events=int(info.get("events", 0)),
            rewind=int(info.get("rewind", 0)),
            grid=None,
            bodies=[],
            entities=[],
        )
        if int(obs["length"]):
            d = decode(obs)
            p = d["P"][0]
            w, h = int(p[41]), int(p[42])
            grid = d["canvas"][:h, :w, [0, 2, 4]].astype(np.int32)
            if self._last_grid is None or not np.array_equal(grid, self._last_grid):
                self.grids.append(grid.tolist())
                self._last_grid = grid
            row["grid"] = len(self.grids) - 1
            row["stage"] = int(p[60])
            row["bodies"] = d["P"][:, _B].tolist()
            row["entities"] = d["E"][:, _E].tolist()
        elif not end:
            raise ValueError("empty live observation")
        self.rows.append(row)

    def save(self, path):
        """Write gzip JSON. Does not pickle Python objects or retain shared buffers."""
        with gzip.open(path, "wt", encoding="utf8", compresslevel=3) as out:
            json.dump(
                dict(
                    format=FORMAT,
                    fps=FPS,
                    label=self.label,
                    case=self.case,
                    body=BODY,
                    entity=ENTITY,
                    grids=self.grids,
                    rows=self.rows,
                ),
                out,
                ensure_ascii=False,
                allow_nan=False,
                separators=(",", ":"),
            )

    @classmethod
    def load(cls, path):
        with gzip.open(path, "rt", encoding="utf8") as f:
            d = json.load(f)
        if (d["format"], d["fps"], tuple(d["body"]), tuple(d["entity"])) != (FORMAT, FPS, BODY, ENTITY):
            raise ValueError("incompatible replay")
        t = cls(d["label"], d["case"])
        t.grids, t.rows = d["grids"], d["rows"]
        return t

    def html(self, path, *, compare=None, assets=None, animations=None):
        """Write the reusable offline viewer with one or two aligned traces."""
        from .web import export
        if isinstance(compare, (str, Path)):
            compare = Trace.load(compare)
        return export(path, [self] if compare is None else [self, compare],
                      assets=assets, animations=animations)

    def rgb_array(self, frame=None, *, width=960, lang="en", font=None):
        from .replay_draw import Board

        board = Board([self], width=width, lang=lang, font=font)
        return np.asarray(board.draw(board.duration if frame is None else frame)).copy()

    def board(self, compare=None, **display):
        """One camera and one game clock, frozen at each policy's own last sample."""
        from .replay_draw import Board

        if compare is None:
            return Board([self], **display)
        other = Trace.load(compare) if isinstance(compare, (str, Path)) else compare
        if self.case and other.case and self.case != other.case:
            raise ValueError("different case IDs")
        display.setdefault("width", 1600)
        return Board([self, other], **display)

    def play(self, *, compare=None, speed=1.0, **display):
        from .replay_player import play

        play(self.board(compare, **display), speed=speed)

    def export(
        self, path, *, label=None, case=None, compare=None, start=0.0, end=None, speed=1.0, **display
    ):
        """Portable trace (.json.gz), decision still (.png) H.264 (.mp4) or the interactive page (.html)."""
        from copy import copy

        t = copy(self)
        if label is not None:
            t.label = str(label)
        if case is not None:
            t.case = str(case)
        path = Path(path)
        if path.name.endswith(".json.gz"):
            if compare is not None:
                raise ValueError("each .json.gz stores a single episode")
            t.save(path)
        elif path.suffix == ".html":
            return t.html(path, compare=compare, **display)
        elif path.suffix in (".mp4", ".png"):
            b = t.board(compare, **display)
            first = round(start * FPS)
            last = b.duration if end is None else min(b.duration, round(end * FPS))
            if first < 0 or last < first or speed <= 0:
                raise ValueError("invalid time window or speed")
            if path.suffix == ".mp4":
                from .replay_player import video

                video(b, path, first, last, speed)
            else:
                b.draw(first).save(path)
        else:
            raise ValueError("use .json.gz, .html, .png or .mp4")
        return path


class SlotRecorder:
    """Parent-side capture only, independent of the worker implementation."""

    def __init__(self, slots, n):
        self.slots = frozenset(slots)
        if not self.slots <= set(range(n)):
            raise IndexError("record_slots outside vector")
        self.traces = {}
        self.commands = {}

    def capture(self, obs, i, reward, term, trunc, info):
        if reward is None:
            self.traces[i] = Trace().start(obs, info, slot=i)
        else:
            self.traces[i].step(self.commands.pop(i), obs, reward, term, trunc, info, slot=i)

    def sync(self, obs, infos, rewards=None, terminated=None, truncated=None):
        for i in self.slots:
            if "_frames" not in infos or not infos["_frames"][i]:
                continue  # unselected reset_mask slot
            info = {k: v[i] for k, v in infos.items() if not k.startswith("_") and infos["_" + k][i]}
            if rewards is None:
                self.capture(obs, i, None, False, False, info)
            else:
                self.capture(obs, i, rewards[i], terminated[i], truncated[i], info)


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Replay one or two Gym traces by elapsed game time.")
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--lang", choices=["zh", "en"], default="en")
    ap.add_argument("--font", help="TrueType font (CJK required for zh)")
    ap.add_argument("--title", default="")
    ap.add_argument("--width", type=int)
    ap.add_argument(
        "--focus", type=float, nargs=3, metavar=("X", "Y", "ZOOM"), help="shared crop in canvas pixels"
    )
    ap.add_argument("--start", type=float, default=0, help="start in game seconds")
    ap.add_argument("--end", type=float, help="end in game seconds")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument(
        "--check", action="store_true", help="check action mapping, renderer and output type"
    )
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--png", type=Path)
    group.add_argument("--mp4", type=Path)
    group.add_argument("--html", type=Path)
    ap.add_argument("--assets", type=Path, help="local extracted gfx directory for --html")
    ap.add_argument("--animations", type=Path, help="local XML .anm2 directory")
    a = ap.parse_args()
    if a.check:
        assert all(action_code(*action_of_code(k)) == k for k in range(720))
        t = Trace("Decoder", "720")
        t.rows = [
            dict(
                f=0,
                end="death",
                action=None,
                grid=None,
                bodies=[],
                entities=[],
                damage=None,
                hurt=None,
                reward=0,
                events=0,
                rewind=0,
            )
        ]
        rgb = t.rgb_array(lang=a.lang, font=a.font)
        assert rgb.shape[1:] == (960, 3) and rgb.dtype == np.uint8
        print("720 actions; rgb_array", *rgb.shape, "uint8; terminal frame OK")
        return
    if len(a.files) not in (1, 2):
        ap.error("provide one trace, or two from the same room")
    if a.start < 0 or a.speed <= 0 or a.end is not None and a.end <= a.start:
        ap.error("need 0 <= start < end and positive speed")
    traces = [Trace.load(f) for f in a.files]
    if len(traces) == 2 and traces[0].case != traces[1].case:
        ap.error("different case IDs")
    if a.html:
        traces[0].html(a.html, compare=traces[1] if len(traces)==2 else None,
                       assets=a.assets, animations=a.animations)
        return
    from .replay_draw import Board
    board = Board(
        traces,
        width=a.width or (1600 if len(traces) == 2 else 960),
        title=a.title,
        lang=a.lang,
        font=a.font,
        focus=a.focus,
    )
    start = round(a.start * FPS)
    end = board.duration if a.end is None else min(board.duration, round(a.end * FPS))
    if start > end:
        ap.error("start after last frame")
    if a.png:
        board.draw(start).save(a.png)
    elif a.mp4:
        from .replay_player import video

        video(board, a.mp4, start, end, a.speed)
    else:
        from .replay_player import play

        play(board, start, end, a.speed)


if __name__ == "__main__":
    main()
