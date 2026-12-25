"""Original AB+ back buffer, one render owner per root. Not used by sampling."""
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from .disk_state import DiskState


def _lean(bridge, enabled):
    bridge._send(dict(cmd='lean', enabled=enabled))
    ack = bridge._recv()
    if ack.get("type") != "ok" or ack.get("enabled") != enabled:
        raise RuntimeError(ack)


class NativeState(DiskState):
    """Borrow the GL-owning root instead of its deliberately headless clone."""
    @classmethod
    def _open(cls, instance, root, tape, alarm):
        if root.lua(f"return os.getenv('ABP_RESEED:{tape.reseed}')") != '1':
            raise RuntimeError("native reseed failed")
        _lean(root, True)
        game = cls(root, tape)
        game.owner = instance
        instance.native_busy = True
        return game

    @classmethod
    def start(cls, instance, *args, **kwargs):
        if instance.cfg.mode != "render" or getattr(instance, "native_busy", False):
            raise ValueError("use a dedicated idle launch(native=True) for each native replay")
        return super().start(instance, *args, **kwargs)

    def _replay(self, words):
        # A room can reuse earlier render targets. Never skip the draws: even
        # matching logic and identical pixels across two runs can hide stale art.
        # Bound each synchronous request, not the total length of the tape.
        for i in range(0, len(words), 128):
            super()._replay(words[i:i+128])

    def fork(self, **kwargs):
        raise ValueError("a fork has no GL context; load save_state() in another render root")

    def close(self):
        self.bridge.lua('ABP_GYM_FULL = false; return "ok"')
        _lean(self.bridge, False)
        self.owner.native_busy = False


class Recorder:
    """Spool at most one step of raw RGB. Keep a compressed movie until reset."""
    def __init__(self, game):
        self.game = game
        self.temp = tempfile.TemporaryDirectory(prefix="isaac-video-", dir="/tmp")
        self.raw = Path(self.temp.name, "frame.rgb")
        self.movie = self.raw.with_suffix(".mp4")
        self.proc = self.rgb = None
        self.frames = 0
        self.finished = False

    def step(self, action, repeat=4):
        if self.finished:
            raise ValueError("export ends a native recording; reset before stepping")
        self.raw.write_bytes(b"")
        lua = self.game.bridge.lua
        before = self.game.tape.frames
        # Two swaps per logical tick. Read only the last one.
        status = lua(f"return os.getenv('ABP_GRAB_ON:2:0:0:{self.raw}')")
        if not status.startswith("frames=0 "):
            raise RuntimeError("enable the current capture bridge in a render root")
        try:
            obs = self.game.step(action, repeat)
        finally:
            result = lua("return os.getenv('ABP_GRAB_OFF')")
        status = dict(s.split("=") for s in result.split())
        n = int(status["frames"])
        w, h = map(int, status["win"].split("x"))
        ticks = self.game.tape.frames - before
        if status["err"] != "0" or n != ticks or int(status["swaps"]) != 2 * ticks or not n:
            raise RuntimeError(f"native frame mismatch: {ticks} ticks, {result}")
        pixels = np.fromfile(self.raw, np.uint8).reshape(n, h, w, 3)
        if self.proc is None:
            self.proc = subprocess.Popen([
                "ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-vf", "vflip", "-an",
                "-c:v", "libx264", "-threads", "2", "-preset", "veryfast", "-crf", "17",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.movie)
            ], stdin=subprocess.PIPE)
        self.proc.stdin.write(pixels)
        self.rgb = pixels[-1, ::-1].copy()
        self.frames += ticks
        return obs

    def finish(self):
        if self.proc is not None:
            with self.proc as proc:
                proc.stdin.close()
                if proc.wait():
                    raise subprocess.CalledProcessError(proc.returncode, proc.args)
            self.proc = None
        self.finished = True

    def export(self, path):
        if self.rgb is None:
            raise ValueError("step at least once before exporting native pixels")
        path = Path(path)
        if path.suffix == ".png":
            from PIL import Image
            Image.fromarray(self.rgb).save(path)
        else:
            self.finish()
            shutil.copyfile(self.movie, path)
        return path

    def close(self):
        try:
            self.finish()
        finally:
            self.temp.cleanup()
