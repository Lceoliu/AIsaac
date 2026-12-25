"""Optional native Tk scrubbing and streaming FFmpeg export. No web server."""

import bisect
import math
import subprocess
import time

from .replay import FPS


def video(board, path, start, end, speed=1.0, *, samples=None):
    """H.264, silent. Hold measured positions; never synthesize intermediate hits."""
    w, h = board.size
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "4",
        "-crf",
        "17",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(path),
    ]
    if samples is None:
        count = math.ceil((end - start) / speed)
        samples = (min(end, start + int(i * speed)) for i in range(count + 1))
    previous = None
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
        for f in samples:
            key = tuple(bisect.bisect_right(ts, f) for ts in board.times)
            if key != previous:
                pixels = board.draw(f).tobytes()
                previous = key
            process.stdin.write(pixels)
        process.stdin.close()
        if process.wait():
            raise subprocess.CalledProcessError(process.returncode, cmd)


class Live:
    """For render_mode='human'. Only called in the foreground process."""

    def __init__(self):
        import tkinter as tk

        self.win = tk.Tk()
        self.win.title("Isaac Gym")
        self.label = tk.Label(self.win)
        self.label.pack()
        self.win.protocol("WM_DELETE_WINDOW", self.close)

    def show(self, trace):
        if self.win is None:
            return
        from PIL import ImageTk
        from .replay_draw import Board

        b = Board(
            [trace],
            width=min(800, self.win.winfo_screenwidth() - 48, self.win.winfo_screenheight() - 96),
        )
        self.image = ImageTk.PhotoImage(b.draw(b.duration), master=self.win)
        self.label.configure(image=self.image)
        self.win.update()

    def close(self):
        if self.win is not None:
            self.win.destroy()
            self.win = None


def play(board, start=0, end=None, speed=1.0, *, initial=None):
    """Synchronous, offline, one clock for both traces. Space / arrows / J, K."""
    import tkinter as tk
    from tkinter import ttk
    from PIL import ImageTk

    window = tk.Tk()
    window.title(board.title)
    if end is None:
        end = board.duration
    ratio = min(
        1,
        (window.winfo_screenwidth() - 56) / board.size[0],
        (window.winfo_screenheight() - 168) / board.size[1],
    )
    board.size = tuple(round(ratio * x) for x in board.size)
    view = tk.Label(window, bd=0)
    view.pack()
    tools = ttk.Frame(window, padding=(10, 5))
    tools.pack(fill="x")
    language = board.tr
    steps = sorted({start, end} | {f for ts in board.times for f in ts if start <= f <= end})
    events = sorted({f for row in board._events for f, _, _ in row if start <= f <= end})
    speedval = tk.StringVar(value=f"{speed:g}")
    position = tk.DoubleVar(value=start)
    state = dict(f=start, running=False, last=None, mark=time.monotonic(), origin=start)

    def show(f):
        f = min(end, max(start, int(f)))
        state["f"] = f
        position.set(f)
        key = tuple(bisect.bisect_right(ts, f) for ts in board.times)
        if state["last"] != key:
            image = board.draw(f)
            view.picture = ImageTk.PhotoImage(image, master=window)
            view.configure(image=view.picture)
            state["last"] = key

    def toggle(*_):
        state["running"] = not state["running"]
        if state["running"]:
            if state["f"] >= end:
                show(start)
            state.update(mark=time.monotonic(), origin=state["f"])
        button.config(text=language("暂停", "Pause") if state["running"] else language("播放", "Play"))

    def seek(f):
        if state["running"]:
            toggle()
        show(float(f))

    def jump(seq, forward):
        if forward:
            j = bisect.bisect_right(seq, state["f"])
            seek(seq[j] if j < len(seq) else end)
        else:
            j = bisect.bisect_left(seq, state["f"]) - 1
            seek(seq[j] if j >= 0 else start)

    def tick():
        if state["running"]:
            show(state["origin"] + (time.monotonic() - state["mark"]) * FPS * float(speedval.get()))
            if state["f"] >= end:
                toggle()
        state["timer"] = window.after(14, tick)

    def set_speed(_):
        state.update(mark=time.monotonic(), origin=state["f"])

    button = ttk.Button(tools, text=language("播放", "Play"), command=toggle)
    button.pack(side="left")
    for key, name, seq, forward in [
        ("Left", language("上一步", "Back"), steps, False),
        ("Right", language("下一步", "Next"), steps, True),
        ("j", language("上个事件", "Prev event"), events, False),
        ("k", language("下个事件", "Next event"), events, True),
    ]:

        def on_key(event=None, seq=seq, forward=forward):
            jump(seq, forward)

        ttk.Button(tools, text=name, command=on_key, takefocus=False).pack(side="left")
        window.bind("<" + key + ">", on_key)
    ttk.Scale(tools, from_=start, to=end, variable=position, command=seek).pack(
        side="left", fill="x", expand=True, padx=12
    )
    ttk.Label(tools, text=language("倍速", "Speed")).pack(side="left")
    box = ttk.Combobox(
        tools, textvariable=speedval, values=("0.25", "0.5", "1", "2", "4"), width=5, state="readonly"
    )
    box.pack(side="left")
    box.bind("<<ComboboxSelected>>", set_speed)
    window.bind("<space>", toggle)
    window.bind("<Escape>", lambda e: window.destroy())
    def scrub(event):
        # Direct click or drag on either visible timeline.
        if event.y * board.h / board.size[1] >= 741:
            x = event.x * board.w / board.size[0]
            seek((x - 112) * board.duration / (board.w - 231))

    def cancel(event):
        if event.widget is window:
            window.after_cancel(state["timer"])

    view.bind("<Button-1>", scrub)
    view.bind("<B1-Motion>", scrub)
    window.bind("<Destroy>", cancel)
    show(start if initial is None else initial)
    tick()
    window.mainloop()
