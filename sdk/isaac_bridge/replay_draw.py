"""Offline, model-independent view of the room. Only sampled observations are drawn."""

from __future__ import annotations

import bisect
import math
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .replay import FPS
from .schema_v3 import action_of_code

INK = "#132835"
PAPER = "#F5F4EE"
SOFT = "#566770"
EDGE = "#D4DAD6"
ROOM = "#182B38"
PLAYER = "#59F0BE"
ENEMY = "#FF7164"
AIM = "#FFDA69"
TEAR = "#75C8FF"
SHOT = "#FFA65E"
HIT = "#00765B"
HURT = "#BA4137"
BLUE = "#17618B"
V = ((0, 0), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1))
DIR = (
    ("停", "上", "右上", "右", "右下", "下", "左下", "左", "左上"),
    ("Idle", "Up", "NE", "Right", "SE", "Down", "SW", "Left", "NW"),
)


def _fonts(font, zh):
    if font:
        return font, font
    for reg, bold in (
        ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc"),
        ("/System/Library/Fonts/PingFang.ttc",) * 2,
        (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        ),
        ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",) * 2,
    ):
        if Path(reg).exists():
            return reg, bold if Path(bold).exists() else reg
    if zh:
        raise OSError("Chinese font required: --font path/to/NotoSansCJK-Regular.ttc")
    if Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf").exists():
        return ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
    return ("", "")


def _circle(d, x, y, r, fill, outline=None, width=1):
    d.ellipse((x - r, y - r, x + r, y + r), fill, outline, width)


def _gem(d, x, y, r, color):
    d.polygon([(x, y - r), (x + r, y), (x, y + r), (x - r, y)], fill=color)


def _arrow(d, x, y, dx, dy, length, color, width=5):
    if not (dx or dy):
        return
    norm = math.hypot(dx, dy)
    ux, uy = dx / norm, dy / norm
    a, b = x + ux * length, y + uy * length
    h = width * 2.65
    u, v = a - h * ux, b - h * uy
    d.line((x, y, u + ux * 2, v + uy * 2), color, width)
    d.polygon(
        [(a, b), (u + uy * h * 0.69, v - ux * h * 0.69), (u - uy * h * 0.69, v + ux * h * 0.69)], color
    )


def _enemy(d, x, y, r, vulnerable, boss=False):
    color = ENEMY if vulnerable else "#9EA8AF"
    if boss:
        _circle(d, x, y, r + 5, None, color, 2)
    # A square with cut corners and a dark horizontal mark, distinct from tears.
    c = r * 0.49
    d.polygon(
        [
            (x - c, y - r),
            (x + c, y - r),
            (x + r, y - c),
            (x + r, y + c),
            (x + c, y + r),
            (x - c, y + r),
            (x - r, y + c),
            (x - r, y - c),
        ],
        color,
        outline="#FFE1CC" if vulnerable else "#C4CFD7",
        width=2,
    )
    d.line((x - r * 0.5, y, x + r * 0.5, y), INK, max(2, int(r * 0.26)))


def _player(d, x, y, r):
    _circle(d, x, y, r + 4, INK)
    _circle(d, x, y, r + 2, PLAYER, "#F3FFF3", 2)
    _circle(d, x, y, r * 0.53, INK)
    _circle(d, x, y, max(2, r * 0.20), PLAYER)


def _field(grid):
    """40 px per cell. No asset files or hidden map state."""
    h = len(grid)
    w = len(grid[0])
    im = Image.new("RGB", (40 * w, 40 * h), ROOM)
    d = ImageDraw.Draw(im)
    for j, line in enumerate(grid):
        for i, (flags, kind, state) in enumerate(line):
            x, y = i * 40, j * 40
            if flags & 256:
                d.rectangle((x + 1, y + 1, x + 38, y + 38), "#314958")
                d.rectangle(
                    (x + 8, y + 7, x + 31, y + 32), ROOM, "#73AF9D" if flags & 512 else "#95A4AE", 3
                )
                if not flags & 512:
                    d.line((x + 11, y + 17, x + 29, y + 17), "#95A4AE", 3)
            elif not flags & 1:
                d.rectangle((x, y, x + 39, y + 39), "#11212D")
            elif flags & 32:
                d.rectangle((x, y, x + 39, y + 39), "#091720")
                d.line((x + 3, y + 36, x + 36, y + 36), "#365061", 2)
            elif flags & 16:
                d.rounded_rectangle((x + 2, y + 2, x + 37, y + 37), 6, "#475B67")
                d.line((x + 8, y + 5, x + 31, y + 5), "#61727B", 2)
                if flags & 64:
                    d.line(
                        (x + 26, y + 9, x + 14, y + 21, x + 19, y + 21, x + 13, y + 30), "#273B49", 2
                    )
            elif flags & 128:
                for a in [x + 5, x + 21]:
                    d.polygon([(a, y + 28), (a + 6, y + 10), (a + 12, y + 28)], fill="#A47E66")
            else:
                _circle(d, x + 20, y + 20, 1, "#2A414E")
                if kind in (20, 21):
                    _circle(d, x + 20, y + 20, 10, None, "#738996", 2)
    return im


class Board:
    def __init__(self, traces, *, width=960, title="", lang="en", font=None, focus=None):
        self.traces = list(traces)
        self.focus = focus
        if focus and focus[2] < 1:
            raise ValueError("zoom must be at least 1")
        self.times = [[q["f"] for q in t.rows] for t in self.traces]
        self.duration = max(ts[-1] for ts in self.times)
        self.zh = lang == "zh"
        self.pair = len(traces) == 2
        self.w = 1600 if self.pair else 824
        self.h = 900 if self.pair else 840
        self.size = width, round(self.h * width / self.w / 2) * 2
        self.title = title or self.tr(
            "同一房间，两种操作" if self.pair else "房间回放",
            "Same room, two runs" if self.pair else "Room replay",
        )
        self.fonts = _fonts(font, self.zh)
        self._font = lru_cache(48)(
            lambda size, bold: ImageFont.truetype(self.fonts[bold], size)
            if self.fonts[bold]
            else ImageFont.load_default(size=size)
        )
        self._floors = {}
        self._events = []
        self._counts = []
        for t in traces:
            events = []
            counts = []
            dealt = hurt = 0
            for q in t.rows:
                good = (q["damage"] or 0) > 0
                bad = (q["hurt"] or 0) > 0
                if good or bad or q["end"] or q["rewind"]:
                    events.append((q["f"], good, bad))
                dealt += good
                hurt += bad
                counts.append((dealt, hurt))
            self._events.append(events)
            self._counts.append(counts)

    def tr(self, zh, en):
        return zh if self.zh else en

    def text(self, x, y, s, size=23, color=INK, bold=False, align="lm", limit=None):
        font = self._font(size, bold)
        if limit and font.getlength(s) > limit:
            while size > 16 and font.getlength(s) > limit:
                size -= 1
                font = self._font(size, bold)
            if font.getlength(s) > limit:
                while s and font.getlength(s + "…") > limit:
                    s = s[:-1]
                s += "…"
        self.d.text((x, y), s, fill=color, font=font, anchor=align)

    def _legend(self):
        d = self.d
        y = 113
        items = [
            ("玩家", "Player"),
            ("可受伤的敌人", "Vulnerable"),
            ("射击指令", "Fire key"),
            ("眼泪", "Tear"),
            ("敌弹", "Projectile"),
        ]
        if self.pair:
            items.extend([("不可伤的敌人", "Invulnerable"), ("跟班", "Familiar")])
        positions = [50, 230, 514, 751, 930, 1124, 1420] if self.pair else [44, 177, 395, 562, 690]
        d.rectangle((0, 85, self.w, 143), ROOM)
        for k, (x, name) in enumerate(zip(positions, items)):
            if k == 0:
                _player(d, x, y, 10)
            elif k in (1, 5):
                _enemy(d, x, y, 11, k == 1)
            elif k == 2:
                _arrow(d, x - 12, y, 1, 0, 32, AIM)
            elif k == 3:
                _circle(d, x, y, 8, TEAR, "#CEEDFF", 2)
            elif k == 4:
                _gem(d, x, y, 11, SHOT)
            else:
                _circle(d, x, y, 8, None, "#C3B6FF", 3)
            self.text(x + (30 if k == 2 else 23), y, self.tr(*name), 21, "#F5F6F1")

    def _room(self, n, k, x0, y0):
        t = self.traces[n]
        row = t.rows[k]
        gi = row["grid"]
        w, h = 752, 444
        if gi is None:
            self.d.rectangle((x0, y0, x0 + w, y0 + h), ROOM)
            self.text(
                x0 + w / 2,
                y0 + h / 2,
                self.tr("终局 · 无可见观测", "Terminal · no visible observation"),
                25,
                PAPER,
                True,
                "mm",
            )
            return
        key = n, gi
        if key not in self._floors:
            im = _field(t.grids[gi])
            scale = min(w / im.width, h / im.height)
            crop = None
            left = top = 0.0
            if self.focus:
                fx, fy, zoom = self.focus
                scale *= zoom
                cw = min(im.width, w / scale)
                ch = min(im.height, h / scale)
                left = max(0.0, min(im.width - cw, fx - cw / 2))
                top = max(0.0, min(im.height - ch, fy - ch / 2))
                crop = (left, top, left + cw, top + ch)
            else:
                cw, ch = im.size
            im = im.resize((round(cw * scale), round(ch * scale)), Image.Resampling.LANCZOS, box=crop)
            if len(self._floors) > 8:
                self._floors.clear()
            self._floors[key] = im, scale, left, top
        im, s, left, top = self._floors[key]
        tile = Image.new("RGB", (w, h), "#11212D")
        ox, oy = (w - im.width) // 2, (h - im.height) // 2
        tile.paste(im, (ox, oy))
        d = ImageDraw.Draw(tile)

        def xy(x, y):
            return round(ox + (x - left) * s), round(oy + (y - top) * s)

        pts = []
        for prev in reversed(t.rows[max(0, k - 12) : k + 1]):
            if not prev["bodies"] or prev["stage"] != row["stage"] or prev["rewind"]:
                break
            b = prev["bodies"][0]
            if not b[11]:
                break
            pt = xy(*b[:2])
            if pts and math.dist(pts[-1], pt) > 110 * s:
                break
            pts.append(pt)
        for j, (p, q) in enumerate(zip(pts, pts[1:])):
            d.line((*p, *q), ("#45BD9B", "#358C7C", "#2A645E", "#234D4D")[min(j // 3, 3)], 4)
        for e in row["entities"]:
            kind, fl = int(e[8]), int(e[9])
            x, y = xy(e[3], e[4])
            if kind == 4:
                d.line((x, y, *xy(e[10], e[11])), "#FA9177", 4)
            elif kind == 9:
                _circle(d, x, y, 8, ROOM, "#C3B6FF", 3)
            elif kind in (6, 11):
                d.rectangle((x - 6, y - 6, x + 6, y + 6), None, "#CBAE78", 2)
            elif kind == 5:
                _circle(d, x, y, 9, ROOM, "#F6DDAC", 2)
            elif kind == 8:
                _gem(d, x, y, 8, "#CAEDFF")
            elif kind == 7 and fl & 3:
                _enemy(d, x, y, min(32, max(11, e[7] * s * 0.88)), bool(fl & 2), fl & 4)
        a = row["action"]
        if a is None and k and not row["end"]:
            a = t.rows[k - 1]["action"]
        for idx, body in reversed(list(enumerate(row["bodies"]))):
            if not body[11]:
                continue
            x, y = xy(*body[:2])
            r = max(10, min(20, body[4] * s))
            if not idx and a is not None:
                shoot = action_of_code(a)[1]
                dx, dy = V[2 * shoot - 1] if shoot else (0, 0)
                length = min(
                    79, (x - 5 if dx < 0 else w - x - 5) if dx else (y - 5 if dy < 0 else h - y - 5)
                )
                if shoot and 0 < x < w and 0 < y < h:
                    _arrow(d, x, y, dx, dy, max(18, length), AIM, 7)
            if body[7]:
                _circle(d, x, y, r + 8, None, "#E9B293", 2)
            _player(d, x, y, r)
        for e in row["entities"]:
            if e[8] not in (2, 3):
                continue
            x, y = xy(e[3], e[4])
            r = max(4, min(12, s * e[7] * 0.68))
            if e[8] == 2:
                # Short velocity whisker, never an extrapolated hit or flight path.
                d.line((x, y, x - s * e[5], y - s * e[6]), "#4583AD", 3)
                _circle(d, x, y, r, TEAR, "#D5F1FF", 1)
            else:
                _gem(d, x, y, r + 2, SHOT)
        self.im.paste(tile, (x0, y0))

    def _panel(self, n, k, x):
        t = self.traces[n]
        r = t.rows[k]
        d = self.d
        code = r["action"]
        name = t.label or self.tr("回放", "Replay")
        if self.pair:
            name = ("B   " if n else "A   ") + name
        tint = HIT if n else BLUE
        self.text(x, 181, name, 29, tint, True, limit=356)
        if r["end"]:
            outcomes = {
                "clear": ("清房", "Clear"),
                "death": ("死亡", "Death"),
                "timeout": ("超时", "Timeout"),
                "left": ("离房", "Exit"),
                "done": ("结束", "Done"),
            }
            self.text(
                x + 752,
                181,
                self.tr(*outcomes[r["end"]]) + "   %.2f s" % (r["f"] / FPS),
                26,
                HIT if r["end"] == "clear" else HURT,
                True,
                "rm",
            )
        else:
            if code is None and k:
                code = t.rows[k - 1]["action"]
            if code is not None:
                move, shot, *buttons = action_of_code(code)
                directions = DIR[0 if self.zh else 1]
                self.text(x + 373, 181, self.tr("移动", "Move"), 20, SOFT)
                self.text(x + 439, 181, directions[move], 25, INK, True)
                self.text(x + 555, 181, self.tr("射击", "Fire"), 20, SOFT)
                self.text(
                    x + 621,
                    181,
                    directions[2 * shot - 1] if shot else self.tr("松开", "Off"),
                    25,
                    INK,
                    True,
                )
                _arrow(d, x + 707, 181, *V[2 * shot - 1 if shot else 0], 23, tint, 5)
        self._room(n, k, x, 218)
        dealt, hurt = self._counts[n][k]
        has_damage = r["damage"] is not None or (len(t.rows) > 1 and t.rows[1]["damage"] is not None)
        state = self.tr("初始画面", "Start") if not k else self.tr("第 %d 步" % k, "Step %d" % k)
        if r["rewind"]:
            state = self.tr("回溯", "Rewind")
        self.text(x, 703, state, 21, SOFT)
        if has_damage:
            self.text(
                x + 137,
                703,
                self.tr("敌方掉血  %d 次" % dealt, "Dealt damage: %d steps" % dealt),
                21,
                HIT,
                True,
            )
            self.text(
                x + 445, 703, self.tr("受伤  %d 次" % hurt, "Hurt: %d steps" % hurt), 21, HURT, True
            )
        if k:
            code = t.rows[k - 1]["action"] if r["action"] is None else r["action"]
            keys = action_of_code(code)[2:]
            names = self.tr(["炸弹", "主动", "口袋", "丢弃"], ["Bomb", "Use", "Pocket", "Drop"])
            self.text(
                x + 751, 703, " ".join(b for b, v in zip(names, keys) if v), 16, SOFT, False, "rm", 150
            )
        if k and not has_damage:
            self.text(
                x + 147,
                703,
                self.tr("累计奖励  ", "Reward  ")
                + ("%.2f" % sum(q["reward"] for q in t.rows[: k + 1])),
                21,
                INK,
            )
        if not r["end"] and k:
            latest = next(
                (q for q in reversed(t.rows[max(0, k - 4) : k + 1]) if q["hurt"] or q["damage"]), None
            )
            if latest and latest["f"] + 12 >= r["f"]:
                bad = latest["hurt"] and latest["hurt"] > 0
                text = self.tr("玩家受伤", "Hurt") if bad else self.tr("敌方掉血", "Damage")
                color = HURT if bad else HIT
                d.rounded_rectangle((x + 10, 230, x + 134, 266), 6, color)
                self.text(x + 72, 247, text, 19, "white", True, "mm")

    def draw(self, frame):
        f = max(0, min(int(frame), self.duration))
        self.im = Image.new("RGB", (self.w, self.h), PAPER)
        self.d = ImageDraw.Draw(self.im)
        self.text(36, 41, self.title, 36, INK, True, limit=self.w - 412)
        self.text(self.w - 36, 42, "%.2f s" % (f / FPS), 31, INK, True, "rm")
        self.text(self.w - 200, 43, self.traces[0].case, 19, SOFT, False, "rm", 199)
        self._legend()
        for n, ts in enumerate(self.times):
            self._panel(n, bisect.bisect_right(ts, f) - 1, 36 + n * 776)
        d = self.d
        d.line((36, 741, self.w - 36, 741), EDGE, 2)
        base = 112
        length = self.w - base - 119

        def clock(q):
            return base + round(q * length / max(self.duration, 1))

        for n, ts in enumerate(self.times):
            y = 777 + 44 * n
            self.text(
                36,
                y,
                "A" if self.pair and not n else "B" if self.pair else "0 s",
                21,
                HIT if n else BLUE,
                True,
            )
            d.line((base, y, clock(ts[-1]), y), EDGE, 8)
            d.line((base, y, clock(min(ts[-1], f)), y), HIT if n else BLUE, 6)
            for at, good, bad in self._events[n]:
                xx = clock(at)
                if good:
                    _circle(d, xx, y - 8, 5, HIT, PAPER, 1)
                if bad:
                    _gem(d, xx, y + 8, 6, HURT)
            if f <= ts[-1]:
                _circle(d, clock(f), y, 8, INK, "white", 2)
            self.text(self.w - 34, y, "%.2f s" % (ts[-1] / FPS), 18, SOFT, False, "rm")
        y = self.h - 29
        self.text(
            36,
            y,
            self.tr(
                "绿点：敌方掉血    红菱：玩家受伤（按步计）", "Green: damage dealt    Red: player hurt"
            )
            if any(any(r["damage"] is not None for r in t.rows) for t in self.traces)
            else self.tr("可见观测", "Visible observations"),
            17,
            SOFT,
            limit=self.w - 426,
        )
        self.text(
            self.w - 36,
            y,
            self.tr("箭头是按键，蓝点是观测到的眼泪", "Arrow = input, blue dots = observed tears"),
            17,
            SOFT,
            False,
            "rm",
            392,
        )
        return (
            self.im.resize(self.size, Image.Resampling.LANCZOS)
            if self.im.size != self.size
            else self.im
        )
