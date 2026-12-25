"""Package observed rooms in the fixed offline viewer. Assets never enter a trace."""
from __future__ import annotations

import base64
import json
from pathlib import Path
import re
from xml.etree import ElementTree

from .replay import FORMAT, FPS

TEMPLATE = Path(__file__).with_name("web")
FLOORS = ["01_basement", "03_caves", "05_depths", "07_the womb", "09_sheol", "10_cathedral"]
ROCKS = ["basement", "caves", "depths", "womb", "sheol", "cathedral"]


def sprites(directory, traces, animations=None):
    """Embed only referenced sheets from the local gfx tree, never the game runtime."""
    root = Path(directory)
    index = {p.relative_to(root).as_posix().lower(): p for p in root.rglob("*.png")}
    atlas = {}
    def include(key, name):
        if name.lower() in index:
            data = base64.b64encode(index[name.lower()].read_bytes()).decode("ascii")
            atlas[key] = "data:image/png;base64," + data

    include("isaac", "characters/costumes/character_001_isaac.png")
    if "isaac" not in atlas:
        raise ValueError("assets must be the extracted gfx directory containing characters/costumes")
    for key, name in [
        ("door", "grid/door_01_normaldoor"), ("pit", "grid/grid_pit_blood_womb"),
        ("tears", "tears"), ("shots", "enemybullets"),
        ("3:74", "familiar/familiar_shooters_322_mongobaby"),
        ("241:0", "monsters/rebirth/monster_241_ragecreep"),
    ]:
        include(key, name + ".png")
    rows = [r for t in traces for r in t.rows]
    for level in {min(5, max(0, (r.get("stage", 1)-1)//2)) for r in rows}:
        include(f"room{level}", "backdrop/" + FLOORS[level] + ".png")
        include(f"rock{level}", "grid/rocks_" + ROCKS[level] + ".png")

    # Optional XML ANM2 exports. A representative layer frame, not a guessed animation clock.
    actors = {}
    if animations:
        needed = {(int(e[0]), int(e[1])) for r in rows for e in r["entities"] if e[8] in (5, 6, 7, 8, 9, 11)}
        for p in sorted(Path(animations).rglob("*.anm2")):
            match = re.match(r"(\d+)\.(\d+)", p.stem)
            if not match:
                continue
            pair = tuple(map(int, match.groups()))
            if pair not in needed:
                continue
            key = "%d:%d" % pair
            actor = ElementTree.parse(p).getroot()
            sheets = {s.get("Id"): s.get("Path").replace("\\", "/").lower()
                      for s in actor.findall(".//Spritesheet")}
            stack = []
            for layer in actor.findall(".//Layer"):
                source = sheets[layer.get("SpritesheetId")]
                if source not in index:
                    continue
                path = ".//LayerAnimation[@LayerId='%s']/Frame" % layer.get("Id")
                frame = next((f for f in actor.findall(path) if f.get("Visible") != "False"
                              and float(f.get("Width", 0)) and float(f.get("Height", 0))), None)
                if frame is None:
                    continue
                include(source, source)
                x, y, w, h, dx, dy, px, py = (float(frame.get(k, 0)) for k in
                    ("XCrop", "YCrop", "Width", "Height", "XPosition", "YPosition", "XPivot", "YPivot"))
                stack.append([source, x, y, w, h, dx-px, dy-py])
            if stack:
                actors[key] = stack
    return dict(atlas=atlas, actors=actors)


def export(path, traces, *, assets=None, animations=None):
    if len(traces) == 2 and traces[0].case != traces[1].case:
        raise ValueError("different case IDs")
    bundle = sprites(assets, traces, animations) if assets else dict(atlas={}, actors={})
    bundle["traces"] = [dict(format=FORMAT, fps=FPS, label=t.label, case=t.case,
                             grids=t.grids, rows=t.rows) for t in traces]
    page = (TEMPLATE / "viewer.html").read_text(encoding="utf-8")
    for file in ("viewer.css", "canvas.js", "viewer.js"):
        page = page.replace("{{" + file + "}}", (TEMPLATE / file).read_text(encoding="utf-8"))
    payload = json.dumps(bundle, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    Path(path).write_text(page.replace("{{payload}}", payload.replace("<", r"\u003c")), encoding="utf-8")
    return Path(path)
