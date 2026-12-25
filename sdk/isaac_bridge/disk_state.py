"""Disk-backed AB+ floor snapshots. Store executed inputs, not policy outputs.

Snapshots replay on the same game/bridge build. Use an AB+ Go-Explore
Instance with FORK_ENV, ISAAC_RL_LEAN_ITEMS=1 and ISAAC_RL_VISIBLE_V3=2.
Use the same trigger-once setting for recording and replay. No Lua in a tape.
The engine, not the sampler's reward timers, pending action or neural history,
is restored. A live anchor is an optional accelerator, never a dependency.
"""
from dataclasses import dataclass, field
from hashlib import blake2b
import json
from pathlib import Path
import struct
import zlib


MAGIC = b'ABPS\x01'
# The bridge sorts simultaneous pickups by ID but orders separate acquisitions
# newest first. A play batch must end at a change, or it merges those pickups.
INV_BOUNDARY = 1 << 12
# Mirrors abp_bridge.lua LEAN_FULL_EVERY. A long play that ends just after
# a hidden room opens can otherwise show the new tile before the original did.
MAP_SYNC = 1 << 13
MAP_INTERVAL = 30


class StateMismatch(ValueError):
    """This reconstruction cannot be used as the requested counterfactual."""


@dataclass
class Tape:
    seed: int
    character: int
    reseed: int
    words: list = field(default_factory=list)
    events: list = field(default_factory=list)
    frames: int = 0
    check: str = ''

    def append(self, code, repeat):
        if not (0 <= code < 720 and 1 <= repeat <= 4):
            raise ValueError((code, repeat))
        self.check = ''
        self.words.append(int(code) | ((int(repeat) - 1) << 10))

    def give(self, items):
        self.check = ''
        self.events.append([len(self.words), 'give', [int(i) for i in items]])

    def commands(self):
        for word in self.words:
            yield word & 1023, ((word >> 10) & 3) + 1

    def encode(self):
        meta = [self.seed, self.character, self.reseed, self.frames, self.events, self.check]
        head = json.dumps(meta, separators=(',', ':')).encode()
        body = struct.pack(f'<{len(self.words)}H', *self.words)
        return MAGIC + zlib.compress(head + b'\n' + body, 1)

    @classmethod
    def decode(cls, data):
        if not data.startswith(MAGIC):
            raise ValueError('not an ABPS v1 replay')
        head, body = zlib.decompress(data[len(MAGIC):]).split(b'\n', 1)
        seed, char, reseed, frames, events, check = json.loads(head)
        words = list(struct.unpack(f'<{len(body)//2}H', body))
        return cls(seed, char, reseed, words, events, frames, check)


class HotAnchor:
    """One spare per immutable prefix. The caller owns the engine and executor.

    Use closing(HotAnchor(...)) inside both owners' lifetimes. Single consumer;
    while active this is the only caller of the prefix's bridge.
    """
    def __init__(self, prefix, executor):
        self.tape = prefix.tape
        self.prefix = prefix
        self.executor = executor
        self.spare = executor.submit(prefix.fork)

    def fork(self):
        ready = self.spare.result()
        self.spare = self.executor.submit(self.prefix.fork)
        return ready

    def close(self):
        self.spare.result().close()


class DiskState:
    """One live interactive lean clone; own it using contextlib.closing."""
    def __init__(self, bridge, tape):
        from .abplus_lean import LeanDecoder
        self.bridge = bridge
        self.tape = tape
        self.no408 = False
        self.decoder = LeanDecoder()
        self._observe()
        self.origin = self.obs.logic_frames - tape.frames
        self.map_at = self.obs.logic_frames
        self.map_shifted = False

    @classmethod
    def _open(cls, instance, root, tape, alarm):
        return cls(root.fork(lean=True, alarm=alarm, reseed=tape.reseed), tape)

    @classmethod
    def start(cls, instance, seed, character=0, reseed=None, *, alarm=900):
        root = instance.env.bridge
        root.reset_mode = 'floor'
        root.character = int(character)
        instance.reset(int(seed))
        if reseed is None:
            reseed = int(seed) % (2**31-1) + 1
        from .bench_profile import NO_408
        game = cls._open(instance, root, Tape(int(seed), int(character), int(reseed)), alarm)
        if getattr(instance,'profile',None)==NO_408:
            # The pool is rebuilt on every reset; forked descendants inherit it.
            game.no408 = True
            answer = game.bridge.lua("local p=Game():GetItemPool(); p:RemoveCollectible(408); return tostring(p:RemoveCollectible(408))")
            if answer.strip()!='false':
                game.close()
                raise RuntimeError('408 still present in AB+ pool')
        return game

    def set_full(self, enabled):
        """Change the clone's observation only. Never advance game time or change the root."""
        from .schema_full import is_full
        if is_full(self.obs.visible_v3_frame) == enabled:
            return
        self.bridge.lua('ABP_GYM_FULL = ' + ('true' if enabled else 'false') + '; return "ok"')
        self._observe()
        if is_full(self.obs.visible_v3_frame) != enabled:
            raise RuntimeError('full observation requires the matching native engine and Lua bridge')

    def _observe(self):
        from .abplus_lean import read_lean
        self.bridge._send({'cmd': 'obs'})
        self.obs = read_lean(self.bridge, self.decoder)

    def step(self, action, repeat=4):
        """Apply a 5- or 6-component control. A repeat of 1..3 saves sub-decisions."""
        self.send_step(action,repeat)
        return self.receive_step()

    def send_step(self,action,repeat=4):
        from .abplus import action_code
        code = action_code(*action)
        self.tape.append(code, repeat)
        self.bridge.step_line(*action[:4], repeat=repeat, pill=action[4],
                              drop=action[5] if len(action) == 6 else 0)

    def receive_step(self):
        from .abplus_lean import read_lean
        prior = self.obs
        before = prior.inv
        self.obs = read_lean(self.bridge, self.decoder)
        if self.obs.room[4:6]!=prior.room[4:6] or self.obs.clear!=prior.clear:
            self.map_at = self.obs.logic_frames
            self.map_shifted = False
        elif self.obs.logic_frames-self.map_at >= MAP_INTERVAL:
            if self.map_shifted:
                self._observe()
                self.map_shifted = False
            self.map_at = self.obs.logic_frames
        if self.obs.inv is not before and self.obs.inv.tobytes() != before.tobytes():
            self.tape.words[-1] |= INV_BOUNDARY
        self.tape.frames = self.obs.logic_frames - self.origin
        return self.obs

    def give(self, items):
        from .tok_lab import transplant_lua
        ids = [int(i) for i in items]
        if self.no408 and 408 in ids:
            raise ValueError('408 is excluded by this benchmark profile')
        self.bridge.lua(transplant_lua(ids))
        self.tape.give(ids)
        self._observe()
        self.map_at = self.obs.logic_frames
        self.map_shifted = False

    def enter_generated_room(self, kind):
        """Explicit, replayable synthetic entrance. Leave layout, goods and prices to AB+."""
        kind = int(kind)
        result = self.bridge.lua(f'''
local rooms = Game():GetLevel():GetRooms()
for i=0, rooms.Size-1 do
    local r=rooms:Get(i)
    if r.Data and r.Data.Type=={kind} and r.SafeGridIndex>=0 and r.SafeGridIndex<169 then
        Game():ChangeRoom(r.SafeGridIndex)
        return 'entered'
    end
end
return 'missing'
''')
        if result.strip() != 'entered':
            raise StateMismatch(f'no room of type {kind} on this floor')
        self.tape.events.append([len(self.tape.words),'room',[kind]])
        self.tape.check = ''

    def stage_start(self, stage):
        """Explicit synthetic entrance, never inferred from an observed floor."""
        stage = int(stage)
        if self.tape.words or not 2 <= stage <= 8:
            raise ValueError('stage_start needs an untouched floor run and F2..F8')
        self.bridge.lua(f"Isaac.ExecuteCommand('stage {stage}'); return 'ok'")
        self.tape.events.append([0, 'stage', [stage]])
        self.tape.check = ''
        self._observe()

    def fork(self, *, alarm=900):
        from dataclasses import replace
        tape = replace(self.tape, words=self.tape.words.copy(), events=self.tape.events.copy())
        child = type(self)(self.bridge.fork(lean=True, alarm=alarm), tape)
        child.no408 = self.no408
        # The child's mandatory query resets Lua's timer and can reveal a
        # hidden room early. Inherit the parent's last published observation
        # (the map is an immutable np.frombuffer view), not the newer query.
        child.decoder.map = child.obs.map = self.obs.map
        child.decoder.map_version = child.obs.map_version = self.obs.map_version
        if self.map_at != self.obs.logic_frames:
            child.map_at = self.map_at
            child.map_shifted = True
        return child

    def close(self):
        self.bridge.close()

    def evidence(self):
        """Use the existing Go-Explore entity/AI/grid/MT readout, not process IDs."""
        return self.bridge.lua('return ABPGX_DIGEST(false)')

    def _key(self, *, compact=False):
        # A small witness instead of storing the full entity dump at every point.
        # A mismatch must stop the caller before an invalid counterfactual is run.
        o = self.obs
        b = blake2b(digest_size=16)
        # S4 dense addresses: keep the native frame + map/inventory and MT;
        # run the much larger entity/AI Lua walk on periodic audit points.
        state = self.bridge.lua("return os.getenv('ABP_MT')") if compact else self.evidence()
        b.update(state.encode())
        b.update(str((o.room, o.inv_head, o.damage_taken)).encode())
        b.update(o.inv.tobytes())
        b.update(o.map.tobytes())
        b.update(o.visible_v3_frame)
        from .schema_full import is_full
        return ('F' if is_full(o.visible_v3_frame) else '') + ('m' if compact else '') + b.hexdigest()

    def save_state(self, path):
        self.tape.check = self._key()
        path = Path(path)
        tmp = path.with_name('.' + path.name + '.tmp')
        tmp.write_bytes(self.tape.encode())
        tmp.replace(path)

    def _replay(self, words):
        from .abplus_lean import read_lean
        begin = 0
        last_map = next((i for i in range(len(words),0,-1) if words[i-1]&MAP_SYNC),0)
        for end, word in enumerate(words, 1):
            if end == len(words) or end==last_map or word & INV_BOUNDARY:
                batch = words[begin:end]
                self.bridge._send(dict(cmd='play', actions=[w & 1023 for w in batch],
                                       repeats=[1+((w >> 10) & 3) for w in batch],
                                       repeat=4, stop_clear=False, stop_room=False))
                self.obs = read_lean(self.bridge, self.decoder)
                self.tape.check = ''
                self.tape.words.extend(batch)
                self.tape.frames = self.obs.logic_frames - self.origin
                if end==last_map:
                    self._observe()
                    self.map_at = self.obs.logic_frames
                    self.map_shifted = False
                begin = end

    @classmethod
    def load_state(cls, instance, path, *, anchor=None, alarm=900):
        """Replay from a fresh instance or matching DiskState / HotAnchor prefix."""
        record = path if isinstance(path, Tape) else Tape.decode(Path(path).read_bytes())
        if anchor is None:
            game = cls.start(instance, record.seed, record.character, record.reseed, alarm=alarm)
        else:
            a = anchor.tape
            if ((a.seed, a.character, a.reseed) != (record.seed, record.character, record.reseed)
                    or record.words[:len(a.words)] != a.words
                    or record.events[:len(a.events)] != a.events
                    or any(e[0] < len(a.words) for e in record.events[len(a.events):])):
                raise ValueError('anchor is not a prefix of this state')
            game = anchor.fork()
        ready = False
        try:
            for index, kind, items in record.events[len(game.tape.events):]:
                game._replay(record.words[len(game.tape.words):index])
                if kind == 'give':
                    game.give(items)
                elif kind == 'room':
                    game.enter_generated_room(*items)
                elif kind == 'stage':
                    game.stage_start(*items)
                else:
                    raise ValueError(kind)
            game._replay(record.words[len(game.tape.words):])
            game.set_full(record.check.startswith('F'))
            actual = game._key(compact=record.check.startswith(('m','Fm')))
            if game.tape.frames != record.frames or actual != record.check:
                raise StateMismatch(f'seed {record.seed}: state diverged at {game.tape.frames}/{record.frames} '
                                    f'frames ({actual} != {record.check})')
            game.tape.check = actual
            ready = True
            return game
        finally:
            if not ready:
                game.close()
