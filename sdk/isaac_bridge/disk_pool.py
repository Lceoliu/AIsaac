"""S4. A disk pool stores one action tape per run, not per restore point.

The public address is (seed, executed command count). Different campaigns with
conflicting tapes must use separate pools. The scheduler groups reads by prefix;
it never hands a cached anchor to a caller that can advance or mutate it.
"""
from collections import Counter, OrderedDict, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
import random
import sqlite3
from time import monotonic
from typing import NamedTuple
import zlib

from .disk_state import DiskState, HotAnchor, MAP_INTERVAL, MAP_SYNC, Tape


class Ticket(NamedTuple):
    step: int
    frame: int
    floor: int
    room: int
    build: tuple
    combat: bool
    check: str


SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
 seed INTEGER PRIMARY KEY, source TEXT NOT NULL, split TEXT NOT NULL,
 entrance INTEGER, donor INTEGER, donor_floor INTEGER, tape BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS builds (id INTEGER PRIMARY KEY, inventory TEXT UNIQUE NOT NULL);
CREATE TABLE IF NOT EXISTS states (
 seed INTEGER, step INTEGER, frame INTEGER, floor INTEGER, room INTEGER,
 build INTEGER, combat INTEGER, witness TEXT NOT NULL,
 PRIMARY KEY(seed,step)
) WITHOUT ROWID;
-- Planning scans these small strata, never ORDER BY RANDOM() over the frames.
CREATE TABLE IF NOT EXISTS strata (
 floor INTEGER, build INTEGER, seed INTEGER, combat INTEGER, n INTEGER,
 PRIMARY KEY(floor,build,seed,combat)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS accepted (
 seed INTEGER PRIMARY KEY, matched INTEGER, full INTEGER, takeover INTEGER
);
"""


def mark_map_sync(tape,points):
    """Reconstruct refresh barriers from actual ticks; a door can cut a repeat short."""
    location,at = None,0
    for t,frame,floor,room in points:
        if location is None:
            location = floor,room
            if t>1 and tape.events and tape.events[-1][0]==t-1:
                at = frame-1-((tape.words[t-1]>>10)&3)
        if location!=(floor,room) or frame-at>=MAP_INTERVAL:
            tape.words[t-1] |= MAP_SYNC
            at,location = frame,(floor,room)


class StatePool:
    def __init__(self, path, *, readonly=False):
        path = Path(path)
        if readonly:
            self.db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True)
        else:
            self.db = sqlite3.connect(path)
            self.db.executescript(SCHEMA)
        self.tapes = OrderedDict()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.db.close()

    def add(self, tape, source, points, *, entrance=1, donor=None, donor_floor=None,
            proof=None, takeover=None):
        """Commit one run atomically. Restarting ingestion is idempotent."""
        seed, raw = tape.seed, tape.encode()
        prev = self.db.execute('SELECT source,tape,donor,donor_floor,entrance FROM runs WHERE seed=?',(seed,)).fetchone()
        if prev is not None:
            if prev != (source,raw,donor,donor_floor,entrance):
                raise ValueError(f'conflicting S4 run for seed {seed}')
            return 0
        # Never split siblings of a run or transplants from the same donor seed.
        key = seed if donor is None else donor
        split = 'holdout' if random.Random(key).randrange(10)==0 else 'train'
        groups, ids, rows = Counter(), {}, []
        with self.db as db:
            db.execute('INSERT INTO runs VALUES(?,?,?,?,?,?,?)',
                       (seed,source,split,entrance,donor,donor_floor,raw))
            for step,frame,floor,room,build,combat,check in points:
                if build not in ids:
                    inv = json.dumps(build,separators=(',',':'))
                    db.execute('INSERT OR IGNORE INTO builds(inventory) VALUES(?)',(inv,))
                    ids[build] = db.execute('SELECT id FROM builds WHERE inventory=?',(inv,)).fetchone()[0]
                bid = ids[build]
                groups[floor,bid,seed,int(combat)] += 1
                rows.append((seed,step,frame,floor,room,bid,int(combat),check))
            db.executemany('INSERT INTO states VALUES(?,?,?,?,?,?,?,?)',rows)
            db.executemany('INSERT INTO strata VALUES(?,?,?,?,?)',[(*k,n) for k,n in groups.items()])
            if proof is not None:
                assert proof['matched']==proof['points']==len(rows)
                db.execute('INSERT INTO accepted VALUES(?,?,?,?)',(seed,len(rows),proof['full'],takeover))
        return len(rows)

    def ingest(self, folder, *continuations, audits=None):
        """Ingest finalized shards. A certified build admits only complete passes.

        A continuation may replace an identical prefix before insertion. Never
        concatenate the prefix twice. Publish certified pools into a fresh DB.
        """
        selected = {}
        self.rejected = []
        folders = (folder,*continuations)
        if audits is not None and len(audits)!=len(folders):
            raise ValueError('supply one audit directory per shard directory')
        for i,base in enumerate(folders):
            proofs = {}
            if audits is not None:
                for path in Path(audits[i]).glob('lane-*.jsonl'):
                    for line in path.read_text().splitlines():
                        result = json.loads(line)
                        proofs[result['seed']] = result
            for file in sorted(Path(base).glob('*.s4')):
                seed = int(file.stem)
                proof = proofs.get(seed)
                if audits is not None and (not proof or 'failure' in proof
                         or proof['matched']!=proof['points'] or not proof['matched']):
                    self.rejected.append(dict(seed=seed,folder=i,reason=(proof or {}).get('failure','incomplete')))
                    continue
                if seed in selected:
                    prev = json.loads(zlib.decompress(selected[seed][0].read_bytes()))
                    nxt = json.loads(zlib.decompress(file.read_bytes()))
                    a,b = [Tape.decode(bytes.fromhex(x['tape'])) for x in (prev,nxt)]
                    if not (nxt.get('cold_takeover')==len(a.words) and a.words==b.words[:len(a.words)]
                            and prev['points']==nxt['points'][:len(prev['points'])]
                            and prev['builds']==nxt['builds'][:len(prev['builds'])]
                            and a.events==b.events and (a.reseed,a.character)==(b.reseed,b.character)):
                        raise ValueError(f'not a verified continuation of {seed}')
                selected[seed] = file,proof
        added = 0
        for file,proof in selected.values():
            rec = json.loads(zlib.decompress(file.read_bytes()))
            tape = Tape.decode(bytes.fromhex(rec['tape']))
            assert tape.seed==rec['seed']==int(file.stem)
            inv = [tuple(map(tuple,b)) for b in rec['builds']]
            donor, donor_floor, _ = rec['donor'] or (None,None,None)
            added += self.add(tape,rec['source'],
                              (Ticket(t,f,l,r,inv[b],c,w) for t,f,l,r,b,c,w in rec['points']),
                              entrance=rec['entrance'],donor=donor,donor_floor=donor_floor,
                              proof=proof,takeover=rec.get('cold_takeover'))
        if audits is not None:
            admitted = {s for s, in self.db.execute('SELECT seed FROM accepted')}
            all_seeds = {s for s, in self.db.execute('SELECT seed FROM runs')}
            if admitted!=all_seeds or admitted!=set(selected):
                raise ValueError('certified build requires a fresh or identical database')
        return added

    def tape(self, seed):
        if seed not in self.tapes:
            raw, = self.db.execute('SELECT tape FROM runs WHERE seed=?',(seed,)).fetchone()
            tape = Tape.decode(raw)
            mark_map_sync(tape,self.db.execute(
                    'SELECT step,frame,floor,room FROM states WHERE seed=? ORDER BY step',(seed,)))
            self.tapes[seed] = tape
            if len(self.tapes)>32:
                self.tapes.popitem(last=False)
        self.tapes.move_to_end(seed)
        return self.tapes[seed]

    def read(self, address):
        seed, step = address
        frame,check = self.db.execute('SELECT frame,witness FROM states WHERE seed=? AND step=?',
                                      (seed,step)).fetchone()
        tape = self.tape(seed)
        return replace(tape,words=tape.words[:step],frames=frame,check=check,
                       events=[event for event in tape.events if event[0]<=step])

    def export(self, address, path):
        Path(path).write_bytes(self.read(address).encode())

    def plan(self, count, *, seed, floors=None, source=None, split=None, combat=None,
             burst=8, builds=None, items=(), exclude=(), workers=1):
        """Balanced floor -> actual build -> run, without replacement.

        Return ordered batches of co-located addresses. One pass over builds
        before reusing a frequent build. A shortage is returned, not padded.
        If workers would be idle, split the busiest run into contiguous slices.
        Each additional slice costs one cold prefix but keeps the sample fixed.
        """
        rng = random.Random(seed)
        if items or exclude:
            valid = []
            for bid,raw in self.db.execute('SELECT id,inventory FROM builds'):
                inventory = {item for item,_ in json.loads(raw)}
                if set(items)<=inventory and inventory.isdisjoint(exclude):
                    valid.append(bid)
            builds = valid if builds is None else sorted(set(valid).intersection(builds))
        if burst<1:
            raise ValueError('burst must be positive')
        query = 'SELECT DISTINCT floor,build,seed FROM strata JOIN runs USING(seed) WHERE 1'
        params = []
        for col,value in [('source',source),('split',split),('combat',combat)]:
            if value is not None:
                query += ' AND '+col+'=?'
                params.append(value)
        for col,values in [('floor',floors),('build',builds)]:
            if values is not None:
                query += ' AND '+col+' IN ('+','.join('?' for _ in values)+')'
                params.extend(values)
        query += ' ORDER BY floor,build,seed'
        runs = defaultdict(list)
        for level,bid,run in self.db.execute(query,params):
            runs[level,bid].append(run)
        order = defaultdict(deque)
        for key in runs:
            rng.shuffle(runs[key])
            order[key[0]].append(key[1])
        for level in order:
            rng.shuffle(order[level])
        rotation = deque(order)
        rng.shuffle(rotation)
        remaining = {}
        pending = defaultdict(list)
        while count>0 and rotation:
            level = rotation.popleft()
            bid = order[level].popleft()
            choices = runs[level,bid]
            run = choices.pop()
            key = run,level,bid
            if key not in remaining:
                sql = 'SELECT step,combat FROM states WHERE seed=? AND floor=? AND build=? ORDER BY step'
                remaining[key] = [t for t,c in self.db.execute(sql,key) if combat is None or c==combat]
            times = remaining[key]
            take = min(count,burst,len(times))
            j = rng.randrange(len(times)-take+1)
            pending[run].extend(times[j:j+take])
            del times[j:j+take]
            count -= take
            if times:
                choices.insert(0,run)
            if choices:
                order[level].append(bid)
            if order[level]:
                rotation.append(level)
        batches = [[(run,t) for t in sorted(steps)] for run,steps in pending.items()]
        if not batches or workers<=len(batches):
            return batches
        lanes = [1]*len(batches)
        for _ in range(workers-len(batches)):
            i = max(range(len(batches)),key=lambda j:len(batches[j])/lanes[j])
            if lanes[i]==len(batches[i]):
                break
            lanes[i] += 1
        return [g[len(g)*j//n:len(g)*(j+1)//n] for g,n in zip(batches,lanes) for j in range(n)]

    def stats(self):
        data = {}
        for label,col in [('floors','floor'),('source','source'),('split','split')]:
            query = f'''SELECT {col},SUM(n),COUNT(DISTINCT seed),COUNT(DISTINCT build),
                        SUM(n*combat) FROM strata JOIN runs USING(seed) GROUP BY {col} ORDER BY {col}'''
            data[label] = {key:dict(states=n,seeds=s,builds=b,combat=c)
                           for key,n,s,b,c in self.db.execute(query)}
        n,s,b,c = self.db.execute('SELECT SUM(n),COUNT(DISTINCT seed),COUNT(DISTINCT build),SUM(n*combat) FROM strata').fetchone()
        checked,full,extended = self.db.execute('SELECT SUM(matched),SUM(full),COUNT(takeover) FROM accepted').fetchone()
        data.update(verified=checked,full=full,extended=extended)
        size = self.db.execute('PRAGMA page_count').fetchone()[0]*self.db.execute('PRAGMA page_size').fetchone()[0]
        data.update(states=n,seeds=s,builds=b,combat=c,bytes=size,bytes_per_state=round(size/n,2) if n else None)
        return data


class Scheduler:
    """A bounded LRU of immutable prefix engines, owned by one replay worker."""
    def __init__(self, pool, instance, capacity=4):
        self.pool, self.instance = pool,instance
        self.capacity = capacity
        self.anchors = OrderedDict()
        self.metrics = Counter()

    def close(self):
        while self.anchors:
            self.anchors.popitem()[1][0].close()

    def load(self, address, *, retain=True):
        """Return a caller-owned, forkable game. A cache miss always uses disk."""
        seed, t = address
        record = self.pool.read(address)
        now = monotonic()
        # DiskState clones have a 900 second watchdog, including idle time.
        for old in [k for k,(_,when) in self.anchors.items() if now-when>850]:
            self.anchors.pop(old)[0].close()
        start = max((j for s,j in self.anchors if s==seed and j<=t),default=None)
        parent = None
        if start is not None:
            parent = self.anchors[seed,start][0]
            self.anchors.move_to_end((seed,start))
        game = DiskState.load_state(self.instance,record,anchor=parent)
        self.metrics['hit' if parent is not None else 'miss'] += 1
        self.metrics['cold_frames'] += record.frames
        self.metrics['replay_frames'] += record.frames - (parent.tape.frames if parent else 0)
        if retain and self.capacity and address not in self.anchors:
            self.anchors[address] = game,now
            if len(self.anchors)>self.capacity:
                self.anchors.popitem(last=False)[1][0].close()
            return game.fork()
        return game

    def stream(self, batches, *, stride=16):
        """Prefetch one cold run while serving the previous one.

        Exclusive owner of this instance until the iterator is closed. Group
        addresses by seed and sort each group (as returned by plan). SQLite
        stays on the caller's thread. Only the loader resets the root engine;
        the other thread forks idle prefixes. Each yielded game is caller-owned.
        """
        if not batches:
            return
        with ThreadPoolExecutor(2) as workers:
            def prepare(group):
                record = self.pool.read(group[0])
                self.metrics['replay_frames'] += record.frames
                self.metrics['miss'] += 1
                return workers.submit(DiskState.load_state,self.instance,record)

            pending = prepare(batches[0])
            try:
                for i,group in enumerate(batches):
                    future,pending = pending,None
                    anchor = future.result()
                    try:
                        if i+1<len(batches):
                            pending = prepare(batches[i+1])
                        j = 0
                        while j<len(group):
                            end = j+1
                            while end<len(group) and group[end][1]-group[j][1]<stride:
                                end += 1
                            with closing(HotAnchor(anchor,workers)) as hot:
                                for ref in group[j:end]:
                                    tape = self.pool.read(ref)
                                    game = DiskState.load_state(self.instance,tape,anchor=hot)
                                    self.metrics['cold_frames'] += tape.frames
                                    self.metrics['replay_frames'] += tape.frames-anchor.tape.frames
                                    self.metrics['hit'] += int(ref!=group[0])
                                    yield ref,game
                                if end<len(group):
                                    tape = self.pool.read(group[end])
                                    nxt = DiskState.load_state(self.instance,tape,anchor=hot)
                                    self.metrics['replay_frames'] += tape.frames-anchor.tape.frames
                            if end<len(group):
                                anchor.close()
                                anchor = nxt
                            j = end
                    finally:
                        anchor.close()
            finally:
                if pending is not None:
                    pending.result().close()
