from collections import deque

DEFAULT_WEIGHTS = 'exit=3,boss=2,room=1,explore=0.5,damage=1,hurt=0.75,death=2,timeout=1,time=0.002'

def parse_reward(text):
    """The trainer's reward terms ('name=weight,...') as a dict with every floor term."""
    w = {k: 0.0 for k in ('exit', 'boss', 'room', 'explore', 'damage', 'hurt', 'death', 'timeout', 'time')}
    for kv in (text or DEFAULT_WEIGHTS).split(','):
        if kv.strip():
            k, v = kv.split('=')
            w[k.strip()] = float(v)
    return w


def step_reward(damage, hurt, done, events, w, run):
    """Compute the per-decision reward from damage, outcome and room events."""
    r = w['damage'] * damage - w['hurt'] * hurt - w['time']
    if done == 1:
        r += w['exit']
    elif done == 2:
        r -= w['death']
    elif done == 3:
        r -= w['timeout']
    r += w['room'] * bool(events & 1) + w['explore'] * bool(events & 2) + w['boss'] * bool(events & 4)
    if run:
        r += w['exit'] * bool(events & 8)
    return r


def end_reward(done, w):
    """Return the floor completion, death or time-limit component of the reward."""
    return w['exit'] if done == 1 else -w['death'] if done == 2 else -w['timeout'] if done == 3 else 0.0


def rewind_cfg(cfg):
    """Return the ledger's enabled, interest, time-reversal and cap settings."""
    return (int(getattr(cfg, 'rewind', 0)), int(getattr(cfg, 'rewind_interest', 1)), int(getattr(cfg, 'rewind_time', 0)),
            float(getattr(cfg, 'rewind_cmax', 4.0)))


class RewindLedger:
    """Track reversible rewards since the latest checkpoint and flag rewinds beyond the episode start."""

    def __init__(self, cfg, gamma, w):
        self.on, self.interest, self.rtime, self.cmax = cfg
        self.gamma, self.wt = float(gamma), float(w['time'])
        self.led = []

        self.ck_seen = False
        self.crossed = False

    def step(self, r, rewind, end=0.0, events=0):
        """Correct reward for a rewind, preserving terminal terms and non-refundable time."""
        if not self.on:
            return r
        rewind = int(rewind)
        if rewind & 127 and not self.ck_seen:
            self.crossed = True
        if rewind & 128:
            self.ck_seen = True
        if rewind & 127:
            n = len(self.led)
            if self.interest:
                back = -sum(min(self.gamma ** -(n - j), self.cmax) * x for j, x in enumerate(self.led))
            else:
                back = -sum(self.led)
            self.led = []
            return -self.wt + back + float(end)
        exit_ck = bool((rewind & 128) and (int(events) & 8))
        if exit_ck:
            self.led = []
        self.led.append(r if self.rtime else r + self.wt)
        if (rewind & 128) and not exit_ck:
            self.led = []
        return r
