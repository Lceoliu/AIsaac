"""A deterministic example of the public paired-evaluation interface."""
import numpy as np


class Agent:
    def __init__(self, n_slots):
        self.t = np.zeros(n_slots, dtype=np.int64)

    def act_batch(self, obs, ids, first):
        # ids index persistent slots, not rows in this particular microbatch.
        self.t[ids[first]] = 0
        actions = 10 * (1 + (self.t[ids] // 8) % 4)
        self.t[ids] += 1
        return actions
