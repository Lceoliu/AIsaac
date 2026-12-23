"""Random actions in AB+ normal rooms: one instance, a few episodes, the reward of one profile.

    python examples/random_agent.py [--episodes 3] [--seconds 30] [--port 27950] [--tasks mixture_positioning_rooms.json]

Needs the installation (engine/setup_runtime.sh, $ABP_HOME) and a running, logged-in Steam client. Every
episode is a pure function of its seed: the task mixture picks the room, the entrance and the start.
"""
import argparse
from pathlib import Path

import numpy as np

import abplus_gym
from abplus_gym.abplus import AbplusTransformerEnv, launch_abplus, stop_abplus
from abplus_gym.abplus_reward import REWARDS
from abplus_gym.abplus_tasks import TaskSampler
from abplus_gym.abplus_worker import observation_options

CATALOG = Path(abplus_gym.__file__).resolve().parent / 'catalog'
PROFILE = 'combat-hitrate-miss'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--episodes', type=int, default=3)
    p.add_argument('--seconds', type=float, default=30.0, help='episode deadline in game seconds')
    p.add_argument('--port', type=int, default=27950)
    p.add_argument('--tasks', default='mixture_positioning_rooms.json', help='a file of abplus_gym/catalog')
    p.add_argument('--seed', type=int, default=2147490000, help='first episode seed')
    args = p.parse_args()
    proc = launch_abplus('example', args.port)            # render-lite 'exact' mode, bridge mod of the package
    env = None
    rng = np.random.default_rng(0)
    try:
        env = AbplusTransformerEnv(port=args.port, max_episode_frames=int(args.seconds * 30),
                                   **observation_options(PROFILE))
        env.bridge.binary_obs = True                       # binary observations (bridge v2)
        env.bridge.lineage_mode = 3                        # every doors-blocking enemy counts for the reward
        env.bridge.tasks = TaskSampler.from_file(CATALOG / args.tasks)
        reward = REWARDS[PROFILE]()
        for episode in range(args.episodes):
            seed = args.seed + episode
            obs, info = env.reset(options={'arena_seed': seed, 'bombs': 0})
            reward.reset(env.raw_obs, info.get('task', 'normal'))
            total, frames = 0.0, 0
            while True:
                mask = env.action_masks()                  # 45 move x shoot, then bomb, then active item
                action = np.array([rng.integers(45), 0, 0])
                action[1] = rng.integers(2) if mask[46] else 0
                obs, _, terminated, truncated, info = env.step(action)
                parts = reward.step(env.raw_obs, info['outcome'], info['elapsed_frames'] - frames)
                frames = info['elapsed_frames']
                total += sum(parts.values())
                if terminated or truncated:
                    break
            print(f"seed {seed}: room {info.get('room_variant', env.raw_obs['room'].get('variant'))}, "
                  f"{info['outcome']} after {frames / 30:.1f} s, {PROFILE} return {total:.2f} "
                  f"({', '.join(f'{k} {v:.2f}' for k, v in reward.totals.items())})")
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            stop_abplus(proc, 'example')


if __name__ == '__main__':
    main()
