"""Loading checkpoints written before this package got its name.

SB3 checkpoints pickle classes and schedules by module path; checkpoints of the development tree name them
'isaac_bridge.<module>'. alias_legacy_modules() maps that package onto abplus_gym (the same code) before a load.
"""
import importlib
import sys

LEGACY = 'isaac_bridge'
MODULES = ('transformer_policy', 'transformer_obs', 'gpu_ppo', 'gpu_buffer', 'gpu_env', 'graph_sampler')


def alias_legacy_modules():
    import abplus_gym
    sys.modules.setdefault(LEGACY, abplus_gym)
    for name in MODULES:
        sys.modules.setdefault(f'{LEGACY}.{name}', importlib.import_module(f'abplus_gym.{name}'))
