"""isaac-abplus-gym: reinforcement learning on the original engine of The Binding of Isaac: Afterbirth+.

Environment (numpy + gymnasium):
  abplus.AbplusTransformerEnv   Gymnasium environment over one AB+ instance (launch_abplus / stop_abplus)
  abplus.AbplusTrainingEnv      the bridge client and the episode resets (arena, room mixture, target arenas)
  abplus_tasks.TaskSampler      room-level task mixtures (catalog/*.json)
  abplus_reward                 reward profiles (REWARDS[name])
  transformer_obs.VisibleHistory  observation encoding
PPO baseline (extra 'baseline': torch, stable-baselines3, sb3-contrib):
  abplus_vec.AbplusFrameVecEnv, gpu_ppo.GpuMaskablePPO, transformer_policy, scripts/train.py, scripts/evaluate.py
"""
__version__ = '0.1.0'
