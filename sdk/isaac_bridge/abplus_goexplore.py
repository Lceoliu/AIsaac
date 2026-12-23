"""AB+ instance lifecycle shared by cold starts, replay and forks."""
import hashlib
import os
import signal
import time
from dataclasses import dataclass


from .abplus import ABP_HOME, AbplusTransformerEnv, kill_abplus, launch_abplus, stop_abplus
from .abplus_tasks import TaskSampler


DIGEST_LUA = r'''
function ABPGX_DIGEST(diag)
  local game = Game()
  local room = game:GetRoom()
  local level = game:GetLevel()
  local function n(x)
    if type(x) == 'number' then return string.format('%.17g', x) end
    return tostring(x)
  end
  local function v(p)
    if p == nil or p == 'x' then return tostring(p) end
    return n(p.X) .. ',' .. n(p.Y)
  end
  local function try(f)
    local ok, r = pcall(f)
    if ok then return r end
    return 'x'
  end
  local out = {}
  local function add(...) out[#out + 1] = table.concat({...}, '|') end
  add('G', n(game:GetFrameCount()), n(room:GetFrameCount()), tostring(room:IsClear()), n(room:GetAliveEnemiesCount()),
      n(try(function() return room:GetAwardSeed() end)), n(try(function() return room:GetDecorationSeed() end)),
      n(try(function() return room:GetSpawnSeed() end)),
      n(try(function() return level:GetCurrentRoomDesc().SpawnSeed end)),
      n(try(function() return game:GetSeeds():GetStartSeed() end)))
  add('M', tostring(os.getenv('ABP_MT')))
  for i = 0, game:GetNumPlayers() - 1 do
    local p = Isaac.GetPlayer(i)
    add('P', v(p.Position), v(p.Velocity), n(p:GetHearts()), n(p:GetSoulHearts()), n(p:GetMaxHearts()),
        n(p.FireDelay), n(p.MaxFireDelay), n(p:GetDamageCooldown()), n(p:GetTotalDamageTaken()),
        n(p:GetHeadDirection()), n(p:GetFireDirection()), n(p:GetMovementDirection()), n(p:GetSprite():GetFrame()),
        n(p.FrameCount), n(p.InitSeed), n(p.DropSeed), n(p.TearHeight), n(p.TearFallingSpeed), n(p.ShotSpeed),
        n(p.Damage), n(p.MoveSpeed), n(p:GetNumBombs()), n(p:GetNumCoins()), n(p:GetNumKeys()),
        n(p.EntityCollisionClass), n(p.GridCollisionClass), tostring(p.Visible), tostring(p.ControlsEnabled),
        n(try(function() return p:GetDropRNG():GetSeed() end)))
  end
  local ents, order, idx = {}, {}, {}
  for _, e in ipairs(Isaac.GetRoomEntities()) do
    order[#order + 1] = n(e.Type) .. '.' .. n(e.Variant) .. '.' .. n(e.InitSeed)
    idx[#idx + 1] = n(e.Index)
    if e.Type ~= 1 then
      local f = {'E', n(e.Type), n(e.Variant), n(e.SubType), n(e.InitSeed), n(e.DropSeed), v(e.Position),
        v(e.Velocity), n(e.HitPoints), n(e.MaxHitPoints), n(e.FrameCount), tostring(e.Visible),
        n(e.EntityCollisionClass), n(e.GridCollisionClass), n(e.CollisionDamage), n(e.Size), n(e.SpawnerType),
        n(e.SpawnerVariant), n(e:GetSprite():GetFrame()), tostring(e:IsDead()),
        n(try(function() return e:GetDropRNG():GetSeed() end))}
      local npc = e:ToNPC()
      if npc then
        f[#f + 1] = table.concat({n(npc.State), n(npc.StateFrame), n(npc.ProjectileCooldown),
          n(npc.ProjectileDelay), n(npc.I1), n(npc.I2), v(npc.V1), v(npc.V2),
          v(try(function() return npc.TargetPosition end)), n(npc:GetChampionColorIdx())}, ',')
      end
      local tear = e:ToTear()
      if tear then
        f[#f + 1] = table.concat({n(tear.Height), n(tear.FallingSpeed),
          n(try(function() return tear.FallingAcceleration end)), n(tear.Scale),
          n(try(function() return tear.TearFlags end))}, ',')
      end
      local pr = e:ToProjectile()
      if pr then
        f[#f + 1] = table.concat({n(pr.Height), n(pr.FallingSpeed), n(pr.FallingAccel), n(pr.Scale),
          n(try(function() return pr.ProjectileFlags end))}, ',')
      end
      local ef = e:ToEffect()
      if ef then
        f[#f + 1] = table.concat({n(try(function() return ef.Timeout end)), n(try(function() return ef.State end)),
          n(try(function() return ef.LifeSpan end))}, ',')
      end
      ents[#ents + 1] = table.concat(f, '|')
    end
  end
  table.sort(ents)
  for _, s in ipairs(ents) do out[#out + 1] = s end
  for i = 0, room:GetGridSize() - 1 do
    local g = room:GetGridEntity(i)
    if g then add('R', n(i), n(g:GetType()), n(g:GetVariant()), n(g.State), n(g.CollisionClass)) end
  end
  local paths = {}
  for i = 0, room:GetGridSize() - 1 do
    local c = try(function() return room:GetGridPath(i) end)
    if c ~= 0 then paths[#paths + 1] = n(i) .. ':' .. n(c) end
  end
  add('Q', table.concat(paths, ' '))
  if diag then
    add('D', 'turbo', tostring(os.getenv('ABP_TURBO_COUNTERS')))
    add('D', 'frames', n(Isaac.GetFrameCount()))
    add('D', 'order', table.concat(order, ' '))
    add('D', 'index', table.concat(idx, ' '))
  end
  return table.concat(out, '\n')
end
return 'ok'
'''

@dataclass
class GxConfig:
    """Everything a worker and an archive need (picklable: goes to the spawned workers)."""
    # cells and selection
    cell_px: float = 80.0
    hp_buckets: int = 10
    progress_bonus: float = 2.0
    hurt_factor: float = 0.5
    max_fails: int = 3
    retry_mismatch: int = 1       # a return whose digest differs is repeated once in the same instance (0: no)
    # exploration
    explore_steps: int = 50
    repeat_prob: float = 0.9
    aim_prob: float = 0.5
    bomb_prob: float = 0.01
    hurt_ends: bool = False
    # episode
    frames_per_decision: int = 4
    start_hp: int = 6
    bombs: int = 1
    lineage_mode: int = 3
    # instances
    mode: str = 'exact'
    bridge_lua: str = ''
    preload: str = ''             # libabp_turbo.so for the instances ('' = $ABP_HOME/tools)
    al_stopped: bool = True
    stub_list: str = ''           # ABP_STUB_LIST for the instances ('' = the mode's own list)
    nice: int = 10
    recycle_rss_mib: float = 600.0
    die_with_parent: bool = False # the instance gets SIGKILL when its launching process ends (abplus.launch_abplus)


class ExploreEnv(AbplusTransformerEnv):
    """AbplusTransformerEnv that hands out the raw observation (exploration needs no policy input)."""

    def encode_observation(self, obs):
        return obs


def make_env(port, cfg, spec):
    """The environment of a task spec: {'spec': {weights, normal, boss}, 'target', 'seconds'} (abplus_groups style)."""
    frames = int(round(float(spec['seconds']) * 30))
    env = ExploreEnv(port=port, max_episode_frames=frames, deadline_s=float(spec['seconds']),
                     frames_per_decision=int(cfg.frames_per_decision))
    env.bridge.binary_obs = True
    env.bridge.lineage_mode = int(cfg.lineage_mode)
    env.bridge.invincible = False
    env.bridge.miss_cap = 0
    env.bridge.target = spec.get('target')
    s = spec['spec']
    env.bridge.tasks = TaskSampler(s['weights'], s['normal'], s['boss'], (spec.get('target') or {}).get('arms'))
    return env


class Instance:
    """One AB+ process and its environment for Go-Explore tasks."""

    def __init__(self, name, port, cfg, spec):
        self.name, self.port, self.cfg, self.spec = name, port, cfg, spec
        self.proc = self.env = None
        self.digest_ready = False
        self.launches = 0
        self.launch()

    def launch(self):
        extra = {}
        if self.cfg.preload:
            extra['ABP_PRELOAD'] = self.cfg.preload
        if self.cfg.al_stopped:
            extra['ABP_AL_STOPPED'] = '1'
        if self.cfg.stub_list:
            extra['ABP_STUB_LIST'] = self.cfg.stub_list

        home = ABP_HOME / 'instances' / self.name.lower()
        self.port_file = home / 'bridge_port'
        self.stack_dir = home / 'stalls' / 'stacks'
        try:
            self.stack_dir.mkdir(parents=True, exist_ok=True)
            self.port_file.unlink()
        except FileNotFoundError:
            pass
        except OSError:
            pass
        extra['ISAAC_RL_PORT_FILE'] = str(self.port_file)
        extra['ABP_STACK_DUMP_DIR'] = str(self.stack_dir)
        self.proc = launch_abplus(self.name, self.port, self.cfg.mode, bridge_lua=self.cfg.bridge_lua or None,
                                  nice=self.cfg.nice, extra_env=extra or None,
                                  die_with_parent=getattr(self.cfg, 'die_with_parent', False))
        self.env = make_env(self.port, self.cfg, self.spec)
        self.env.bridge.port_file = str(self.port_file)
        self.env.bridge.process_exit = self.proc.poll   # the connect loop gives up at once when the game has ended
        self.digest_ready = False
        self.launches += 1

    def close(self):
        try:
            if self.env is not None:
                self.env.close()
        except Exception:
            pass
        finally:
            self.env = None
            if self.proc is not None:
                stop_abplus(self.proc, self.name)
                try:
                    self.proc.wait(timeout=30)
                except Exception:
                    kill_abplus(self.proc, self.name)
                self.proc = None

    def kill(self):
        """Force-stop the engine and its children."""
        env, self.env = self.env, None
        if env is not None:
            try:
                env.bridge.abort()
            except Exception:
                pass
        proc, self.proc = self.proc, None
        self.digest_ready = False
        return kill_abplus(proc, self.name)

    def retire(self):
        """End only the root engine, leaving active forks alive."""
        env, self.env = self.env, None
        if env is not None:
            try:
                env.bridge.abort()
                if env.bridge._sock is not None:
                    env.bridge._sock.close()
                    env.bridge._sock = None
            except Exception:
                pass
        proc, self.proc = self.proc, None
        self.digest_ready = False
        if proc is not None:
            try:
                os.kill(proc.pid, signal.SIGKILL)
            except OSError:
                pass
            try:
                proc.wait(timeout=10)
            except Exception:
                pass

    def relaunch(self, hard=False):
        """A new process for this instance; hard: the old one killed (kill) instead of closed."""
        if hard:
            self.kill()
        else:
            self.close()
        time.sleep(1.0)
        self.launch()

    def rss_mib(self, field='VmRSS'):
        """Read resident memory in MiB from the game process status."""
        try:
            with open(f'/proc/{self.proc.pid}/status') as f:
                for line in f:
                    if line.startswith(field + ':'):
                        return int(line.split()[1]) / 1024
        except (AttributeError, OSError, ValueError):
            pass
        return 0.0

    def reset(self, seed):
        obs, info = self.env.reset(options={'arena_seed': int(seed), 'start': (int(self.cfg.start_hp), 1.0),
                                            'bombs': int(self.cfg.bombs)})
        if not self.digest_ready:   # the bridge connects on the first reset; the function lives in its Lua state
            if self.env.bridge.lua(DIGEST_LUA) != 'ok':
                raise RuntimeError('digest function not installed')
            counters = self.env.bridge.lua("return tostring(os.getenv('ABP_TURBO_COUNTERS'))") or ''
            if self.cfg.al_stopped and 'al_stopped=' not in counters:
                raise RuntimeError(f'al_stopped needs a libabp_turbo.so with ABP_AL_STOPPED, got {counters!r}: '
                                   f'build sdk/engine/abp_turbo.c and pass it as preload')
            self.digest_ready = True
        return obs, info

    def digest_text(self, diag=False):
        return self.env.bridge.lua(f'return ABPGX_DIGEST({"true" if diag else "false"})')

    def digest(self):
        return hashlib.blake2b(self.digest_text().encode('utf8'), digest_size=16).hexdigest()
