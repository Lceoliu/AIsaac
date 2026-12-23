# isaac-abplus-gym

[English](README.md) | 简体中文

![Platform](https://img.shields.io/badge/Platform-Linux%20x86--64-informational)
![Game](https://img.shields.io/badge/Game-Afterbirth%2B%20v1.06.T1-success)
![SDK](https://img.shields.io/badge/SDK-0.2.0-blue)
[![License](https://img.shields.io/badge/License-GPL--3.0-lightgrey)](LICENSE)

直接跑在《以撒的结合：胎衣+》（Afterbirth+）**原版 Linux 程序**上的 Gymnasium 环境：自带虚拟时钟、无像素渲染、`fork()` 实时分叉、磁盘确定性回放和同起点配对评测。

## 为什么做这个

想在《以撒的结合》真机上跑强化学习，按正常玩法刚起步就会撞上四堵墙：

1. **锁死 30 帧/秒逻辑 tick**：100 小时游戏时间就是实打实 100 小时。调个奖励函数、换组超参，一天就没了。
2. **算力全花在画没人看的像素上**：哪怕开了无头模式，渲染管线照样狂甩 GL Draw Call，可策略真正要的只是实体列表和地形格子。
3. **重置慢，更没法中途分叉**：想从同一帧房间状态试两种走法，或者战斗打到一半拉出好几条分支？原版引擎压根没给你留快照或分叉的口子，重开还得从头熬。
4. **自己仿一个迟早翻车**：手写 Python 模拟器听着爽，敌方 AI、眼泪物理、击退和各种阴间判定稍微偏一点，策略在假游戏里乱杀，回真机直接白给。

**isaac-abplus-gym** 不重写游戏逻辑，而是用 `LD_PRELOAD` 和游戏内 Lua 桥接把时钟、渲染输出和状态生命周期接管过来：

- **真引擎、虚拟时钟、不画像素**：`sdk/engine/abp_turbo.c` 注入虚拟时钟并跳过像素生成，渲染流程照常跑，轨迹和正常渲染完全一致。
- **`Discrete(720)` 动作与 `visible-v3` 观测**：移动（9）× 射击（5）× 炸弹 × 主动道具 × 药丸/卡牌 × 丢弃，压成单个整数 `0..719`。观测是 131,072 字节的 `visible-v3` 线格式（`Dict(frame, length)`，小端 `float32`），只给玩家看得见的东西，不把内部随机数、种子或标签漏进模型。
- **POSIX `fork()` 实时分叉**：`env.unwrapped.fork()` 直接从活进程拉出独立子环境，走冷接管语义（保留游戏状态，清零本段计时、奖励账本和超时预算；模型自己的 RNN/KV 状态由调用方清空）。
- **`.abps` 磁盘快照与 S4 SQLite 池**：ABPS v1 存的是确定性动作磁带（种子、角色、重播参数、动作序列、干预事件、帧数和状态见证），不是动辄上百 MB 的内存镜像。冷恢复重放前缀，见证或帧数对不上直接抛 `StateMismatch`。`StatePool` 和 `Scheduler` 基于 SQLite，按楼层/构筑/局做均衡抽样，并复用活前缀减少冷重放。
- **批量与流式并行（`IsaacBatch`）**：底层是 Gymnasium `AsyncVectorEnv` + `spawn` + 共享观测内存。用 `park=True` 留住活锚点、用 `reuse=True` 原地重置；也可以切到非阻塞流式接口（`submit_reset` / `receive` / `submit_step`），哪个槽先完就先处理哪个，短局不用等长局。
- **配对评测（`IsaacBench v1`）**：`isaac_bridge.late_eval` 让你的策略和固定 `patrol` 基线从同一个锚点对打（`IsaacBench/ABP-Late-v1` 和 `IsaacBench/ABP-Natural-v1`），还能加 `--verify` 按报告动作重新回放核对结局。

> [!TIP]
> **分清 SDK 0.2.0（`isaacrl-abp`）和旧版 0.1.0（`abplus_gym`）**
> - 新版 **720 动作**接口请从 `sdk/` 安装（或直接用下面的 Docker 镜像）：发行包 `isaacrl-abp==0.2.0`，环境 ID `IsaacRL/ABP-v0`，观测协议 `visible-v3 / 2026111803`，评测协议 `IsaacBench v1`。
> - 从仓库根目录装的是旧版 **180 动作**的 `abplus_gym` 和它的 GPU PPO 基线。别把两套混装，也别把研究工作树里的同名 `isaac_bridge` 塞进这个环境的搜索路径。

## 快速开始（SDK 0.2.0）

### Docker：两步验收

在 Linux/amd64 上，直接载入发行镜像，或在仓库根目录（含 `Dockerfile`、`sdk/`、`docs/`）自己构建：

```bash
docker load -i isaacrl-abp-0.2.0-linux-amd64.tar.gz
# 或者从源码构建：
# docker build --platform linux/amd64 -t isaacrl/abp:0.2.0 .

IMAGE=isaacrl/abp:0.2.0
docker run --rm --network=none "$IMAGE"
```

默认命令不启动游戏，看到这行就说明离线接口没问题：

```text
... 720 actions + ABPS round trip OK (offline, no engine)
```

接着把**你自己准备好的 AB+ 运行目录**只读挂进去，跑一遍真机冒烟测试：

```bash
RUNTIME="$HOME/isaac-abplus/runtime"
RUN=(docker run --rm --init --network=none --read-only
     --tmpfs /tmp:rw,exec,size=512m,mode=1777 --shm-size=256m
     --cap-drop=ALL --security-opt=no-new-privileges
     --mount "type=bind,src=$RUNTIME,dst=/game,readonly")
"${RUN[@]}" "$IMAGE" python3 smoke.py
```

正常会依次打印 `S4 OK`、`single OK`、`batch OK`、`stream OK`——把旧游戏和分叉关掉后从磁盘冷恢复比对、S4 SQLite 调度、双槽 `IsaacBatch` 超时加锚点复用，以及流式收发全测一遍。

### Linux 源码安装

全新 Linux x86-64 环境需要 Python 3.10–3.12、`gcc`、glibc 开发头文件、OpenGL/Mesa、OpenAL 和可用的 X 显示：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./sdk
python sdk/examples/check_api.py

export ABP_HOME="$HOME/isaac-abplus"
bash sdk/engine/setup_runtime.sh --home "$ABP_HOME" --game-dir "/absolute/path/to/Afterbirth+"
python sdk/examples/smoke.py
```

`sdk/engine/setup_runtime.sh` 会把游戏复制到 `$ABP_HOME/runtime`，核对构建版本，给**副本**装上 Lua 桥接钩子，再把原生工具编进 `$ABP_HOME/tools`。不会动你的原游戏目录，也不会覆盖已经存在的 `runtime/`。

### 最简 Python 示例

```python
from contextlib import closing
import gymnasium as gym
from isaac_bridge.isaac_gym import ENV_ID, decode  # 导入时注册 IsaacRL/ABP-v0
from isaac_bridge.runtime import launch
from isaac_bridge.schema_v3 import action_code

with closing(launch("solo", 28100)) as root, \
     gym.make(ENV_ID, instance=root, task="floor", horizon=512) as env:
    obs, info = env.reset(options={"game_seed": 57})
    print(decode(obs)["P"].shape, info["schema"])
    action = action_code(3, 1, 0, 0, 0)  # 向右走，向上射
    obs, reward, terminated, truncated, info = env.step(action)
    if not (terminated or truncated):
        state = env.unwrapped.save_state()  # ABPS 字节；传路径可顺便落盘
        child, initial, start_info = env.unwrapped.fork()
        with child:
            a = child.step(10)
        restored, _ = env.reset(options={"state": state})
        b = env.step(10)
```

> [!WARNING]
> **支持边界与免责声明**
> - **非官方项目**，与 Nicalis, Inc. 和 Edmund McMillen 无关。
> - **不含任何游戏资产。** 仓库和 Docker 镜像里都没有游戏本体、Steam 客户端或账号、个人存档、解锁档、评测数据集、训练器和模型权重。
> - **版本绑死。** 原生钩子只认 **Linux x86-64《胎衣+》v1.06.T1（Steam build 22878971）**，不支持 Windows `.exe`、Repentance 或 Repentance+。挂载的 `/game` 下必须直接有 `isaac.x64`、`lib64/`、`resources/`，且副本的 `resources/scripts/main.lua` 带 `ABP_LUA` 加载钩子。如果你的安装需要桌面 Steam 会话才能启动，请在已授权本机跑，别指望隔离容器替你绕过客户端。
> - **基础镜像仅 CPU。** 镜像里只有 Python 3.10、Gymnasium 1.2.3、NumPy 1.26.4、Xvfb、Mesa 软件渲染、`libabp_turbo.so`、Lua 桥、SDK 和示例——没有 PyTorch，没有 CUDA，不开任何端口。默认用户 `10001:10001`，挂载的游戏文件要可读、`isaac.x64` 要可执行。

## SDK 0.2.0 文档与示例

完整说明看 **[docs/gym.md](docs/gym.md)**：单环境生命周期、`visible-v3` 字段定义、奖励公式、同步/流式 `IsaacBatch`、S4 `StatePool`/`Scheduler`，以及 `IsaacBench v1`（`late_eval` + `--verify`）。

- 离线契约自检：[`sdk/examples/check_api.py`](sdk/examples/check_api.py)
- 真机端到端冒烟（存读、分叉、S4、批量、流式）：[`sdk/examples/smoke.py`](sdk/examples/smoke.py)
- 策略接入示例（复现固定巡逻基线，只用于验证接线）：[`sdk/examples/agent.py`](sdk/examples/agent.py)
- 核心模块：[`schema_v3.py`](sdk/isaac_bridge/schema_v3.py) · [`isaac_gym.py`](sdk/isaac_bridge/isaac_gym.py) · [`batch_gym.py`](sdk/isaac_bridge/batch_gym.py) · [`disk_pool.py`](sdk/isaac_bridge/disk_pool.py) · [`late_eval.py`](sdk/isaac_bridge/late_eval.py) · [`late_suite.py`](sdk/isaac_bridge/late_suite.py)

<details>
<summary>旧版 0.1.0：<code>abplus_gym</code>（180 动作 + GPU PPO 基线）</summary>

仓库根目录保留着旧版 0.1.0：**180 动作**（移动 9 × 射击 5 × 炸弹 × 主动道具），最多 256 个可见实体 + `7×9×15` 地形 + 64 帧历史；自带地下室一层房间表（495 普通房 / 77 Boss 房）、202 个走位房、1–8 档单怪瞄准课程、会受伤的躲弹幕场地、Monstro 竞技场，以及 `GpuMaskablePPO` 基线（Transformer 策略、CUDA Graph 采样器、PLR、HTML 回放页、只读训练看板）。

旧版在 Linux 上的实测吞吐：单实例每核约 4,500–7,000 个逻辑帧/秒，16 个环境（32 个游戏实例）约 80 倍实时——16 核加一张 GPU，50 小时游戏时间大约跑 40 分钟。

**额外前提：** 正在运行并已登录的 Steam 客户端、Python ≥ 3.10、X 显示、`gcc`，训练 PPO 需要 CUDA GPU（评估可只用 CPU）。

```bash
pip install -e ".[baseline]"      # 只要环境的话：pip install -e .
engine/setup_runtime.sh           # 准备 ~/isaac-abplus/runtime（见 engine/README.md）
python examples/random_agent.py --episodes 3
```

训练、评估、回放和看板：

```bash
# 第 1 档：无障碍单 Horf、无敌、30 秒一局
python -m abplus_gym.scripts.train --train --out runs/tier1 \
  --tasks-file abplus_gym/catalog/mixture_target_horf.json --room-sampling mixture --episode-seconds 30 \
  --game-hours 40 --reward-profile combat-hitrate-miss --miss-cost 0.01 --miss-cap 20 --align-coef 1.0 \
  --aux-coef 1.0 --aux-distance-coef 0 --aux-balance --sampler graph --async-train \
  --envs 16 --eval-instances 6 --eval-replays 8

python -m abplus_gym.scripts.evaluate --checkpoint runs/tier1/checkpoints/<checkpoint> \
  --tasks-file abplus_gym/catalog/mixture_target_horf.json --seeds range:2147490000:64 \
  --out runs/tier1/eval --instances 6 --device cpu --replays 16
python -m abplus_gym.scripts.replay_view runs/tier1/eval/replays.html runs/tier1/eval=greedy
python -m abplus_gym.scripts.dashboard --train-dir runs     # http://127.0.0.1:8790/（只读、无认证）

python -m unittest discover -s tests                       # 旧版单测，无需游戏
```

旧版文档：[environment.md](docs/environment.md) · [rewards.md](docs/rewards.md) · [training.md](docs/training.md) · [bridge.md](docs/bridge.md) · [engine/README.md](engine/README.md)

</details>

## 仓库目录

| 路径 | 内容 |
| --- | --- |
| `sdk/isaac_bridge/` | **SDK 0.2.0**（`isaacrl-abp`）：`IsaacRL/ABP-v0`、`visible-v3`、`IsaacBatch`、ABPS v1、S4 `StatePool`/`Scheduler`、`IsaacBench v1`（`late_eval` / `late_suite`） |
| `sdk/engine/` | 0.2.0 原生加速层（`abp_turbo.c`、`abp_v3_native.c`、头文件、GL 清单、`setup_runtime.sh`、`run_instance.sh`） |
| `sdk/examples/` | `check_api.py`、`smoke.py`、`agent.py` |
| `Dockerfile` | 仅 CPU 的 Linux/amd64 镜像（SDK 0.2.0 与 `IsaacBench v1`） |
| `docs/gym.md` | SDK 0.2.0、Docker、S4 与 `IsaacBench v1` 完整说明 |
| `abplus_gym/` | 旧版 0.1.0 环境（180 动作）、房间目录、Lua 桥（`mod/`）、`GpuMaskablePPO` 基线、`scripts/` |
| `engine/` | 旧版 0.1.0 `abp_turbo.c`、GL 清单、安装与启动脚本、[engine/README.md](engine/README.md) |
| `examples/` | 旧版 0.1.0 [`random_agent.py`](examples/random_agent.py) |
| `tools/` | 从运行中引擎重建房间目录的 [`room_catalog.py`](tools/room_catalog.py) |
| `docs/` | 旧版文档：`environment.md`、`rewards.md`、`training.md`、`bridge.md` |
| `tests/` | 旧版单元测试（无需游戏） |

## 许可证

GPL-3.0，见 [LICENSE](LICENSE)。《以撒的结合》及其内容归其所有者；本项目只与你自己拥有的游戏副本交互。
