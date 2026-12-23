# AIsaac

[English](README.md) | 简体中文

![Platform](https://img.shields.io/badge/Platform-Linux%20x86--64-informational)
![Game](https://img.shields.io/badge/Game-Afterbirth%2B%20v1.06.T1-success)
![SDK](https://img.shields.io/badge/SDK-0.2.0-blue)
[![License](https://img.shields.io/badge/License-GPL--3.0-lightgrey)](LICENSE)

基于原生 Linux《以撒的结合：胎衣+》（Afterbirth+）原版引擎上的强化学习 Gymnasium 环境与配对评测工具：带虚拟时钟加速、无像素渲染、活进程 `fork()` 分叉、确定性磁盘恢复点和流式多进程批量调度。

## What we do

直接用 Windows 原版《以撒的结合》做强化学习，会遇到以下瓶颈：

1. **锁死 30 ticks/s 速度**：引擎把逻辑推进绑在真实时间上（60 Hz 主循环、30 逻辑帧/秒）。按照原始游戏速度来，一局的时间就得半小时起步。
2. **GL 渲染占用性能**：如果根本不需要读画面像素，而原版引擎每帧依然在做光栅化、传纹理和交换帧缓冲，占用大量CPU和GPU性能。
3. **没有快照和复原能力**：原版种子只能从一层重开，没法冻结房间、从同一帧分出两条分支做对比，也没法把定格存储某个中途状态做复现和 Benchmark。
4. **自己重写物理一定会漂移**：用 Python/Rust 手写一套模拟器，敌人 AI、泪弹物理、碰撞判定、道具协同和切房边界条件迟早跟原版对不上。

**AIsaac** 让未经修改的 `isaac.x64` 原版二进制继续负责全部仿真，只在外面包一层控制与加速：

- **虚拟时钟与无像素渲染（`abp_turbo.c` + `abp_bridge.lua`）**：`LD_PRELOAD` 库（[`sdk/engine/abp_turbo.c`](sdk/engine/abp_turbo.c)）接管主线程时间读取并跳过像素输出（保留渲染逻辑路径），配合游戏内 Lua 桥（[`sdk/isaac_bridge/data/abp_bridge.lua`](sdk/isaac_bridge/data/abp_bridge.lua)）。轨迹与正常渲染一致，但省掉像素开销，也不必等待真实时间。
- **严格可见观测边界（`IsaacRL/ABP-v0`）**：`Discrete(720)` 动作空间（`移动 × 射击 × 炸弹 × 主动 × 药丸/卡牌 × 丢弃`）和定长 131,072 字节的 `visible-v3` 二进制观测缓冲（`canvas`、`minimap`、`P`、`local`、`E`、`N`、`S`）。**不会开辉眼**，把随机数、种子或房间地图对象漏给策略。
- **POSIX `fork()` 活分叉（冷接管语义）**：从任意存活的决策步把运行中的游戏分出独立子分支。游戏本身的状态原样保留，子分支的步数、奖励账本和超时预算全部归零，方便从同一瞬间做干净的对比 rollout。
- **`.abps` 确定性动作录像带与 S4 磁盘池**：存盘（[`disk_state.py`](sdk/isaac_bridge/disk_state.py)）只记录种子、输入、干预事件、逻辑帧数和状态见证值，跨进程冷恢复时可校验，[`StatePool` 与 `Scheduler`](sdk/isaac_bridge/disk_pool.py) 用 SQLite 索引录像带，并按同种子共享前缀复用冷重放。
- **非阻塞流式批量（`IsaacBatch`）**：底层基于 Gymnasium `AsyncVectorEnv`（`spawn` 模式、共享内存、关闭自动 reset），支持 `park=True`/`reuse=True` 活锚点。除了同步 `step()`/`reset()`，流式接口 `submit_reset()` / `receive()` / `submit_step()` 把慢重置挪出关键路径，谁先算完先处理谁，不让一个慢槽拖停整批。
- **配对评测基准（`IsaacBench v1`）**：[`isaac_bridge.late_eval`](sdk/isaac_bridge/late_eval.py) 在隔离容器里从同一房间锚点同时跑待测策略与固定巡逻基线，输出按 donor / seed 聚类的 Bootstrap 置信区间，并支持 `--verify` 对两臂录下来的动作做确定性重放核验。

## 快速开始（SDK 0.2.0）

### Docker：两步跑通

在 Linux/amd64 下，加载发行镜像包或从仓库根目录本地构建：

```bash
docker load -i isaacrl-abp-0.2.0-linux-amd64.tar.gz
# 或在仓库根目录自行构建：
# docker build --platform linux/amd64 -t isaacrl/abp:0.2.0 .

IMAGE=isaacrl/abp:0.2.0
docker run --rm --network=none "$IMAGE"
```

默认命令不启动游戏。看到 `720 actions + ABPS round trip OK (offline, no engine)` 说明环境注册、720 动作编解码、内置数据文件和 ABPS 序列化往返都正常。

接着把准备好的 `runtime/` 目录只读挂载进去跑真机冒烟测试：

```bash
RUNTIME="$HOME/isaac-abplus/runtime"
docker run --rm --init --network=none --read-only \
  --tmpfs /tmp:rw,exec,size=512m,mode=1777 --shm-size=256m \
  --cap-drop=ALL --security-opt=no-new-privileges \
  --mount "type=bind,src=$RUNTIME,dst=/game,readonly" \
  "$IMAGE" python3 smoke.py
```

正常会依次打印 `S4 OK`、`single OK`、`batch OK`、`stream OK`：它会故意关掉旧根进程和分叉，再起新进程从 `.abps` 恢复并比对观测与同动作下一步结果，随后测双槽锚点复用和流式收发。

### Linux 源码安装

需要 Python 3.10–3.12、GCC、glibc 开发头文件、Mesa/OpenGL、OpenAL 和可用 X 显示：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./sdk
python sdk/examples/check_api.py

export ABP_HOME="$HOME/isaac-abplus"
bash sdk/engine/setup_runtime.sh --home "$ABP_HOME" --game-dir "/absolute/path/to/Afterbirth+"
python sdk/examples/smoke.py
```

[`sdk/engine/setup_runtime.sh`](sdk/engine/setup_runtime.sh) 会把游戏复制到 `$ABP_HOME/runtime`、核对二进制校验值、只在副本的 `resources/scripts/main.lua` 追加 `ABP_LUA` 加载钩子（保留 `main.lua.orig`），并编译 `libabp_turbo.so`，不会改动你的 Steam 目录。

### 最小 Python 示例

```python
from contextlib import closing
import gymnasium as gym
from isaac_bridge.isaac_gym import ENV_ID, decode  # 导入时注册
from isaac_bridge.runtime import launch
from isaac_bridge.schema_v3 import action_code

with closing(launch("solo", 28100)) as root, \
     gym.make(ENV_ID, instance=root, task="floor", horizon=512) as env:
    obs, info = env.reset(options={"game_seed": 57})
    print(decode(obs)["P"].shape, info["schema"])
    action = action_code(3, 1, 0, 0, 0)  # 向右移动，向上射击
    obs, reward, terminated, truncated, info = env.step(action)
    if not (terminated or truncated):
        state = env.unwrapped.save_state()   # ABPS 字节串（也可传文件路径）
        child, initial, start_info = env.unwrapped.fork()
        with child:
            a = child.step(10)
        restored, _ = env.reset(options={"state": state})
        b = env.step(10)
```

退出顺序为：**先关分支 → 再关调度器（如有）→ 最后关根实例**。`env.close()` 不会替你关掉 `root`。

> [!TIP]
> **SDK 0.2.0（`./sdk`）与旧版 0.1.0（仓库根目录）的区别**
> - 从 `./sdk` 安装（`pip install ./sdk`）得到的是 **`isaacrl-abp==0.2.0`**，注册 `IsaacRL/ABP-v0`（**720 动作**、`visible-v3` 观测）。
> - 在仓库根目录执行 `pip install .` 安装的是旧版 **`abplus_gym` 0.1.0**（**180 动作**）。两者请分开安装，也不要把其他工作树里同名的 `isaac_bridge` 混进当前 `PYTHONPATH`。

> [!WARNING]
> **运行前提与免责声明**
> - **绑定具体游戏构建**：仅支持 Linux x86-64 版 **Afterbirth+ v1.06.T1**（Steam build `22878971`，`isaac.x64` SHA-256 `4cf33d83b79338bf4b302a3d8b554d88a96c017c0a7bec0deb625bbaac1f0f15`）。`abp_turbo` 会校验固定地址处的字节，不匹配会拒绝打补丁；不支持 Windows exe、Repentance 或 Repentance+。
> - **非官方项目**：与 Nicalis, Inc. 及 Edmund McMillen 无关。仓库与容器镜像均不包含游戏本体、资源文件、Steam 凭据、存档、评测数据包或模型权重。
> - **容器运行说明**：基础镜像为纯 CPU（不含 CUDA、不对外暴露端口），默认以 `10001:10001` 运行；挂载的 `/game` 需可读且 `isaac.x64` 可执行。若你的游戏副本离不开桌面 Steam 会话，请直接在已登录的本机环境运行。

## 文档与示例

- SDK 完整说明：[docs/gym.md](docs/gym.md)（生命周期、`visible-v3` 字段、奖励公式、`IsaacBatch`、S4 磁盘池与 FAQ）
- 配对评测协议：[IsaacBench v1](docs/gym.md#benchmark)（`isaac_bridge.late_eval` 与 `--verify`）
- 可运行示例：
  - [sdk/examples/check_api.py](sdk/examples/check_api.py) — 离线接口、720 动作双射与 ABPS 往返校验
  - [sdk/examples/smoke.py](sdk/examples/smoke.py) — 真机启动、活分叉、磁盘恢复、S4、批量与流式收发验收
  - [sdk/examples/agent.py](sdk/examples/agent.py) — 实现 `act_batch(obs, ids, first)` 的确定性巡逻基线
- SDK 核心模块：
  - [isaac_gym.py](sdk/isaac_bridge/isaac_gym.py) — `IsaacRL/ABP-v0` 注册、奖励与终止判定
  - [batch_gym.py](sdk/isaac_bridge/batch_gym.py) — `IsaacBatch` 同步与流式向量环境
  - [schema_v3.py](sdk/isaac_bridge/schema_v3.py) — `visible-v3` 字段表（`P_SPEC`、`E_SPEC`、`N_SPEC`、`S_SPEC`）与动作编解码
  - [disk_state.py](sdk/isaac_bridge/disk_state.py) — `.abps` 动作录像带格式与 `StateMismatch` 校验
  - [disk_pool.py](sdk/isaac_bridge/disk_pool.py) — SQLite `StatePool` 与前缀复用 `Scheduler`
  - [late_eval.py](sdk/isaac_bridge/late_eval.py) / [late_suite.py](sdk/isaac_bridge/late_suite.py) — 配对评测执行器与聚类 Bootstrap 计分
  - [runtime.py](sdk/isaac_bridge/runtime.py) — 根游戏实例生命周期管理

<details>
<summary>旧版 0.1.0（<code>abplus_gym</code> — 180 动作环境与 PPO 基线）</summary>

仓库根目录保留了原版 `isaac-abplus-gym==0.1.0` 包（[`pyproject.toml`](pyproject.toml)），提供 180 动作接口和 `GpuMaskablePPO` 训练基线。

```bash
pip install -e ".[baseline]"
python -m unittest discover -s tests -v
```

在 202 个走位房间上训练（来自 [docs/training.md](docs/training.md#worked-example) 的热启动示例）：

```bash
python -m abplus_gym.scripts.train --train --out runs/positioning-mortal \
  --warm-start "$(ls -d runs/tier8/checkpoints/*-final)" \
  --tasks-file abplus_gym/catalog/mixture_positioning_rooms.json \
  --reward-profile combat-hitrate-miss --no-invincible --hurt-ends-episode \
  --episode-seconds 180 --game-hours 100 \
  --sampler graph --async-train --envs 16
```

查看训练看板或评测 checkpoint：

```bash
python -m abplus_gym.scripts.dashboard --train-dir runs
python -m abplus_gym.scripts.evaluate --checkpoint "$CKPT" \
  --tasks-file abplus_gym/catalog/mixture_positioning_rooms.json \
  --seeds range:2147500000:200 --out runs/positioning-mortal/test \
  --instances 6 --device cpu --replays 16
```

旧版文档：[environment.md](docs/environment.md) · [rewards.md](docs/rewards.md) · [training.md](docs/training.md) · [bridge.md](docs/bridge.md) · [engine/README.md](engine/README.md) · [examples/random_agent.py](examples/random_agent.py)

</details>

## 仓库结构

| 路径 | 说明 |
| --- | --- |
| [`sdk/`](sdk/pyproject.toml) | `isaacrl-abp==0.2.0` 包（`isaac_bridge`）、原生 `abp_turbo.c` / `abp_v3_native.c`、安装脚本与示例 |
| [`Dockerfile`](Dockerfile) | 纯 CPU Linux/amd64 容器镜像（`isaacrl/abp:0.2.0`），以 `10001:10001` 运行 |
| [`docs/`](docs/gym.md) | SDK 0.2.0 指南（`gym.md`）及旧版 0.1.0 参考文档 |
| [`abplus_gym/`](abplus_gym/) | 旧版 0.1.0 的 180 动作环境、`GpuMaskablePPO` 基线、脚本与房间目录 |
| [`engine/`](engine/README.md) | 旧版 0.1.0 引擎安装脚本、`abp_turbo.c` 与无像素渲染符号表 |
| [`examples/`](examples/random_agent.py) | 旧版 0.1.0 随机策略示例 |
| [`tests/`](tests/) | 无需游戏本体的单元测试（`python -m unittest discover -s tests -v`） |
| [`tools/`](tools/) | 房间目录工具（`room_catalog.py`） |

---

基于 [GPL-3.0](LICENSE) 许可发布。非官方项目；本仓库不分发游戏数据、Steam 文件、存档或模型权重。
