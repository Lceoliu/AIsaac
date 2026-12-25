# IsaacRL / AB+ Gym 0.3.0.dev1

把你自己手上的 Linux 版《以撒的结合：胎衣+》（Afterbirth+）包成标准 Gymnasium 环境：**单分支探索、多进程批量跑、从磁盘回放接管、同起点配对评测**。Docker 和本地 Python 调的是同一份环境代码，先用离线脚本验安装，再挂载游戏目录跑真机。

| 你想做什么 | 入口 |
| --- | --- |
| 同帧比较动作、查看回放、导出 MP4 | [原版录像与交互回放](#replay) |
| 不开游戏，先验安装和接口 | [check_api.py](../sdk/examples/check_api.py) |
| 跑真机，测存读、分叉、S4 和双槽并发 | [smoke.py](../sdk/examples/smoke.py) |
| 接自己的策略跑评测 | [Agent 示例](../sdk/examples/agent.py) · [评测协议](#benchmark) |
| 查字段定义、奖励细节和批量实现 | [schema_v3.py](../sdk/isaac_bridge/schema_v3.py) · [奖励与终止](../sdk/isaac_bridge/isaac_gym.py) · [批量实现](../sdk/isaac_bridge/batch_gym.py) |

> [!NOTE]
> **四个版本号各管各的**
> - 源码开发版：`isaacrl-abp==0.3.0.dev1`（需要一起更新原生库、Lua 与 Python）
> - Gymnasium 环境 ID：`IsaacRL/ABP-v0`
> - 观测协议：`benchmark`（默认，visible-v3 / 2026111803）或 `full`（训练，2026122401）
> - 评测协议：`IsaacBench v1`
>
> 老包 `abplus_gym` 的 180 动作接口保持原样，不和这版混在一起。要跑这里的 720 动作接口，请从 `sdk/` 目录安装，别在仓库根目录装；也别把研究工作树里同名的 `isaac_bridge` 塞进当前虚拟环境的搜索路径。

## 1. 运行与安装

### Docker：两步跑通

在 Linux/amd64 的 Bash 下，从这份源码根目录构建开发镜像。旧的 0.2.0 镜像只支持冻结接口，不能只替换 Python 包。

```bash
IMAGE=isaacrl/abp:local-replay
docker build --platform linux/amd64 -t "$IMAGE" .
docker run --rm --network=none "$IMAGE"
```

默认命令不启动游戏。看到 `720 actions + ABPS round trip OK (offline, no engine)`，说明注册、720 动作编解码、自带数据文件和 ABPS 回放序列化都正常。

接下来挂上**你自己准备好的运行目录**，验一次真机：

```bash
RUNTIME="$HOME/isaac-abplus/runtime"
RUN=(docker run --rm --init --network=none --read-only
     --tmpfs /tmp:rw,exec,size=512m,mode=1777 --shm-size=256m
     --cap-drop=ALL --security-opt=no-new-privileges
     --mount "type=bind,src=$RUNTIME,dst=/game,readonly")
"${RUN[@]}" "$IMAGE" python3 smoke.py
```

正常的话会依次看到 `S4 OK`、`single OK`、`batch OK`、`stream OK`。脚本会故意关掉旧游戏进程和分叉，再起一个新进程从磁盘恢复，比对观测和同动作的下一步结果；然后测双槽超时、锚点复用和流式收发。它只做冒烟验收，不是训练，也不出评测分。

> [!WARNING]
> **镜像里有什么、没有什么**
> - **里面有**：Python 3.10、Gymnasium 1.2.3、NumPy 1.26.4、Xvfb、CPU 软件渲染、原生加速层、Lua 桥、SDK 和示例。工作目录是 `/opt/examples`，文档副本在 `/opt/abp/gym.md`。不需要 CUDA，不对外开 HTTP，也不映射端口。
> - **里面没有**：游戏本体、Steam 客户端或账号、个人存档、全解锁档、评测数据集、训练器和模型权重。构建镜像时不会塞入任何游戏资源、策略或报告。
> - **运行前提**：需要你合法持有 AB+ Linux x86-64 v1.06.T1（Steam build 22878971），`/game` 下直接放着 `isaac.x64`、`lib64/`、`resources/`，且运行副本的 `resources/scripts/main.lua` 已装好 `ABP_LUA` 加载钩子。原生加速层和这个具体构建绑定，Windows exe、Rep 和 Rep+ 都不能用。
> - 容器默认用户是 `10001:10001`，挂载的文件得可读，`isaac.x64` 得可执行。实例目录默认落在 `/tmp`，想留日志或输出文件，另挂一个可写目录。如果该游戏副本离不开桌面 Steam 会话，就在已授权的本机环境里直接跑。

### Linux 源码安装

需要 Python 3.10–3.12、GCC、glibc 开发头文件、OpenGL/Mesa、OpenAL 和可用的 X 显示。机器上如果已经有用本次源码编好的工具和运行副本，跳过 `setup_runtime.sh` 就行。建议单独开一个目录，别指到你平时玩游戏的安装目录或存档目录：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install ./sdk
python sdk/examples/check_api.py

export ABP_HOME="$HOME/isaac-abplus"
bash sdk/engine/setup_runtime.sh --home "$ABP_HOME" --game-dir "/absolute/path/to/Afterbirth+"
python sdk/examples/smoke.py
```

[setup_runtime.sh](../sdk/engine/setup_runtime.sh) 会把游戏复制到一个新目录，核对构建版本，只在**副本**里挂桥接钩子并编译原生工具；如果 `runtime/` 已经存在，它不会重复覆盖。单独分发的 `.whl` 里只有 Python、Lua 和房间目录数据，不含 Linux 原生工具和游戏本体，装完 wheel 仍然需要现成的 `$ABP_HOME/{runtime,tools}`。导入前记得先设好 `ABP_HOME`；SDK 默认按 `ISAAC_RL_VISIBLE_V3=2` 工作。

## 2. 单环境用法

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
    action = action_code(3, 1, 0, 0, 0)  # 向右走，向上射击
    obs, reward, terminated, truncated, info = env.step(action)
    if not (terminated or truncated):
        state = env.unwrapped.save_state()   # bytes，也可传文件路径
        child, initial, start_info = env.unwrapped.fork()
        with child:
            a = child.step(10)
        restored, _ = env.reset(options={"state": state})
        b = env.step(10)
```

`launch(name="gym", port=28100)` 起一个根游戏实例；同机跑多个时，名字和端口段别撞车。`IsaacEnv(instance, *, task="floor", horizon=512, scheduler=None, render_mode=None, observation="benchmark")` 只管自己那一条游戏分支，不管根实例的生死——所以退出时按“**先关分支 → 再关调度器 → 最后关根实例**”的顺序来，`env.close()` 不会替你关 `root`。外面包了 Gymnasium wrapper 时，扩展方法从 `env.unwrapped` 上拿。

<a id="replay"></a>
### 原版录像与交互回放

| 模式 | 输出 | 时间粒度 |
| --- | --- | --- |
| `None`（默认） | 不录制，不导入播放器或启动编码器 | 正常采样 |
| `web` | 固定网页读取观测轨迹，按需拼贴你本地的素材，可双轨对照 | 每次 reset / step，在 30 Hz 游戏时钟上对齐 |
| `native` | 原版 Linux AB+ 窗口的 RGB、PNG 和无声 MP4，不加标记 | 每逻辑帧取第二次交换前的完整画面，30 fps |
| `rgb_array` / `human` | 兼容旧版的观测示意图 / Tk 窗口，不是游戏截图 | 每次决策 |

#### 用存档和动作录制原版画面

```python
from contextlib import closing
from isaac_bridge.isaac_gym import IsaacEnv
from isaac_bridge.runtime import launch

with closing(launch("film", 28177, native=True)) as root:
    with IsaacEnv(root, render_mode="native", observation="full",
                  task="room", horizon=256) as env:
        obs, info = env.reset(options={"state": "start.abps"})
        for action in action_tape:  # 与采样时一致的 0..719 指令
            obs, reward, term, trunc, info = env.step(action)
            if term or trunc:
                break
        last = env.render()   # 最后一个真实画面，uint8[H,W,3]
        env.save_replay("room.json.gz", label="A", case="room-57")
        env.save_replay("room.mp4")
```

- 在同版 Linux 引擎运行，源码安装后重新编译原生库。需 X11 或 Xvfb、可用的 OpenGL 和 PATH 上支持 libx264 的 FFmpeg。Docker 源码镜像已配置这些依赖，训练保持原有虚拟屏幕设置；录制时可给 docker run 添加 `-e ISAAC_XVFB_SCREEN=1280x720x24`。不要把绘制、读回和编码放进训练 worker。
- 一路录像独占一个可绘制的根实例，普通 fork 不继承可用的 GL 上下文。可以用 `state`、`game_seed` 或带调度器的 `address`；地址从池中读取磁盘记录，不借用热分支。需要并排录制就在另一个根加载同一份 `env.save_state()`。分支、播放器和 MP4 都不是可恢复的存档。
- 批量无 408 配置下，普通自然入口只在第 0 步之前发现游戏断开时重启一次，重新加载原记录。状态不符、策略执行后异常均上抛。
- 长前缀按最多 128 条指令分块重放，保留全部绘制以重建房间缓存，核对 ABPS 的帧号和状态。恢复耗时随前缀增长。可用 `ISAAC_RENDER_THREADS` 设置录制进程的 Mesa 线程数（默认 8），不改变训练进程。前缀不写入视频，也不多走一步伪造首帧：reset 后 `render()` 返回 None，从第一个 step 起可读。写 `.png` 保存当前帧，写 `.mp4` 结束编码，继续录制要 reset。每步只暂存这一步的原始帧。
- 区分两种验证：同输入下的游戏状态，以及两次渲染的原始 RGB。运行 `python sdk/examples/check_restore.py start.abps room.json.gz --frames 96`：销毁无画面根后，在两个新根分别载入存档，每次只请求一帧，逐帧核对游戏摘要、可见数据、房间、血量、伤害、随机状态和原始 RGB。报告第一个偏离点。此测试按每条指令实际跨度逐帧重发；它不代替原决策节奏下的轨迹比较。相同游戏状态不保证跨驱动或跨机器像素一致。

#### 用固定网页查看、替换、对照轨迹

```python
from isaac_bridge.replay import Trace

a = Trace.load("room.json.gz")
a.html("review.html", compare="other.json.gz", assets="/local/resources/gfx")
```

```bash
python -m isaac_bridge.replay a.json.gz b.json.gz --html review.html --assets /local/resources/gfx
```

- 无需先跑 native。普通根用 `IsaacEnv(root, render_mode="web")`，之后 `env.save_replay("review.html", assets=...)`；批量环境用 `record_slots` 选槽，再调用 `batch.save_replay(i, "review.html", assets=...)`。策略不需要感知播放器。Gymnasium wrapper 的扩展方法从 `env.unwrapped` 访问。
- 双轨填同一个 case，时间用 `info["frames"]/30`，短的一侧停在终点。默认定位第一个不同指令。空格播放，方向键逐采样点，J/K 跳事件；悬停查实体，滚轮缩放、拖动平移、双击复位。时间线可切换高亮射击方向。拖入一到两个 `.json.gz` 即可换轨，离线打开需支持 DecompressionStream 的现代浏览器。
- 模板只读取引擎给出的坐标、地形、事件与输入，不重新模拟、不插帧。箭头是下发指令，不是命中判定。贴图、背景、朝向和动画层是近似展示；无对应贴图的对象用标记。可另传 `animations=` 或 `--animations` 指向本地 XML 格式的 ANM2 目录。网页只携带生成时选出的本地贴图，换场景需要重新指定素材生成。省略 `assets` 只看数据标记。仓库和镜像不含游戏素材；含素材的网页和游戏录像请留在本地。
- 旧的示意图导出保留兼容：安装 `python -m pip install -e "./sdk[replay]"` 后用 `Trace.load("a.json.gz").rgb_array()` 或 `.play()`（需要 Tk）。`Trace.export("a.mp4")` 画的是示意图；只有 `native` 环境的 `env.save_replay("a.mp4")` 录制游戏画面。

### 起点、任务与生命周期

`reset(*, seed=None, options=None) → (obs, info)`。这里的 `seed` 管的是 Gymnasium 自己的随机数生成器，不传 `options` 时由它抽游戏种子。想精确指定起点，下面三种**一次只选一种**：

| `options` | 含义 |
| --- | --- |
| `{"game_seed": 57}` | 用指定的游戏种子开新局，通常配 `task="floor"`。 |
| `{"state": value}` | 从 ABPS v1 字节串、文件路径或 `Tape` 恢复。注意它不是 `obs`、游戏存档槽或模型 checkpoint。 |
| `{"address": (seed, t)}` | 从 S4 库按 `(种子, 决策序号)` 恢复，需要同时传 `scheduler`；`t` 是决策序号，不是逻辑帧号。 |

`step(action) → (obs, reward, terminated, truncated, info)`。每个动作向引擎请求推进 4 个逻辑帧，实际走了多少帧以 `info["frames"]` 为准。`horizon` 是正整数，单位是**决策步**。环境不会自动 reset——一局结束后还继续调 `step`、`fork` 或 `save_state`，会直接抛 `gymnasium.error.ResetNeeded`。

| 任务 | 合法起点 | 成功条件 | 其他终止原因 |
| --- | --- | --- | --- |
| `floor` | 角色存活 | 触发下层事件且层号增加 | 死亡 |
| `room` | 角色存活且房间未清 | 没离开起始房间就清房 | 死亡、离开起始房间 |

成功、死亡、离房失败都算 `terminated`；只有没触发终止但耗光了 `horizon` 才算 `truncated`。最后一步刚好清房算成功。所以别把 `done` 当 `success`，看 `info["success"]`。角色死亡时，引擎有时拿不到新的可见数据块，环境干脆明确返回全零、`length=0` 的吸收观测——既不解码，也不拿上一帧糊弄过去。

- **`info` 字段**：`reset` 返回 `schema, steps=0, frames=0`；`step` 返回 `steps, frames, success, death, left_room, rewind, rewind_cross, events`。`steps` 和 `frames` 都是从**这一次接管**开始累计的。批量槽位在结束那一帧还会多一个 `hurt`（累计受伤增量）。
- **`save_state(path=None) → bytes`（为什么存的是录像带，不是内存镜像）**：ABPS 存的是种子、角色、重播参数、动作序列和重复数、干预事件、逻辑帧数，以及一个状态见证值。这样文件很小，换个全新的进程甚至重启机器都能复现同一个局面；代价是冷恢复得从头重放前缀，前缀越长越慢。如果见证值或帧数对不上，会抛 `StateMismatch`，别硬吞这个错当正常样本用。传了 `path` 就会顺手落盘。
- **`fork() → (child, obs, info)`（冷接管语义）**：从当前活着的分支分出一个独立环境，父分支纹丝不动。游戏本身的状态原样保留，但新分支的步数计时、奖励账本和超时预算都会归零——这就是为什么叫“冷接管”，方便你从同一游戏瞬间做干净的对比或 rollout。模型的 RNN / KV 历史环境管不着，记得自己清空。活分叉只跟着根实例存在，要长期留档还是存 ABPS。

## 3. 动作、观测与奖励

### 动作：`Discrete(720)`

动作按 `(move, shoot, bomb, item, pill, drop)` 展开，基数分别是 `(9, 5, 2, 2, 2, 2)`。传给环境的是单个 `0..719` 的整数，不是六维向量。编码和解码直接用 `schema_v3.action_code(m,s,b,i,p,d=0)` 和 `action_of_code(k)`：

```text
k = m + 9*s + 45*b + 90*i + 180*p + 360*d
move  0 停，1 上，2 右上，3 右，4 右下，5 下，6 左下，7 左，8 左上
shoot 0 停，1 上，2 右，3 下，4 左
b/i/p/d 分别为炸弹、主动道具、药丸或卡牌、丢弃；0 不按，1 按下
```

### 默认评测观测：`Dict(frame, length)`

`frame` 是定长 `uint8[131072]` 缓冲区，`length` 是这一次实际有效的**字节数**（`0..131072`）。读的时候只看 `frame[:length]`。`decode(obs)` 接收单条有效观测，按 little-endian float32 解出来；返回数组可能直接共享原缓冲区。批量观测先切出某一行再解：`decode({k: v[i] for k, v in obs.items()})`。

| 键 | 形状 | 内容 |
| --- | --- | --- |
| `header` | `[8]` | magic、总 float 数、`p/e/n/s`、版本字、生产端诊断 ID（最后一项不要喂给模型） |
| `canvas` | `[16,28,5]` | 房间网格，左上对齐；每格 40 像素，x 向右，y 向下 |
| `minimap` | `[169]` | 13×13 可见小地图 |
| `P`、`local` | `[p,192]`、`[p,9,9,5]` | 玩家身体及其周边网格 |
| `E` | `[e,64]` | 可见实体与运动属性 |
| `N` | `[n,8]` | 背包条目，含归属、道具 ID、数量和可知标记 |
| `S` | `[s,24]` | 主动、饰品、口袋等槽位，含占用、选择、充能和可知标记 |

具体的列名、单位和掩码以 [`P_SPEC / E_SPEC / N_SPEC / S_SPEC`](../sdk/isaac_bridge/schema_v3.py) 为准，注意区分“未知”和“已知为零”。训练策略时只用公开观测，别把内部游戏对象、随机数、种子、`info`、快照元数据或终局标签漏进输入。

### 训练观测：`observation="full"`（2026122401）

单环境和批量环境都要显式选 `full`。不传参数时仍是 `benchmark`，不改变 IsaacBench v1 的输入或成绩口径。两种模式共用动作、奖励和 `decode`；新观测不送进旧版定长策略打包器。

```python
from contextlib import closing
import gymnasium as gym
from isaac_bridge.runtime import launch
from isaac_bridge.isaac_gym import ENV_ID, decode
from isaac_bridge.batch_gym import IsaacBatch
from isaac_bridge.schema_full import ICONS, resource_planes, resource_variants

if __name__ == "__main__":
    with closing(launch()) as root, gym.make(ENV_ID, instance=root, observation="full") as env:
        obs, info = env.reset(options={"game_seed": 57})
        state = decode(obs)
        items = state["N"][:, :3]                 # owner, id, count
        entities = state["E"]                     # 所有可见非玩家实体
        known, icons = resource_planes(state["resources"])
        can_revisit_for_key = icons[..., ICONS.index("key")]
        hearts, chests = resource_variants(state["resources"])

    with IsaacBatch(2, task="floor", profile=None, observation="full") as vec:
        obs, _ = vec.reset(options={"starts": [{"game_seed": 57}, {"game_seed": 58}]})
        rows = [decode({k: v[i] for k, v in obs.items()}) for i in range(2)]
```

- 单条 `frame` 是刚好 `length` 字节的 uint8 数组；批量 `frame` 是变长数组的 tuple，`length` 为每槽字节数。可用 `step_async/step_wait`、按槽 reset 和流式接口。常规帧走共享内存，超出 128 KiB 的部分由同槽消息传输并原样拼回。流式只读已返回的槽；`copy=False` 时重发该槽前要保存自用副本。死亡时 `length=0`，不要解码或补上一帧。
- `P/local/E/N/S` 的列宽与上表一致，行数来自帧头。`N` 按身体和道具 ID 记录实际持有数量，重复件不丢；主动、饰品和口袋见 `S`。玩家在 `P`，其余所有可见实体（含效果）进 `E`，不按距离挑前 128 个。行序不是实体 ID。打包训练批次时拼接变长表并保留每样本偏移，不能再切前 K 行。
- `canvas[y,x,2:5]` 为原生网格类型、变体、状态。帧尾新表 `grid_visual[16,28,2]` 为 `2*动画类别+播放位`、精灵帧；0 类别表示未知。保留每格，无 stride 降采样。机关看网格；机器和乞丐看 `E`：type=6、kind=11，按 variant 区分。第 13、50、51 列（从 0 起）是精灵帧、动画类别、播放位，动画有效看 `int(E[i,33]) & 8`。动画类别可能碰撞，不是实体身份。只返回可观察的变化，不提供下次掉落或隐藏道具 ID。
- 另一张帧尾表 `resources[13,13]` 与 `minimap.reshape(13,13)` 对齐。仅已访问、可见且非当前房间显示。-1 未知（含隐藏地图），0 已知没图标；当前房间看实体。用 `resource_planes` 得到已知掩码与 11 个存在位，避免把 -1 当成全部资源。低 11 位依次为心、币、钥匙、炸弹、卡牌、底座、药丸、电池、箱袋、饰品、机器。位 11–14、15–17 为显示的心、箱袋图标，按 `HEART_ICONS/CHEST_ICONS` 解释，0 无细分类。按 AB+ 展开地图的优先级最多显示四个图标（房型也占位），不公开未显示的资源、数量和标价商品。多格房间重复同一图标，不要相加。
- 存读和分叉仍用原 API。新 SDK 先按存档所属协议核对游戏状态，再按目标环境输出；不要拿 full 存档给旧 SDK 或当作 v1 评测输入。观测长度以 float32 精确表示的字数为界（64 MiB）；协议或原生布局不匹配、帧不完整均报错，不会静默回到有截断的模式。
- 后端适配见 [schema_full.py](../sdk/isaac_bridge/schema_full.py) 的 `pack(backend, ...)`。接入方负责可见性并传入同名数组；`rep_plus` 使用 producer=2、每个身体 `P[:,64]=3`。实体保留原始 type/variant/subtype，道具保留家族、ID、所属身体和数量，`SLOT_FAMILY` 预留合成与特殊口袋。生产端编号仅供诊断。此接口不等于 Rep+ 引擎已接通，不能用 AB+ 原生布局读取另一版本。

### 环境奖励

非回退步的奖励按下式相加（事件项为 0/1 指示量，`damage` 和 `hurt` 为数值）。注意这个奖励是给训练用的，不等于 Benchmark 主指标：

```text
r = damage - 0.75*hurt - 0.002
    + clear + 0.5*explore + 2*boss + 3*exit + 0.5*item
    - 2*death - timeout
```

- `damage`：同一房间内怪物总 HP 下降量 ÷ 本段入房总 HP（分母下限 1），单步截断到 `[0, 1]`；换房那一步不计。
- `hurt`：受伤计数增量。
- `events` 位掩码：`1` 清房、`2` 首次进入、`4` Boss 清房、`8` 下层、`16` 获得道具、`32` 使用主动、`64` 使用药丸或卡牌（后两项只打标，不单独加分）。
- **回退**：会把本段上一个检查点以来可撤销的奖励退掉，但时间成本不退；`rewind_cross` 表示回退越过了本段起点。另外 v1 评测排除了 408 号道具，普通游戏模式和评测配置不是一回事。

## 4. 批量环境（`IsaacBatch`）

`IsaacBatch(n, *, port=28100, task="room", horizon=256, profile=NO_408, db=None, copy=True, record_slots=(), observation="benchmark")` 底层基于 Gymnasium 的 `AsyncVectorEnv`（`spawn` 模式、共享观测内存、关闭自动 reset）。每个 worker 进程在第一次 `reset` 时才真正拉起自己的 AB+ 根实例（端口 `port+i`），避免把引擎起在主进程里撞上 CUDA 上下文。脚本入口记得写 `if __name__ == "__main__":`。

> [!TIP]
> **默认配置是为评测准备的，普通训练记得关掉**
> `IsaacBatch` 默认 `task="room"`、`profile=NO_408`，方便评测直接开箱即用，所以它默认跑的是评测房间（移除了 408 号道具），不是普通新局。想做正常整层训练时，显式传 `task="floor", profile=None`，也别设评测用的环境变量。

### 只看选定的并行槽位

`IsaacBatch(n, record_slots=(0, 3), ...)` 只在父进程记录选中槽位，不给每个 worker 起窗口。默认 `record_slots=()`。同步、流式和 `reset_mask` 共用接口；只在该槽位结果已返回时读，下一次 reset 前取出记录。

```python
# 已在 batch.reset(...) / step(...) 或 receive(...) 收到槽位 i 的结果后
rgb = batch.render(slot=i)
batch.save_replay(i, "slot.json.gz", label="A", case=case_id)
trace = batch.get_replay(i)  # reset 后此引用仍保留已完成的局
```

`batch.render()` 不指定槽位时，未选中或尚未返回初始观测的位置为 None。即使 copy=False，录到的历史也不依赖复用的共享缓冲区。长训建议只选少数槽位；也可以训练时只留起点和动作带，在独立进程重放时打开录制。

### 同步批次：一次喂给模型 N 行

```python
import numpy as np
from isaac_bridge.batch_gym import IsaacBatch

if __name__ == "__main__":
    starts = [{"game_seed": s, "park": True} for s in (57, 58)]
    with IsaacBatch(2, task="floor", horizon=2, profile=None) as vec:
        obs, info = vec.reset(options={"starts": starts})
        states = vec.save_states()  # 每槽一个 ABPS；所有槽都必须仍存活
        for _ in range(4):
            vec.step_async(np.array([3, 0]))
            obs, r, terminated, truncated, info = vec.step_wait()
            done = terminated | truncated
            if done.any():
                obs, info = vec.reset(options={"reset_mask": done, "reuse": True})
```

- `starts` 长度必须等于 `N`，每一项就是单环境 `reset` 的 `options`。带 `park=True` 会在该槽留一个活锚点；之后单独传 `{"reuse": True}` 就能从这个锚点重新冷接管（传新起点会替换掉旧锚点）。`reset_mask` 是 `bool[N]`，只重置为真的槽。
- `step(actions)` 就是 `step_async` 接 `step_wait`。默认 `obs["frame"]` 形状是 `uint8[N,131072]`（`full` 时为 N 个变长数组），`length`、奖励和终止标记按槽排列；`info` 按键聚合成字典，条件字段是否存在看对应的 `_字段名` 掩码。
- `copy=False` 直接暴露共享内存视图，别在下一次写入之后还继续持有旧视图。
- `db=...` 传入 S4 SQLite 路径，每个 worker 会各自以只读方式打开，`options` 里配合 `address` 使用。注意评测 ZIP、训练标签库和 S4 库是三种不同的文件。

### 流式批次：谁先算完先处理谁

标准 `AsyncVectorEnv` 的 `step` 和 `reset` 都是同步屏障——只要有一个槽在做较慢的冷恢复，剩下 N−1 个槽都得干等。流式接口直接复用同一批 worker 和共享内存，谁先完谁先回，把 reset 挪出关键路径：

```python
from isaac_bridge.batch_gym import IsaacBatch

if __name__ == "__main__":
    with IsaacBatch(2, task="floor", profile=None, copy=False) as vec:
        vec.submit_reset({0: {"game_seed": 57}, 1: {"game_seed": 58}})
        while vec.inflight:
            ready = vec.receive(minimum=1)
            ids = [i for i, r, term, trunc, info in ready if r is None]
            if ids:
                batch = {k: v[ids] for k, v in vec.observations.items()}
                vec.submit_step(ids, [0] * len(ids))  # 替换为策略输出；本例每槽只走一步
```

- `submit_reset({slot: options})` 和 `submit_step(ids, actions)` 只接受互不重复的空闲槽。
- `receive(minimum=1)` 会等到至少有 `minimum` 个请求完成（一次可能多返回几个），返回 `[(slot, reward, terminated, truncated, info), ...]`，**不包含 `obs`**；`minimum` 必须在 `1` 到 `inflight` 之间。
- 区分 reset 和 step 的唯一可靠依据是 `reward is None`——别拿 `reward == 0` 去判断，正常一步也可能奖励为零。
- 只读刚刚返回的那些槽的观测，读完再重新提交；别假设完成顺序等于提交顺序。要把所有在途请求收完，才能切回同步方法。

## 5. S4 磁盘池

如果你想在同一种子的多个时间点上反复抽样，用 [`StatePool` 和 `Scheduler`](../sdk/isaac_bridge/disk_pool.py)。S4 库里每局只存一条录像带，不存满屏快照；`pool.plan` 会按楼层、实际构筑和局做均衡无放回抽样（缺样本不硬凑），`Scheduler` 则会把同种子的请求按共享前缀聚起来复用，省掉重复冷重放的开销。下面的例子需要一份现成的 S4 库：

```python
from contextlib import closing
import gymnasium as gym
from isaac_bridge.disk_pool import Scheduler, StatePool
from isaac_bridge.isaac_gym import ENV_ID
from isaac_bridge.runtime import launch

with closing(launch("pool", 28120)) as root, StatePool("s4.db", readonly=True) as pool, \
     closing(Scheduler(pool, root, capacity=4)) as scheduler, \
     gym.make(ENV_ID, instance=root, scheduler=scheduler, task="room", horizon=256) as env:
    groups = pool.plan(32, seed=57, floors=[5, 6, 7, 8], split="train", combat=True)
    for group in groups:
        for address in group:
            obs, info = env.reset(options={"address": address})
            # 在这里运行一个 episode
    print(scheduler.metrics)
```

`pool.read(address)` 返回 `Tape`，`pool.export(address, path)` 可以导出成 ABPS 文件。在 Gym 之外直接调 `Scheduler.load(address)` 时，记得自己关掉返回的分支。`capacity` 是每个调度器最多缓存的活前缀数量；内存里的热锚点只是加速手段，不能替代磁盘文件。另外注意 `S4 train/holdout` 和下面的 `dev/test` 是两套独立划分，别混着看。

<a id="benchmark"></a>
## 6. IsaacBench v1 评测接入

冻结评测固定为：`room` 任务、256 决策、每动作 4 逻辑帧、720 动作、`visible-v3`，配置 `abp-1.06.T1-debug-403-v1-without408`。正式跑分必须在无网络隔离容器里，挂载专用 AB+ 09R 参考档（解锁标记 1–403）和对应场景包，不要挂载个人 Steam 目录。用 `profile=None`、普通新局或删减过的包跑出来的数，都不能算 v1 正式成绩。

| 冻结套件 | dev / test | 起点与聚合方式 |
| --- | ---: | --- |
| `IsaacBench/ABP-Late-v1` | 1,337 / 13,190 | F5–F8 移植构筑。每个楼层 × 普通/稀有格内按 donor 等权，再对 8 格做宏平均；按 donor 划分。 |
| `IsaacBench/ABP-Natural-v1` | 308 / 2,441 | F1–F8 自然进房。局内先取均值，再按种子等权；按 seed 划分。 |

**策略接口**：`--agent module:factory` 会调 `factory(n_slots)`。之后每当有一批槽就绪，评测器就调 `act_batch(obs, ids, first)`：

- `obs` 的第 `j` 行属于持久槽位 `ids[j]`；`first[j]` 为真时，说明这个槽刚开了新局，记得清空它的隐状态或历史。
- 返回长度为 `B` 的一维整数动作，顺序跟输入行对应。`B` 可能小于 `n_slots`。
- 之所以让你按 `ids` 而不是子批行号管状态，是因为流式调度下谁先就绪谁先送进来，同一槽在不同时间会跑不同的局，行号根本不固定。

镜像自带的 [agent:Agent](../sdk/examples/agent.py) 故意写成了固定巡逻基线，用来验接线，不是训练好的模型。不传 `--agent` 时默认发静止动作。

沿用第 1 节的 `RUN` 和 `IMAGE`，挂上参考档、场景包和一个可写结果目录就能开跑。先用 `dev` 调通，策略冻结后再动 `test`；`--out` 必须是**新文件**：

```bash
PROFILE=/absolute/path/to/reference/persistentgamedata1.dat
PACK=/absolute/path/to/IsaacBench-ABP-Late-v1.zip
mkdir -p results
BENCH=("${RUN[@]}" --user "$(id -u):$(id -g)"
       -e ISAAC_ABP_FULL_PROFILE=/profile.dat -e ISAAC_ABP_NO_408=1
       --mount "type=bind,src=$PROFILE,dst=/profile.dat,readonly"
       --mount "type=bind,src=$PACK,dst=/suite.zip,readonly"
       --mount "type=bind,src=$PWD/results,dst=/out")
"${BENCH[@]}" "$IMAGE" python3 -m isaac_bridge.late_eval /suite.zip \
    --workers 2 --split dev --agent agent:Agent --out /out/dev.json
"${BENCH[@]}" "$IMAGE" python3 -m isaac_bridge.late_eval /suite.zip \
    --workers 2 --split dev --verify /out/dev.json --out /out/replayed.json
```

换成自己的策略时，在镜像名前加一条 `--mount "type=bind,src=$PWD/policy.py,dst=/opt/examples/policy.py,readonly"`，把参数改成 `--agent policy:Agent` 就行；有额外模型依赖的话请做派生镜像装好。起始端口用 `--port` 改，默认 `27910`。`--verify` 不会再跑你的模型，而是照着报告里两臂录下来的动作重放一遍，核对案例、结局和汇总指标——它证明的是这份记录本身可复现，不保证带随机采样的策略重跑时会做出同样的动作。

**怎么读报告**（详见 [计分实现](../sdk/isaac_bridge/late_suite.py) · [执行器](../sdk/isaac_bridge/late_eval.py)）：

- 每个测试例从同一个锚点同时跑 `agent` 和 `patrol` 两臂。主指标是 `metrics.overall.agent.success`，配对差是 `metrics.paired.delta = agent − patrol`。95% 置信区间按 donor 或 seed 做 4,096 次成组重采样，缺整格的抽样会剔除，实际有效次数写在 `usable_draws` 里。别把同局里的多个房间当独立样本，也别把两个套件揉成一个总分。
- `success / death / left_room / timeout` 四个结局互斥；`raw` 是原始计数，不是宏平均。`clean_clear` 是无伤通关率，`clear_64/128` 是限步清房率，`capped_steps` 对失败局记满 256 步，`hurt` 是累计受伤。奖励总和只作诊断看。
- `timing.x = 两臂实际决策逻辑帧总和 / (30 × 墙钟秒数)`，比如 6,000 帧/秒就是 200× 现实游戏速度。计时覆盖了加载、建环境、恢复、推理、推进和关闭，不算最后的汇总和写报告；重放前缀也不计入新增决策帧。报告里还会给出 `pairs_s`、`first_ready_s`、`reset_ms_p50_p95`、推理批次分布和 `forward_s`。记住这是**整个评测进程**的倍速，不是单卡 PPO 训练速度。

## 7. 常见问题（FAQ）

**Q：找不到环境 `IsaacRL/ABP-v0`，或者动作空间还是 180？**

A：先跑一下 `python -c "import isaac_bridge; print(isaac_bridge.__file__)"`，看看是不是误导进了旧包或研究工作树里的同名目录。另外记得在使用前先 `import isaac_bridge.isaac_gym` 触发注册。

**Q：提示找不到 `isaac.x64`，或者桥接进程刚起就退出了？**

A：检查挂载的源路径是不是 `runtime/` 目录本身（底下直接要有 `isaac.x64`、`lib64/`、`resources/`），顺便核对游戏构建版本、文件权限、运行环境和 `ABP_LUA` 加载钩子。本机跑的话去 `$ABP_HOME/instances/<name>/stdout.log` 看报错日志。

**Q：报 `expected ...without408` 或 `need a live start`？**

A：这多半是用了 `IsaacBatch` 的默认评测配置来跑普通新局。普通训练请显式传 `task="floor", profile=None`；要跑评测，就按第 6 节把参考档、环境变量和未清房起点配齐。

**Q：遇到 `StateMismatch` 怎么办？**

A：别跳过校验，也别补跑一次冒充成功。先把失败样本留下来，核对游戏与桥接构建、干预事件、存档版本以及状态文件来源是不是完全一致。

**Q：批量跑着跑着卡在某个慢槽，或者报共享内存不足？**

A：先开 2 个槽看一眼恢复延迟和整体倍速。长短局混跑的场景换用流式收发（`submit_reset` / `submit_step` / `receive`），并发槽数拉高时同步调大 `--shm-size`。
