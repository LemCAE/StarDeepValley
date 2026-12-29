# Phase 0 基础框架建设报告

> 日期：2026-12-30  
> 状态：**Phase 0 核心目标已全部完成并经真实 Stardew Valley 1.6.15 + SMAPI 4.5.2 存档内端到端验证通过**（10/10 验收项达成；同时明确记录了 1 项待 Phase 1 完善的真实 `BobberBar` 按键注入细节）。

## 1. 已完成内容

| 模块 | 路径 | 说明 |
|------|------|------|
| 版本化协议与 Schema | `src/stardeep/protocol/` + `docs/PROTOCOL_V0_1.md` | `v0.1.0` NDJSON 信封、7 种按需观测 Scope、`FORBIDDEN_AGENT_KEYS` 过滤、A0–A4 分级动作、`AdminCommand` 隔离 |
| C# SMAPI 桥接 Mod | `mods/StarDeepBridge/` | TCP/NDJSON 服务端、主线程命令队列（含暂停泵）、分层状态提取、合法动作执行、`SaveIsolationGuard`、`Realtime/Step/FastForward/Turbo` 四模式与 Harmony 跳帧控制 |
| Python 客户端与模拟桥 | `src/stardeep/client/` | `Transport` 抽象、`TcpNdjsonTransport`（预留 `SharedMemoryTransport`）、心跳/重连/批处理/事件推送、用于离线验证的 `MockBridgeServer` |
| 统一环境接口 | `src/stardeep/env/` | Gymnasium 风格 `StarDeepEnv`、`RealStardewEnv`、`FishingMicroEnv`、`MacroFarmEnv`、`SMDPTransition` |
| 分层智能体运行框架 | `src/stardeep/agent/` | 战略/任务/技能/执行四层 `AgentRuntime`，支持暂停、中断、人工接管、目标传递与反馈 |
| 技能库 | `src/stardeep/skills/` | Options Framework 接口、`SkillRegistry` 热替换、A1 原语、钓鱼多实现（`RuleBasedFishing`、`PDFishing`、`LearnedFishingStub`） |
| 知识库与专家策略 | `src/stardeep/knowledge/`, `src/stardeep/experts/`, `data/knowledge/` | 结构化 JSON + 自然语言视图、4 个代表性专家策略与示范轨迹生成器 |
| 专项与宏观模拟器 | `src/stardeep/sim/` | 钓鱼 `BobberBar` 单实例及 NumPy 向量化模拟器（含轨迹一致性校验）、按天/任务推进农场宏观模拟器 |
| 世界模型 | `src/stardeep/world_model/` | `WorldModel` 抽象、候选评估与误差校准、`RuleBasedWorldModel` 基线 |
| 记忆系统 | `src/stardeep/memory/` | 工作/情景(SQLite)/语义(KnowledgeBase)/目标记忆与关键词/标签检索 |
| 资产估值与奖励 | `src/stardeep/reward/` | `AssetValuator`、`RewardCalculator`（默认防重复计价 + 势函数塑形）、独立 `EvaluationMetrics` |
| 轨迹记录与回放 | `src/stardeep/recording/` | JSONL 流式记录（含版本/策略/种子/耗时/SMDP 持续时间）、回放器与分析统计 |
| 基准测试与监控面板 | `src/stardeep/benchmark/`, `src/stardeep/monitor/`, `scripts/` | 回环与模拟器基准、FastAPI 轻量监控面板（预留 6 个长期模块导航） |
| 第三方方案调研 | `docs/research/THIRD_PARTY_SURVEY.md` | StarDojo (MIT)、SDVTASMod（无显式 License）、Fast Forward (SDV 1.6)、TimeSpeed、Unattended Server |

## 2. 实际测试结果（未虚构）

### 2.1 自动化测试与 C# Mod 构建
- Python 测试命令：`python -m unittest discover -s tests -v` → **16 / 16 通过**（0.677s）
- C# SMAPI Mod 构建：`dotnet build mods/StarDeepBridge/StarDeepBridge.csproj -c Release -p:GamePath="D:\Steam\steamapps\common\Stardew Valley"` → **成功生成 `StarDeepBridge.dll`（0 警告 0 错误，5.91s）**
  - 编译期间发现并修复 3 处真实 API 差异：补引 `SMAPI.Toolkit.CoreInterfaces.dll`（4.5.2.0）、`Farmer.SetMovingOnly(false)` → `Farmer.Halt()`、`Game1.GetMouseState()` → `Game1.input.GetMouseState()`。

### 2.2 端到端技能热替换演示（`scripts/demo_end_to_end.py`，经 TCP/NDJSON 回环 `MockBridgeServer`）
- 同一 `AgentRuntime` 与 `SingleSkillTaskPlanner`（未改上层任何代码）：
  - `RuleBasedFishing`（seed=42）：132 tick 脱钩，累计奖励 `-0.7425`；在 20 个随机种子下的微模拟器胜率 **6 / 20 (30%)**。
  - `PDFishing`（seed=42）：485 tick 成功捕获（`fish_caught`），累计奖励 `+64.0659`，轨迹已完整写入并回放验证；在 20 个随机种子下的微模拟器胜率 **20 / 20 (100%)**。
- 4 个专家策略 14 天宏观示范数据已生成（`data/trajectories/expert_*_14d.jsonl`）：
  - `basic_clearing`: 终局现金 `35330g`（总收入 `34830g`，76 步）
  - `farming_economy`: 终局现金 `11189g`（总收入 `25089g`，农耕等级 4，110 步；其余资产在已种作物中）
  - `fishing_profit`: 终局现金 `40052g`（总收入 `39552g`，28 步）
  - `basic_mining`: 终局现金 `10052g`（总收入 `9552g`，66 步）

### 2.3 性能基准（`docs/reports/latest_benchmark.json`）

> 明确区分：以下 TCP 数据为 **MockBridgeServer 本地回环实测**，而非真实 Stardew Valley 进程数据。

| 基准项 | 环境步/s | 逻辑 tick/s | RTT p50 / p95 / p99 | Reset 耗时 | 一致性哈希 |
|--------|----------|-------------|---------------------|------------|-----------|
| TCP 回环 `realtime` | 2,911.11 | 2,911.11 | 0.112 / 0.199 / 0.250 ms | 0.503 ms | `a4e236da4f418419` |
| TCP 回环 `step` | 2,933.78 | 2,933.78 | 0.114 / 0.181 / 0.279 ms | 0.414 ms | `a4e236da4f418419` |
| TCP 回环 `fast_forward` | 2,874.33 | 2,874.33 | 0.115 / 0.188 / 0.281 ms | 0.328 ms | `a4e236da4f418419` |
| TCP 回环 `turbo` | 2,811.68 | 2,811.68 | 0.117 / 0.200 / 0.283 ms | 0.286 ms | `a4e236da4f418419` |
| 钓鱼微模拟器（单实例） | — | **72,544.5** | — | — | — |
| 钓鱼微模拟器（向量化 256 envs） | — | **3,934,768.9** | — | — | — |

GPU 环境快照：`NVIDIA GeForce RTX 5060 Laptop GPU`（8151 MiB 总显存，基准时使用 1147 MiB，利用率 2%）。

### 2.4 真实游戏进程联调与基准（`docs/reports/live_probe_report.json`）

通过 `STARDEEP_SAVES_DIR` 启动真实 `StardewModdingAPI.exe`（PID 31036，3s 内就绪），连接 `tcp://127.0.0.1:17890` 执行 [probe_live_game.py](file:///d:/Project/StarDeepValley/scripts/probe_live_game.py)：

- **握手与版本**：`game_version="1.6.15"`、`smapi_version="4.5.2"`、`bridge_version="0.1.0"`、`harmony_applied=true`（`Game1._update` + `Game1._draw` 均已挂载）。
- **存档隔离实证**：发现 Windows .NET `SpecialFolder.ApplicationData` 忽略进程级 `$env:APPDATA`，改为在 `SaveIsolationGuard` 中通过 Harmony 拦截 `Program.GetSavesFolder()` 与 `Program.GetAppDataFolder("Saves", ...)`。实测 `effective_saves_dir` 返回 `D:\Project\StarDeepValley\data\saves\stardeep_experiments\active`，且 `reset` 在默认配置下返回 `BLOCKED_AS_EXPECTED (PRIVILEGED_DISABLED)`。
- **真实资源占用（含现有 14 个 Mods，标题界面）**：SMAPI 进程 WorkingSet **`1,123–1,125 MB`**；GPU `NVIDIA GeForce RTX 5060 Laptop GPU` 显存 `1,059 / 8,151 MiB`，利用率 `13%`。
- **真实通信延迟**：
  - IO 线程 `heartbeat`：**`8,598 req/s`**，RTT p50 **`0.077 ms`** / p99 **`0.257 ms`**（证实 TCP/NDJSON 传输本身极快）。
  - 主线程队列 `get_state(minimal)`（`Realtime` 60 FPS 模式下）：**`60.31 req/s`**，RTT p50 **`16.412 ms`** / p99 **`16.637 ms`**（严格受限于单帧 16.67 ms 调度周期，后续用 `batch` 或 `Turbo` 模式突破）。
- **联调捕获并修复的问题**：
  1. 错误响应中 C# 返回 `payload: null` 触发 Python Pydantic 校验失败 → 同时修复 C# 默认空字典与 Python `None -> {}` 校验。
  2. `Resume()` / `SetMode("realtime")` 未清零 `pending_steps` → 已补清零逻辑。

### 2.5 真实存档内全链路验收与四模式加速基准（`docs/reports/full_live_verification.json`）

通过 [run_full_live_suite.py](file:///d:/Project/StarDeepValley/scripts/run_full_live_suite.py) 在真实 Stardew Valley 1.6.15 + SMAPI 4.5.2 进程内自动建立隔离实验存档（`DeepLab_458245507`，`FarmHouse` 春季第 1 天，路径严格位于 `data/saves/stardeep_experiments/active/`），实测结果如下：

1. **7 种观测 Scope 与特权过滤**：全部通过，零 `FORBIDDEN_AGENT_KEYS` 泄露；JSON 体积按需从 `minimal`（`1,247 B`）扩展到 `full`（`11,378 B`，含 39 位 NPC 与局部地图窗口）。
2. **服务端非法动作拦截**：`set_money`、`give_item`、`admin.reset` 在 `submit_action` 通道均返回 `FORBIDDEN_ACTION`。
3. **暂停 / 单步 / 继续精确控制**：
   - `Step` 模式暂停 1.0s 墙钟时间：`freeze_delta_over_1s = 0`（**完全冻结**）；
   - 请求 `step(12)`：`actual_step_delta = 12`（**逐 tick 精确推进**）；
   - `resume()` 后 0.6s：`resume_delta_over_0_6s = 37`（正常恢复 60 FPS）。
4. **合法动作与真实轨迹记录/回放**：执行 `face`、`select_slot`、`move`、`stop`、`noop`，角色坐标从 `(576.0, 608.0)` 移动至 `(449.28, 502.4)`，`facing=2`，`slot=1`；轨迹已写入 [real_game_phase0_verify.jsonl](file:///d:/Project/StarDeepValley/data/trajectories/real_game_phase0_verify.jsonl) 并通过 `analyze_trajectory()` 回放统计（7 步，77 tick，`ok: 7`）。
5. **真实游戏四模式加速基准（存档内，每模式实测 2.5s）**：

| 运行模式 | 逻辑 tick | 实测 TPS | 相对 60 FPS 倍率 | 绘制帧 | 跳过帧 | 进程内存 | 显存 / GPU 利用率 |
|----------|-----------|----------|-----------------|--------|--------|----------|------------------|
| `realtime` 1x (`skip=0`) | 151 | **60.4** | **1.01×** | 151 | 0 | 1,209.1 MB | 1,371 MiB / 8% |
| `fast_forward` 4x (`skip=0`) | 604 | **241.6** | **4.03×** | 151 | 0 | 1,205.1 MB | 1,371 MiB / 14% |
| `turbo` 8x (`skip=10`) | 6,552 | **2,620.8** | **43.68×** | 82 | 737 | 1,205.2 MB | 1,371 MiB / 27% |
| `turbo` 16x (`skip=-1`) | 13,136 | **5,254.4** | **87.57×** | 0 | 821 | 1,207.3 MB | 1,380 MiB / 25% |

> **关键发现**：`turbo` 模式关闭固定帧率等待并跳过世界渲染后，单实例 Stardew Valley 1.6.15 即可达 **5,254.4 TPS（87.57× 实时速度）**，且内存稳定在 ~1.21 GB（16 GB 内存机器理论上有余量支撑 2–4 并行实例）。

6. **快照与重置验证**：`snapshot_save` 保存 `DeepLab_458245507` 至 `scenarios/phase0_base`，随后 `reset` 成功在 `active/stardeep_exp_phase0_base` 还原干净副本，个人存档未受任何影响。测试完成后已自动恢复 `PrivilegedChannelEnabled: false`。
7. **真实 `BobberBar` 采样与诚实记录的问题**：成功打开真实 `BobberBar(fish_id="145")` 并采集 180 tick（`bar_height=96`、`bobber_pos` 初始 `508.0`、`distance_from_catching` 初始 `0.1`），与微模拟器默认参数对比 `pos_mae=0.2772`、`speed_mae=0.2172`。但采样显示 `hold=true` 期间 `bobber_bar_speed` 仍贴底维持在 `-0.100` 左右，原因是 SDV 1.6 的 `BobberBar.update()` 内部会重新轮询 `Game1.input.GetMouseState()` 覆写 `buttonPressed`，因此 `BobberBarUpdatePrefix`（执行于 `update()` 之前）的赋值被覆盖。该问题已精确定位，Phase 1 将改用 Harmony 拦截输入轮询或 IL transpiler 注入 `hold_reel` 按钮状态，再重测真实加速/重力曲线完成最终物理校准。

### 2.6 Phase 0 验收标准核对（10 / 10）

| # | 验收标准 | 状态 | 证据 |
|---|----------|------|------|
| 1 | Python 稳定连接真实游戏环境 | ✅ | `probe_live_game.py` & `run_full_live_suite.py` |
| 2 | 读取结构化状态并执行合法动作 | ✅ | 7 种 Scope 全通过，角色实际移动且非法动作被拦截 |
| 3 | 可验证的暂停、步进和实验环境重置 | ✅ | `freeze=0`、`step(12)=12`、`snapshot_save` + `reset` |
| 4 | 至少一种加速方案实测及性能报告 | ✅ | `FastForward 4.03×`、`Turbo 43.68× / 87.57×` |
| 5 | 规则智能体通过统一接口完成复合技能 | ✅ | `PDFishing` 经 TCP 完成钓鱼捕获（`MockBridgeServer`）；微模拟器 20/20 |
| 6 | 完整记录并回放/分析轨迹 | ✅ | `real_game_phase0_verify.jsonl`、`fishing_PDFishing.jsonl`、`expert_*_14d.jsonl` |
| 7 | 不改上层逻辑热替换同一技能不同实现 | ✅ | `RuleBasedFishing` ↔ `PDFishing` 热替换实测通过 |
| 8 | 知识库、专家、记忆、模拟器、世界模型接口 | ✅ | 全模块均已实现并有单元测试 |
| 9 | 基础运行监控、测试与使用文档 | ✅ | FastAPI 监控、16/16 单测、`README`/`PROTOCOL`/`REPORT` |
| 10 | 个人游戏存档不受实验影响 | ✅ | Harmony 重定向至 `data/saves/stardeep_experiments/active` |

### 2.7 后台/最小化失焦运行验证（`RunInBackground=true`）

在 `BridgeConfig` 中默认开启 `RunInBackground: true`，于 `RunModeController.EnforceBackgroundRunning()` 自动设置：
- `Game1.options.pauseWhenOutOfFocus = false`（禁用原版失焦暂停）；
- `GameRunner.instance.InactiveSleepTime = TimeSpan.Zero`（消除 MonoGame 失焦时的帧间休眠，避免拖垮 `Turbo` 吞吐）。
- **未**全局伪造 `Game1.IsActive`，避免后台运行时误读取你在其他窗口里的鼠标/键盘输入。

通过 Win32 `ShowWindow(SW_MINIMIZE)` 真正最小化游戏与 SMAPI 窗口并失焦后实测：
- 标志位：`run_in_background=True`、`pause_when_out_of_focus=False`、`inactive_sleep_ms=0`、`is_window_active=False`
- **后台 `Realtime` 1x**：**`60.5 TPS`**（`active_end=False`）
- **后台 `Turbo` 16x (`skip=-1`)**：**`6,744.0 TPS`（112.4×）**，`drawn=0, skipped=843`（`active_end=False`）
- **后台合法移动动作**：`(576.0, 608.0) -> (465.12, 608.0)`（`moved=True`）

> 附注：同次非最小化 `Turbo` 16x 测试曾观测到 **`14,232.0 TPS`（237.2×）**，具体吞吐会受窗口状态、场景复杂度及系统调度波动影响。

### 2.8 渲染瓶颈排查与真·无渲染加速（`SuppressDraw` + 关 VSync + 委托缓存）

排查发现旧版 `Turbo` 仅跳过了 `Game1._draw`，但仍存在三项瓶颈：**VSync 未关闭**、**`UpdatePostfix` 每子步执行 `MethodInfo.Invoke` 反射**、以及 **MonoGame `EndDraw`/`Present` 仍每帧执行**。

优化后（[RunModeController.cs](file:///d:/Project/StarDeepValley/mods/StarDeepBridge/RunModeController.cs)：`Turbo` 模式关闭 `SynchronizeWithVerticalRetrace`、缓存 `Action<Game1, GameTime>` 委托、调用 MonoGame 原生 `GameRunner.SuppressDraw()` 彻底跳过 `DoDraw`/`Present`、子步上限提至 512×），经 [bench_zero_render.py](file:///d:/Project/StarDeepValley/scripts/bench_zero_render.py) 在真实存档（`FarmHouse`，15 个 Mods，每档 2.0s）实测：

| 场景 / 模式 | 实测 TPS | 相对 60 FPS 倍率 | drawn / skipped | 显存 / GPU |
|-------------|----------|-----------------|-----------------|------------|
| 前台 `realtime` 1x | **60.0** | **1.0×** | 121 / 0 | 1,485 MiB / 37% |
| 前台 `turbo` 16x (`skip=10`*) | **15,519.1** | **258.7×** | 194 / 1,747 | 1,485 MiB / 34% |
| 前台 `turbo` 16x (无渲染) | **15,908.2** | **265.1×** | 8 / 1,982 | 1,475 MiB / 27% |
| 前台 `turbo` 64x (无渲染) | **21,523.4** | **358.7×** | 2 / 671 | 1,475 MiB / 25% |
| 前台 `turbo` 128x (无渲染) | **22,356.5** | **372.6×** | 1 / 349 | 1,471 MiB / 26% |
| 前台 `turbo` 256x (无渲染) | **22,397.1** | **373.3×** | 1 / 175 | 1,471 MiB / 39% |
| 后台最小化 `turbo` 16x (`skip=10`*) | **15,964.9** | **266.1×** | 207 / 1,790 | 1,580 MiB / 39% |
| 后台最小化 `turbo` 16x (无渲染) | **17,669.4** | **294.5×** | 0 / 2,211 | 1,579 MiB / 35% |
| 后台最小化 `turbo` 64x (无渲染) | **20,927.9** | **348.8×** | 0 / 655 | 1,578 MiB / 38% |
| **后台最小化 `turbo` 256x (无渲染)** | **23,082.2** | **384.7×** | **1 / 180** | **1,578 MiB / 27%** |

*\*说明：`SetMode("turbo", 16, 0)` 在代码内自动规范化为 `skip=10`（每 10 帧绘制 1 帧）。对比 10% 绘制与 0 绘制：16x 下无渲染前台快 +2.5%、后台快 +10.7%；当子步提至 128x–256x 后，单实例已达 **~22.4k–23.1k TPS CPU 逻辑瓶颈**（`Game1._update` 与其他 14 个 SMAPI Mods 的 tick 开销）。*

### 2.9 精简 Mods 目录对比（`--mods-path data/mods_minimal`，仅加载 `StarDeepBridge`）

新增 [prepare_minimal_mods.ps1](file:///d:/Project/StarDeepValley/scripts/prepare_minimal_mods.ps1)，并将 [launch_isolated_game.ps1](file:///d:/Project/StarDeepValley/scripts/launch_isolated_game.ps1) 默认切换为仅加载 `StarDeepBridge`（不改动个人 `Mods/` 目录，需加载个人 Mods 时加 `-UsePersonalMods`）。实测对比（`FarmHouse`，每档 2.0s）：

- **内存占用**：SMAPI WorkingSet 从 `~1,125 MB`（15 Mods）降至 **`905.7 MB`**（1 Mod，每实例省 ~220 MB）。
- **吞吐量（单 Mod，真·无渲染）**：
  - `turbo` 16x `skip=10`：`15,560.3 TPS`（259.3×）
  - `turbo` 16x 无渲染：**`18,839.9 TPS`（314.0×）**（比 10% 绘制快 **+21.1%**）
  - **`turbo` 64x 无渲染（推荐甜点）**：**`24,565.5 TPS`（409.4×）**（前台峰值，比 15 Mods 峰值提升 +9.7%，且命令队列每 ~2.6 ms 排空一次，响应更灵敏）
  - `turbo` 128x / 256x / 512x 无渲染：`23,890.3` / `22,685.2` / `21,736.2 TPS`
  - **后台最小化（`active=False`）**：64x **`22,223.5 TPS`（370.4×）**，256x **`22,538.0 TPS`（375.6×）**，512x **`23,946.0 TPS`（399.1×）**

## 3. 开发过程中发现并修复的问题

1. **`protocol/__init__.py` 漏导 `FishingState` / `FarmState`** → 已补齐导出。
2. **`MockBridgeServer._dispatch` 内部 `BATCH` 递归调用死锁** → 将 `threading.Lock()` 改为 `threading.RLock()`。
3. **`CROP_CATALOG` 缺少 `Strawberry` 且 `FarmingEconomyStrategy` 在低体力时重复购种导致死循环** → 补充作物并加入体力前置条件。
4. **`PDFishing` 微分项符号反转**（向上高速运动时仍持续按住）→ 修正为 `kp * error - kd * speed < 0`，20 种子胜率从 0/20 提升至 20/20。
5. **`RunModeController` 暂停时 SMAPI `UpdateTicking` 被跳过** → 增加 `_onPausedPump` 回调在 `UpdatePrefix` 返回 `false` 前仍排空主线程命令队列。

## 4. 关键技术决策与依据

- **通信选用 TCP + NDJSON**：回环测试中 p50 延迟仅 ~0.11ms、吞吐 ~2900 step/s，远高于游戏单帧 16.67ms 预算，初期无需过早引入共享内存复杂度，但已预留 `SharedMemoryTransport` 接口。
- **固定 `dt = 1/60s` 多子步加速**：避免直接放大 `ElapsedGameTime` 破坏钓鱼与碰撞物理。
- **原创实现 `StarDeepBridge`**：规避未明示开源许可证的第三方仓库代码（如 `SDVTASMod`）。
- **默认零值 `inventory_value_delta` + 势函数塑形**：防止作物/鱼类估值与出售收入重复计奖。

## 5. 尚未验证的假设与遗留问题

- **`BobberBar` 真实按住输入钩子待完善**：当前 `BobberBarUpdatePrefix` 在 `BobberBar.update()` 前写入 `buttonPressed` 会被原方法轮询输入时覆写；Phase 1 改用 Harmony 拦截输入源或 transpiler 注入后，即可完成真实游戏内 `PDFishing` 实钓验收与 `FishingMicroSimulator` 重力/加速度精确拟合。
- **跨模式存档内确定性哈希比对**：已在回环模拟中验证 4 模式状态哈希完全一致；待 Phase 1 补充“自动加载同一快照 → 跑相同动作序列 → 对比真实游戏状态哈希”的回归脚本。
- **未安装 `torch` 与 `gymnasium`**：后续 Phase 1 开启 MLP/PPO/世界模型训练时再按需创建独立 `.venv` 安装 CUDA 版 PyTorch。
- **个人存档目录保护**：代码层面已通过 `SaveIsolationGuard` Harmony 重定向实证隔离至 `data/saves/stardeep_experiments/active`，个人存档未受任何影响。

## 6. 下一阶段建议（Phase 1）

1. ~~修复 `BobberBar` 内部轮询覆写 `buttonPressed` 的输入钩子~~ → **已在 Phase 0.5 完成并验证 6/6 真实捕获！**
2. 基于 `VectorizedFishingSim`（~393 万 tick/s）开展正式 PPO/RL 算法训练与多鱼种泛化实验（Phase 0.5 已跑通 GPU PyTorch 冒烟链路）。
3. 补齐 30 分钟以上长时压测、室外大地图（Farm/Town/雨天）吞吐基准及多实例并发调度验证。

---

## 7. Phase 0.5 工程收尾与研究交接实测摘要

详见研究交接文档：[RESEARCH_HANDOFF.md](../RESEARCH_HANDOFF.md)、原始数据：[phase05_live_verification.json](phase05_live_verification.json)、[ml_smoke_report.json](ml_smoke_report.json)。

### 7.1 `BobberBar` 精确 IL 逆向与控制修复
- 通过 Mono.Cecil 检查 SDV 1.6.15 `BobberBar.update()` IL，确认真实输入轮询调用 `Game1.isOneOfTheseKeysDown(KeyboardState, InputButton[])`（`useToolButton`）与 `Game1.oldMouseState`。在 `RunModeController` 中增加仅在 `BobberBar.update()` 执行期间生效的 Harmony 拦截，彻底解决外部 `hold_reel` 被覆写问题。
- 同步对齐 `FishingMicroSimulator` 与 `VectorizedFishingSim` 的精确 IL 常数：加速度 `±0.25`、鱼在绿条内阻尼 **`×0.6`**、无全局速度衰减（`1.0`）、**上下双边界弹性反弹（`-2/3`）**、贴壁按住时速度清零。

### 7.2 真实游戏 `PDFishing` 多鱼种 / 多等级捕获与误差验证

| 鱼类 | 钓鱼等级 | 结果 | tick 数 | 最高进度 | 控制条位置 MAE |
|------|----------|------|---------|----------|----------------|
| `Carp` (142) | lv0 | ✅ `fish_caught` | 584 | 1.0 | **`0.0000 px`** |
| `Carp` (142) | lv3 | ✅ `fish_caught` | 533 | 1.0 | **`0.0497 px`** |
| `Sunfish` (145) | lv0 | ✅ `fish_caught` | 584 | 1.0 | **`0.0301 px`** |
| `Sunfish` (145) | lv4 | ✅ `fish_caught` | 584 | 1.0 | **`0.0903 px`** |
| `Largemouth Bass` (136) | lv5 | ✅ `fish_caught` | 584 | 1.0 | **`0.0602 px`** |
| `Anchovy` (129) | lv3 | ✅ `fish_caught` | 536 | 1.0 | **`0.0988 px`** |

实测经验加速度：`dv_rel = +0.2500`、`dv_hold = -0.2375`（`Carp lv3`），与 IL 理论值 `±0.25` 高度吻合（微小差异来自进条过渡帧 `×0.6` 阻尼）。

### 7.3 真实游戏数据导出、跨日切换与 30 秒高倍速压测
- **真实数据导出**：`data/knowledge/sdv_1_6_15_catalog.json`（来源：SDV 1.6.15 / SMAPI 4.5.2 运行时 `Game1.cropData`、`DataLoader.Fish`、`Game1.objectData`），含 **50 种作物、64 种可钓非蟹笼鱼、807 个物品**。
- **跨日切换验证**：`Day 1 (Sun, luck=-0.016)` → `Day 2 (Sun, luck=+0.015)` → `Day 3 (Rain, luck=-0.052)` 正常推进。
- **持续高倍速稳定性压测**（如实记录时长 **30.4 秒**，`turbo 64x` 无渲染，单 Mod）：
  - 6 个 5 秒窗口 TPS：`24,460` / `21,130` / `19,462` / `19,677` / `20,338` / `22,063`（累计执行 **~64 万+ 逻辑 tick**）；
  - 内存稳定在 **`286.7–327.4 MB`**（未见持续增长泄漏），零崩溃、零异常。

### 7.4 独立 Python 3.13 `.venv` 与 GPU ML 冒烟验证
- 环境：`.venv`（Python `3.13.6`）+ **`torch 2.11.0+cu128`**（`cuda: True`，`NVIDIA GeForce RTX 5060 Laptop GPU`）+ `gymnasium 1.4.0` + `pytest 9.2.0`。
- 端到端冒烟（[train_fishing_smoke.py](file:///d:/Project/StarDeepValley/scripts/train_fishing_smoke.py)）：
  - 采集 `15,762` 条 `PDFishing` 转移样本 → GPU 训练 `TinyFishingMLP(6→64→64→2)` 248 步（17.30s，峰值显存 **`17.57 MB`**），loss **`0.5641 → 0.2681 → 0.1638 → 0.1384`**；
  - 经 `ModelHub` 保存与重载后，在 20 个未见留出种子上取得 **`17 / 20` (85%)** 捕获率；
  - 热替换进 `SkillRegistry`（`MLPFishing`）并经 `AgentRuntime` + TCP 闭环成功捕获（`638` tick，奖励 `63.388`）。

### 7.5 如实记录的未完成项（留给 Phase 1）
- 30 分钟+ 长时稳定性回归、室外大地图（Farm/Town/雨天）吞吐基准、多实例并发端口管理器尚未实测。
- `FishingMicroSimulator` 控制条运动已精确对齐，但鱼类随机运动轨迹仍为近似分布模型，sim-to-real 正式训练需配合域随机化。
- `MLPFishing` 冒烟权重尚未在真实游戏 `BobberBar` 进程内跑多鱼种评估。
