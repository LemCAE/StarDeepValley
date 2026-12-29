# Phase 0 基础框架建设报告

> 日期：2026-12-30  
> 状态：核心 Python 全链路与 C# SMAPI 桥接 Mod（`StarDeepBridge.dll`）均已实现、编译通过，并已完成 **真实 Stardew Valley 1.6.15 + SMAPI 4.5.2 标题界面联调、存档隔离重定向与延迟基准测试**（进入游戏存档后的 `BobberBar` 实测校准与 `Turbo` 加速对比待下一步加载实验存档执行）。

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

- **存档内实测待完成**：已完成真实游戏标题界面联调、Harmony 挂载、存档隔离重定向和基础吞吐/延迟测试；尚未创建并进入具体实验存档验证：
  - `WorldReady` 状态下的 `Step` 单步精确控制、`FastForward` 与 `Turbo` 跳帧加速比、及跨模式一致性哈希；
  - `BobberBar` 物理参数与真实 1.6.15 钓鱼轨迹一致性校准（`validate_against_trajectory()`）。
- **未安装 `torch` 与 `gymnasium`**：后续 Phase 1 开启 MLP/PPO/世界模型训练时再按需创建独立 `.venv` 并安装 CUDA 版 PyTorch。
- **个人存档目录保护**：沙箱无权读取 `%APPDATA%\StardewValley\Saves`，代码层面已实现 `SaveIsolationGuard` 默认拦截未隔离目录的重置操作。

## 6. 下一阶段建议（Phase 1）

1. 完成 `StarDeepBridge` 真实游戏连接、存档快照重置、四模式实测基准与 `BobberBar` 真实轨迹校准。
2. 利用 `VectorizedFishingSim`（~390 万 tick/s）训练首个轻量 `MLPFishing` / `PPOFishing` 策略，通过 `SkillRegistry` 无缝替换 `PDFishing` 并在真实游戏中评估泛化与 sim-to-real 差距。
3. 扩充 `data/knowledge/` 至完整 SDV 1.6 物品/鱼类/矿洞数据，并实现 `MacroFarmEnv` 的农耕/洒水器/加工机闭环规划基线。
