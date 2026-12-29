# 高速环境与第三方项目调研

> 本文仅记录通过公开检索核实的信息与基于 Stardew Valley 1.6 / MonoGame 机制的技术分析，未核实项均显式标注。

## 1. 项目对比

| 项目 | 仓库 / 来源 | 许可证 | 1.6 兼容性 | 核心能力 | 对本项目的参考价值 |
|------|------------|--------|-----------|---------|-------------------|
| **StarDojo** | `StarDojo2025/stardojo` | MIT | 面向现代 SMAPI 工作流（具体 1.6.15 细版本待源码验证） | C# SMAPI Mod (`StarDojoMod`) + Socket Server + Python Wrapper；含 pause-and-resume 机制暂停游戏等待推理 | 验证了「SMAPI Mod 内置本地 Socket + Python 封装 + 暂停/继续」架构可行性；MIT 许可证友好 |
| **SDVTASMod** | `Underscore76/SDVTASMod` | **未检索到显式 License 文件**（按默认版权处理，不可直接复制代码） | 实验性 TAS 工具，面向特定版本 | 帧步进 (`q`/下方向键)、快速重置 (`]`/`|`)、临时存档快存快读、Lua 控制台 | 证明了游戏内帧步进与快存/重置在技术上可行；仅参考设计思想，不复用代码 |
| **Fast Forward (SDV 1.6)** | `cl4r3/FastForward` / Nexus Mods | 需在仓库内复核 LICENSE | 面向 SDV 1.6 | 同步加速时间、世界状态、NPC 移动与动画（如 2x / 7x） | 相比只改时钟（会破坏 NPC 日程同步），同步倍速 Update 循环更安全 |
| **TimeSpeed** | `cantorsdust/StardewMods` 及 1.6 分支 | 开源（具体分支许可证需复核） | 有 1.6 更新分支 | 仅控制游戏内时钟流速/冻结 | 不适合作为加速训练方案，因为只加速时钟会导致 NPC/作物/动作节奏失真 |
| **Stardew Unattended Server** | `theghost99/StardewUnattendedServer` | 需复核 LICENSE | 有 1.6 / 现代 .NET 分支 | 自动化主机行为、无人值守推进天数 | 参考其后台运行与日切换自动处理思路 |

> **许可证合规结论**：本项目 `StarDeepBridge` 为独立原创实现，不直接复制 `SDVTASMod` 等未明确授权仓库的代码。若后续计划直接引用第三方仓库代码，必须先下载并审查其 `LICENSE` 文件与 1.6.15 兼容性。

## 2. 四种运行模式设计分析

| 模式 | 实现策略 | 预期收益 | 潜在风险 / 一致性影响 |
|------|----------|----------|----------------------|
| `Realtime` | 保持 MonoGame `IsFixedTimeStep = true`, `TargetElapsedTime = 16.667ms` (60 TPS) | 行为基准线 | 速度 1x |
| `Step` | 在 SMAPI `UpdateTicking` / Harmony `Game1.Update` 前挂起游戏逻辑；收到外部 `step(n)` 命令后放行精确 `n` 个逻辑 tick | 适合 RL / 规划与确定性调试 | 若仅暂停 `Game1.gameTimeInterval` 而未控制菜单/动画计时器，部分计时器可能漂移；应直接控制 `Update` 放行 |
| `FastForward` | 在固定时间步下，每个真实渲染帧内重复调用 N 次逻辑更新（`speed_multiplier`），或缩短 `TargetElapsedTime` 并保持 `GameTime` 增量为固定 16.667ms | 保持单步 `dt = 1/60s` 物理一致性（尤其是 `BobberBar` 钓鱼、移动与动画） | 若直接放大 `dt` 会导致物理跳变与碰撞穿透；必须采用多子步固定 `dt` |
| `Turbo` | `FastForward` + Harmony 拦截 `Game1.Draw`（每 N 帧渲染 1 帧，或 `skip_draw_every_n = -1` 完全跳过绘制）+ 可选静音 / `IsFixedTimeStep = false` | 大幅消除 GPU 绘制和垂直同步等待开销 | 需验证某些在 `Draw` 中懒初始化的纹理/UI 边界（如 `BobberBar` 或菜单打开时）是否受影响 |

## 3. 多实例与存档隔离分析

- **存档隔离**：SMAPI 4.x / 游戏支持独立存档路径策略；更稳妥的做法是在启动实验前检查环境变量 `STARDEEP_SAVES_DIR`，并配合 **Scenario Snapshot**（将干净实验存档复制进专用目录）与 **Personal Saves Guard**（禁止写入默认 `%APPDATA%\StardewValley\Saves`）。
- **多实例**：单实例 16GB RAM 下，每个 Stardew Valley + SMAPI 进程通常占用 ~0.6–1.2 GB 内存（待实测）；先完成单实例 `Turbo` 优化，再考虑 2–4 并行实例，同时必须为每个实例分配独立 TCP 端口和独立存档目录。

## 4. 随机性与一致性风险

- 钓鱼、每日运气、天气、矿洞掉落依赖 `Game1.random`、`Game1.stats` 及基于 `UniqueIDForThisGame + DaysPlayed` 的确定性种子。
- **原则**：
  1. 加速模式只改变真实墙钟调度频率，**不得**修改 `GameTime.ElapsedGameTime` 的每 tick 逻辑步长（固定 1/60s），从而保证物理与 RNG 调用序列一致；
  2. 通过同一初始存档快照分别跑 `Realtime` / `Step` / `FastForward` / `Turbo` 执行相同动作序列，比对关键状态哈希以验证行为一致性；
  3. 严禁向正式智能体暴露未来随机种子、`Game1.random` 内部状态或明日未播报事件结果。

## 5. 待实测验证项

- `StarDeepBridge` 在 Stardew Valley 1.6.15 + SMAPI 4.5.2 下的实测 TPS / Step/s / 通信延迟 / CPU-GPU-RAM-VRAM 占用。
- Harmony 拦截 `Game1.Draw`（或 `GameRunner.Draw`）是否影响钓鱼、菜单、日切换及截图采集。
- `SDV` 在同一台机器启动多实例时 Steam DRM / 窗口焦点 / 音频设备冲突情况。
