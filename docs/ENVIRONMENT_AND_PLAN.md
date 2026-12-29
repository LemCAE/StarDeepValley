# 环境核查与 Phase 0 实施计划

## 1. 本地开发环境核查（2026-12-30）

| 项目 | 已知信息 | 实测结果 | 备注 |
|------|----------|----------|------|
| 项目目录 | `D:\Project\StarDeepValley` | 存在，**空目录且无 Git 仓库** | 已执行 `git init` 初始化 |
| 游戏目录 | `D:\Steam\steamapps\common\Stardew Valley` | 存在，含 `StardewModdingAPI.exe` 与 `smapi-internal/` | 含 `0Harmony.dll`、`Newtonsoft.Json.dll` 等 |
| 游戏版本 / SMAPI | 1.6.15 / 4.5.2 | 已通过真实程序集编译验证（`SMAPI.Toolkit.CoreInterfaces 4.5.2.0`） | 沙箱外编译 `StarDeepBridge.dll` 成功 |
| 已有 Mods | — | 共 14 个（`ConsoleCommands`、`ContentPatcher`、`FishingInfoOverlays`、`SaveBackup` 等） | 尚未安装 `StarDeepBridge` |
| .NET SDK | 8.0.428 | `8.0.428` (`C:\Program Files\dotnet\sdk`) | 已安装 `Microsoft.NETCore.App 6.0.16 / 6.0.36` 运行时 |
| .NET Ref Pack | — | 初始仅 `8.0.34`，`dotnet restore` 已还原缓存 `net6.0` targeting pack | `StarDeepBridge.csproj` 已 0 警告 0 错误构建 |
| Python | — | `3.14.5`（默认）与 `3.13` | `3.14` 已装 `numpy`/`scipy`/`pandas`/`pydantic`/`fastapi`/`uvicorn`/`orjson`/`PyYAML`；两者均未装 `torch` 与 `gymnasium` |
| GPU | RTX 5060 Laptop 8GB | `NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB, 6728 MiB free, driver 617.42` | 显存可用约 6.7 GB |
| 个人存档目录 | `%APPDATA%\StardewValley\Saves` | 沙箱拒绝访问 | 符合安全隔离原则，严禁读写个人存档 |
| 本地模型目录 | `D:\Project\LocalModels` | 存在（含 `.venv`、`models`、本地推理脚本） | Phase 0 不依赖、不修改 |

## 2. 现状结论

项目从零起步（无历史代码/文档），因此 Phase 0 的策略是：
1. 以可运行、可测试、低依赖的模块化骨架为先，避免空壳代码和过度抽象；
2. 优先验证 Python 端完整闭环（协议、环境、Agent Runtime、可替换技能、知识/专家、模拟器、世界模型、记忆、奖励、轨迹记录、监控与基准）；
3. 同步交付完整可审阅的 C# SMAPI 桥接 Mod（`mods/StarDeepBridge`），并明确标注哪些行为已完成自动化验证、哪些仍需在真实游戏进程中端到端核验。

## 3. 实施顺序与调整说明

按需求建议顺序推进，仅微调一处：
- 在真实游戏编译/启动依赖 `net6.0` ref pack 和游戏目录访问权限的情况下，先完成协议规范、C# Mod 源码、Python 全链路与回环测试，最后集中执行 Mod 编译与真实游戏验证。这样可以确保核心工程不因单个外部环境权限而阻塞。
