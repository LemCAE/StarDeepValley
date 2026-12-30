# StarDeep Valley

以《星露谷物语》（Stardew Valley 1.6.15 / SMAPI 4.5.2）为实验环境的机器学习与分层智能体研究平台。

**当前只推进单人 AI 玩家**　先读[当前状态与 Ant 启动指令](docs/research/STATUS.md)，再看[本地 Qwen 运行方法、教程与里程碑](docs/research/SOLO.md)。[原研究路线与审查规则](docs/RESEARCH.md)、[跨日协议](docs/research/DAILY.md)和[中长期工作包](docs/research/PROGRAM.md)保留供复用。

[目标条件化调度与补水 K09–K12](docs/reports/K09-K12.md) 中，同一网络能根据覆盖或收益目标选择地块、调整顺序和安排补水。已在隔离农场验证首日作业，收益仍为估值。用本地真机记录与权重运行 `python scripts/pond_view.py K11a` 可生成决策回看页。

[真机种植与限时调度 K04–K08](docs/reports/K04-K08.md) 覆盖连续整地、播种、浇水和限时重排。用本地真机记录运行 `scripts/field_view.py K08live --run K08b` 可生成路线对照页。

[鱼路、作物选择与漏浇风险实验](docs/reports/F07_K00-K03.md) 中，F07 已用独立真机小游戏评价，K00 取自游戏商店，K01–K03 为受控模拟。运行 `scripts/watering_view.py K03a` 可从本地记录和权重生成风险回看页。

[接管审查与 F01–F06](docs/reports/PHASE1_FISHING.md) 保留了原始基线与迁移诊断。Phase 0.5 的 6/6 来自新档首钓场景，普通难度见 F04 和 F07。

核心原则：
- 学习型智能体为核心，规则策略作为知识引导、专家示范与性能基线。
- 单人玩家使用本地 LLM 选任务。原技能、规则与学习实验可以独立运行。默认不调用外部 API。
- 智能体动作遵循游戏机制；环境管理/重置特权接口与智能体接口严格隔离。
- 实验存档与个人游戏存档严格隔离。

## 目录结构

```text
StarDeepValley/
├── configs/                # 环境、奖励、加速模式配置
├── data/
│   ├── knowledge/          # 结构化游戏知识 JSON
│   ├── strategies/         # 专家路线与配置
│   ├── trajectories/       # 轨迹记录输出（默认 gitignore）
│   └── experiments/        # 实验运行与记忆数据库（默认 gitignore）
├── docs/
│   ├── ENVIRONMENT_AND_PLAN.md
│   ├── research/           # 第三方方案调研与许可证审查
│   └── reports/            # 基准测试与阶段总结
├── mods/StarDeepBridge/    # C# SMAPI 桥接 Mod (net6.0)
├── scripts/                # 部署、运行、基准测试、演示脚本
├── src/stardeep/
│   ├── protocol/           # 版本化通信协议与状态/动作/事件 Schema
│   ├── client/             # TCP/NDJSON 客户端（心跳、超时、重连、批处理）
│   ├── env/                # Gymnasium 风格统一环境接口与多时间粒度封装
│   ├── agent/              # 分层 Agent Runtime (战略/任务/技能/执行)
│   ├── skills/             # Skill Library（原语 + 复合技能，多实现可替换）
│   ├── knowledge/          # 知识库加载与自然语言视图
│   ├── experts/            # 专家策略与示范轨迹生成器
│   ├── sim/                # MicroSimulator (钓鱼) 与 MacroSimulator (农场)
│   ├── world_model/        # 世界模型接口与规则预测基线
│   ├── reward/             # 资产估值、多目标奖励与势函数塑形
│   ├── memory/             # 工作/情景/语义/任务记忆与经验检索
│   ├── recording/          # JSONL 轨迹记录与回放分析
│   ├── benchmark/          # 吞吐量、延迟、资源占用与一致性基准
│   └── monitor/            # FastAPI 本地监控面板（预留长期模块入口）
└── tests/                  # 单元测试与端到端集成测试
```

## 快速开始

### 1. 环境准备

本机优先使用已有 Python 3.13 虚拟环境。完整测试还需要 PyTorch、Gymnasium、pytest、FastAPI 和 httpx。首轮训练使用 CPU，复现步骤见 [Phase 1 报告](docs/reports/PHASE1_FISHING.md)。

```powershell
.\.venv\Scripts\Activate.ps1
python -m pytest -q
```

### 2. 运行端到端演示（不依赖游戏启动）

```powershell
# 运行钓鱼技能可替换验证 + 轨迹记录与回放分析
python scripts/demo_end_to_end.py

# 运行协议回环性能基准测试
python scripts/run_benchmark.py --mode loopback

# 启动基础本地监控面板
python scripts/run_monitor.py
```

### 3. 构建与部署 SMAPI 桥接 Mod

需要本机安装 `Microsoft.NETCore.App.Ref 6.0.x`（`dotnet build` 在线环境会自动还原，或在配置好目标框架后构建）：

```powershell
dotnet build mods/StarDeepBridge/StarDeepBridge.csproj -c Release -p:GamePath="D:\Steam\steamapps\common\Stardew Valley"
```

首轮真机实验由 `scripts/phase1_live.py` 自行建立隔离目录、核验路径并启动单 Mod 实例。不要将个人 Mods 或存档目录传入训练脚本。

## 文档导航

- [环境核查与 Phase 0 实施计划](docs/ENVIRONMENT_AND_PLAN.md)
- [高速环境与第三方项目调研](docs/research/THIRD_PARTY_SURVEY.md)
- [协议规范 v0.1.0](docs/PROTOCOL_V0_1.md)
- [Phase 0 阶段报告](docs/reports/PHASE0_REPORT.md)
