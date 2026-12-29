# StarDeep Valley — 研究交接文档（Phase 0.5）

> 历史交接。当前入口为[研究路线](RESEARCH.md)及[首轮报告](reports/PHASE1_FISHING.md)。下文的 6/6 涉及首钓保护，旧示范有四局漏记截断，reset 只暂存快照。真机实验请按新报告执行。

本文面向后续接手算法与机器学习研究的开发者/智能体（如 Codex），提供无需重新阅读底层通信代码即可快速开展实验的完整入口。

## 1. 项目结构与模块职责

```text
StarDeepValley/
├── configs/default.yaml              # 默认运行/奖励/加速/监控配置
├── data/
│   ├── knowledge/                    # 结构化知识（含从 SDV 1.6.15 实导的 50 作物 / 64 鱼类 / 807 物品）
│   ├── mods_minimal/                 # 训练专用精简 --mods-path（仅 StarDeepBridge，gitignore）
│   ├── saves/stardeep_experiments/   # 独立实验存档与快照（gitignore，与个人存档严格隔离）
│   ├── trajectories/                 # JSONL 轨迹与示范数据集（gitignore）
│   └── experiments/                  # 模型 checkpoint（models/）、记忆库、配对误差记录
├── mods/StarDeepBridge/              # C# SMAPI 桥接 Mod (net6.0)
├── scripts/                          # 启动、数据导出、基准、训练冒烟、监控脚本
├── src/stardeep/
│   ├── protocol/                     # v0.1.0 NDJSON 协议、7 种观测 Scope、A0-A4 动作、特权隔离
│   ├── client/                       # TCP 客户端（心跳/重连/批处理/事件）+ MockBridgeServer
│   ├── env/                          # StarDeepEnv、RealStardewEnv、FishingMicroEnv、MacroFarmEnv
│   ├── agent/                        # 四层 AgentRuntime（战略/任务/技能/执行）
│   ├── skills/                       # Options Framework 接口 + SkillRegistry 热替换
│   ├── knowledge/                    # KnowledgeBase（JSON + 自然语言视图）
│   ├── experts/                      # 4 个解耦专家策略与示范轨迹生成器
│   ├── sim/                          # FishingMicroSimulator / VectorizedFishingSim / FarmMacroSimulator
│   ├── ml/                           # ModelHub、TrajectoryDataset、GymFishingEnv / GymVectorFishingEnv
│   ├── world_model/                  # WorldModel 接口、RuleBasedWorldModel、PairedRecordStore
│   ├── reward/                       # AssetValuator、RewardCalculator（势函数防重复计价）、EvaluationMetrics
│   ├── memory/                       # 工作/情景(SQLite)/语义/目标记忆
│   ├── recording/                    # JSONL 流式记录、回放与统计
│   ├── benchmark/                    # 吞吐/延迟/一致性基准
│   └── monitor/                      # FastAPI 监控面板（含资源、模型、技能切换、轨迹预览）
└── tests/                            # 自动化单元测试与集成测试
```

## 2. 启动真实游戏环境（隔离存档 + 精简 Mod + 后台全速）

```powershell
# 默认仅加载 StarDeepBridge（~905 MB 内存），不修改个人 Mods 与个人存档
.\scripts\launch_isolated_game.ps1

# 需要加载个人 Mods 调试时
.\scripts\launch_isolated_game.ps1 -UsePersonalMods
```

说明：
- `SaveIsolationGuard` 通过 Harmony 拦截 `Program.GetSavesFolder()` / `Program.GetAppDataFolder("Saves")`，只要设置了 `STARDEEP_SAVES_DIR`，游戏所有存档读写均重定向至 `data/saves/stardeep_experiments/active/`。
- `RunInBackground: true` 自动禁用失焦暂停并清零 `InactiveSleepTime`，最小化/后台仍可全速运行。
- 推荐高速训练参数：`mode="turbo", speed_multiplier=64, skip_draw_every_n=-1`（启用 `GameRunner.SuppressDraw()` 无渲染加速）。
- **安全边界**：`config.json` 默认 `PrivilegedChannelEnabled: false`，正式智能体通道 `submit_action` 始终拦截 `set_money`/`give_item`/`admin.*` 等特权操作。

## 3. 启动专项模拟器与宏观模拟器

```python
from stardeep.ml.gym_compat import GymFishingEnv, GymVectorFishingEnv
from stardeep.sim import FishingConfig, FishingMicroSimulator, VectorizedFishingSim
from stardeep.env import MacroFarmEnv

# 单实例 Gymnasium 钓鱼环境（6 维归一化观测，2 动作: 0=松开, 1=按住）
env = GymFishingEnv(FishingConfig(difficulty=42.0, fishing_level=2), seed=42)
obs, info = env.reset(seed=42)
obs, reward, terminated, truncated, info = env.step(1)

# 高速向量化钓鱼环境（~393 万 tick/s）
vec = GymVectorFishingEnv(num_envs=256, seed=42)
obs_batch = vec.reset()  # shape: (256, 6)

# 农场宏观模拟环境（按任务/天推进）
macro = MacroFarmEnv(seed=42)
st, info = macro.reset(seed=42)
st, rew, done, trunc, info = macro.step(("buy_seeds", {"crop": "Parsnip", "quantity": 5}))
```

## 4. 获取专家示范数据与加载数据集

```python
from stardeep.experts import ALL_STRATEGIES, generate_demonstration_trajectory
from stardeep.ml import TrajectoryDataset, extract_fishing_obs_from_dict, extract_fishing_action_from_dict

# 生成宏观专家示范（支持 basic_clearing / farming_economy / fishing_profit / basic_mining）
generate_demonstration_trajectory(ALL_STRATEGIES["farming_economy"], "data/trajectories/farm_demo.jsonl", days=14, seed=42)

# 读取任意 JSONL 轨迹为训练批次
ds = TrajectoryDataset(
    ["data/trajectories/smoke_pd_expert_fishing.jsonl"],
    obs_fn=extract_fishing_obs_from_dict,
    action_fn=extract_fishing_action_from_dict,
)
for batch in ds.iter_batches(batch_size=256, shuffle=True, seed=42):
    # batch["obs"], batch["actions"], batch["rewards"], batch["next_obs"], batch["dones"]
    ...
```

## 5. 注册新神经网络技能并热替换部署

```python
from stardeep.agent import AgentRuntime, FixedGoalStrategy, SingleSkillTaskPlanner
from stardeep.ml import ModelHub, fishing_state_to_obs
from stardeep.skills import LearnedFishingStub, create_default_registry

hub = ModelHub("data/experiments/models")
meta, ckpt = hub.load_checkpoint("fishing_mlp_smoke_v0", map_location="cpu")

def my_policy(state) -> bool:
    obs = fishing_state_to_obs(state)
    return ...  # 替换为你的 PPO / MLP / Transformer 推理

skills = create_default_registry()
skills.register(LearnedFishingStub("PPOFishing", model_fn=my_policy), set_active=True)
# 上层 AgentRuntime 与 SingleSkillTaskPlanner 无需任何修改
```

## 6. 最小训练冒烟与监控面板

```powershell
# 在独立 Python 3.13 .venv 中运行完整测试
.\.venv\Scripts\python.exe -m pytest -q

# 运行端到端 ML 冒烟（采集 -> GPU 前向/反向 -> 保存 -> 重载 -> 留出评估 -> AgentRuntime 热替换）
.\.venv\Scripts\python.exe scripts\train_fishing_smoke.py

# 启动本地监控面板 (http://127.0.0.1:18765)
.\.venv\Scripts\python.exe scripts\run_monitor.py
```

监控 API：`/api/status`、`/api/logs`、`/api/resources`、`/api/models`、`/api/world_model`、`/api/trajectories`、`/api/trajectories/{filename}`、`POST /api/control`、`POST /api/skills/select`。

## 7. 已知限制、误差与后续研究入口

- **实测数据与验证报告**：参见 [PHASE0_REPORT.md](reports/PHASE0_REPORT.md)、[phase05_live_verification.json](reports/phase05_live_verification.json)、[ml_smoke_report.json](reports/ml_smoke_report.json)。
- **模拟器误差说明**：`FishingMicroSimulator` 已按 SDV 1.6.15 精确 IL 对齐控制条加速度（`±0.25`）、进条阻尼（`×0.6`）、无全局速度衰减（`1.0`）以及上下双边界反弹（`-2/3`），单步控制条位置预测误差已达 `0.00–0.09 px`；**但鱼类运动（`bobberPosition` 随机游走）仍为近似分布模型**，真实训练时需配合域随机化或真实轨迹校准。
- **性能参考**：`FarmHouse` 单 Mod `turbo 64x` 无渲染可达 **~24.6k TPS（409×）**；大规模室外地图、多季作物与多人/NPC 密集场景尚未单独测速。
- **多实例**：单 Mod 进程内存约 **906 MB**，16 GB 内存机器理论可跑 2–4 并行实例，但多端口管理器尚未工程化封装。
- **长时稳定性**：本次已实测记录准确墙钟时长的稳定性测试；正式长时间（30 分钟+ / 整年跨日）回归可在 Phase 1 训练期间持续挂载监控验证。
