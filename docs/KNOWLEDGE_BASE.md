# 游戏知识库与专家策略说明

结构化权威数据源：[data/knowledge/game_knowledge_v0_1.json](../data/knowledge/game_knowledge_v0_1.json)

## 1. 模块职责

- `stardeep.knowledge.KnowledgeBase`：加载结构化 JSON，并提供按季节检索作物、最优日均收益作物查询、分领域操作要点、第一年路线以及 `to_natural_language()` 自然语言视图（供人工或未来可选 LLM 阅读）。
- `stardeep.experts`：与 `AgentRuntime` 核心逻辑解耦，当前提供 4 个代表性专家策略：
  1. `basic_clearing`：基础开荒（种植防风草、浇水、收获、出售、轻度钓鱼）
  2. `farming_economy`：知识引导种植经营（按 `gold_per_day` 选作物并周转资金）
  3. `fishing_profit`：前期钓鱼赚钱加速
  4. `basic_mining`：按当日运气决定矿洞采集与钓鱼配比
- 专家策略通过 `generate_demonstration_trajectory()` 在 `FarmMacroSimulator` 上自动生成标准 JSONL 示范数据集（`trajectory_source="expert"`），可供后续行为克隆、模仿学习与世界模型校准使用。

## 2. 扩展方式

后续可将 1.6 完整物品/配方/鱼类/矿洞表从游戏数据解包后导入 `data/knowledge/`，无需修改上层 `AgentRuntime` 或 `WorldModel` 接口。
