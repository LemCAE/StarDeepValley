# C01c 移动校准与正常玩家行为审查包（v1）· 2026-12-31

**状态**：C01c 完成，提交 Codex 审查；可继续推进 C02（自然语言指导、记忆、自主周与真实浏览器接管）。  
**基线**：`feae0a5`（工作区未提交改动全部保留，含 Codex 原始改动与 C01b 记录）。  
**默认模型**：本机 `Qwen3.5-9B-IQ4_XS`（`-c 4096 -np 1 --offline --reasoning off`，`127.0.0.1:17863`）。已预留默认禁用的 OpenAI 兼容 API 接口（`OpenAICompatConfig` + `choose_openai_compat`），未经显式 `authorized=true` 与 API Key 环境变量绝不发起外部请求。  
**测试**：`pytest -q` → `106 passed, 1 warning`；`StarDeepBridge` Release 编译 → `0` 警告 `0` 错误。

## 一、第一优先级：移动系统根因定位与前后对比

### 根因
对 `C01b_dev_20261231_024002/actions.jsonl` 246 条农场移动采样复算发现：当 `repeat_ticks = T ≥ 3` 时，实际推进了 `2T − 3` 次（`T=4` 为 `6.60 px/tick`，`T=12` 为 `7.47–9.68 px/tick`，`T=48` 达 **`10.34 px/tick`**，接近原生 `5.28 px/tick` 的 **2 倍**）。根因是 [ActionExecutor.cs](file:///d:/Project/StarDeepValley/mods/StarDeepBridge/ActionExecutor.cs) 的 `TickInputs()` 在 `UpdateTicking` 里手动调用了一次 `Game1.player.MovePosition(...)`，同 tick 原生 `Game1._update` 又调用了第二次。

### 参考开源实现与修复
已拉取并阅读 `duckxy166/stardew-ai-agent`（`WalkController.cs`、`WalkMath.cs`）与 `Darianliu23/dsh-stardew-blind-whale-farmer`（`Pathfinder.cs`、`GameActions.FieldPlan.cs`、`GameActions.Clearing.cs`）：
1. **移除重复 `MovePosition`**（[ActionExecutor.cs](file:///d:/Project/StarDeepValley/mods/StarDeepBridge/ActionExecutor.cs)）：只维持合法方向输入，由原生 `Game1._update` 每 tick 推进一次。
2. **`UpdateControlInput` 屏蔽空闲键盘**（[RunModeController.cs](file:///d:/Project/StarDeepValley/mods/StarDeepBridge/RunModeController.cs)，借鉴 `WalkController.cs`）：仅在 AI 主动持移动键时跳过键鼠轮询，防止聚焦窗口把 AI 农夫每 tick `Halt()`，且人工接管时保持 100% 原生键鼠控制。失焦时（`!GameRunner.instance.IsActive`）由 `OnTickBegin()` 兜底施加方向输入，避免像 `030931` D3 那样失焦停在床边。
3. **动态贪心最近邻清障**（[farm_nav.py](file:///d:/Project/StarDeepValley/src/stardeep/agent/farm_nav.py)，借鉴 `GameActions.Clearing.cs`）：每清掉一格后按曼哈顿距离挑离玩家当前格子最近的未清杂物。
4. **未修项如实记录**：参照 `GameActions.Clearing.cs` 在 `ActionExecutor.cs` 对 `MeleeWeapon` 直接调用 `DoFunction(ignoreClick:true)` 仍未能割掉 `(O)784`（`C01c_movecal_20261231_030512` `scythe_test.ok=false`），当前保留斧头清草（2 体力/处）。

### 移动校准结果（`C01c_movecal_20261231_030512`）

|测试项|C01b 基线|C01c 修复后|
|---|---:|---:|
|`T=1, 2, 3` 速度|*(未单测)*|**精确 `5.280 px/tick`**（5.28 / 10.56 / 15.84 px）|
|`T=4` 速度|`6.60 px/tick` (1.25×)|**精确 `5.280 px/tick`**（21.12 px）|
|`T=6` 速度|`7.92 px/tick` (1.50×)|**精确 `5.280 px/tick`**（31.68 px）|
|`T=8` 速度|`8.58 px/tick` (1.63×)|**精确 `5.280 px/tick`**（42.24 px）|
|`T=12` 速度|`7.47–9.68 px/tick` (1.83×)|**精确 `5.280 px/tick`**（63.36 px，恰好 1 格）|
|`T=24` 速度|`~10.0 px/tick` (1.9×)|**`4.950 px/tick`**（118.80 px，末段触碰边界）|
|四向单格移动|过冲折返|**4/4 `ok=True`，均精确 `12` tick**|
|城镇→海滩|`travel_beach_failed`（旧档）|**`bus=True, town=True, beach=True`（11.78s）**|
|播种反向纠正率|**`11/15`（73.3%）**|**`0/15`（`0.0%`，`0` 无效移动）**|
|浇水反向纠正率|**`13/15`（86.7%）**|**`0/15`（`0.0%`，`0` 无效移动）**|
|进屋 / 睡觉反向率|存在振荡|**`0/1`（`0.0%`）/ `0/1`（`0.0%`）**|

## 二、第二优先级：正常玩家行为与三日主回放对比

### 改动
- [spring_start.md](file:///d:/Project/StarDeepValley/configs/spring_start.md)：修正“出货后直接睡觉”的不完整表述，明确出货不等于一天结束；增加每日整体规划、`hours_left` 剩余时间与 `energy_pct` 体力评估。
- [solo_live.py](file:///d:/Project/StarDeepValley/scripts/solo_live.py)：新增 `forage`（农场就近采集）、`refill_can`（池塘补水）、`--watch` 无跳绘观看开关、真实暂停/接管/恢复与丢弃陈旧决策；按用户意见**移除钓鱼趟数硬上限**（仅保留 17:00 返程提醒、18:30 收口、体力 ≥45 与背包空位门控）；新增活动时间分布、控制权细分与移动质量统计。

### 主交付 `C01c_dev_20261231_032125` vs C01b `024002`

|指标|C01b `024002`|C01c `032125`|
|---|---|---|
|睡觉时刻（D1 / D2 / D3）|`07:00 / 08:10 / 06:00`|**`09:50 / 19:30 / 18:50`**|
|每日活跃时长（D1 / D2 / D3）|`60m / 130m / 0m`|**`230m / 810m (13.5h) / 770m (12.8h)`**|
|春 4 早现金（`e_d`）|`540G`（`0`）|**`770G`**（`500→480→460→770`，**`+310G` 实收，3/3 夜 `e_d=0`**）|
|春 4 早作物数|`15`（phase 3）|**`17`**（15 株 phase 3 + 2 株自购 phase 2）|
|钓鱼成果（普通鱼覆盖）|`1` 条（首钓保护）|**`9` 条**（D2 钓 4 条 + D3 钓 5 条，含 **8 条非保护普通鱼**，钓鱼经验 **0→261 升至 1 级**）|
|池塘补水|`-`|**D2.4 `refill_can` `8→40`**|
|中途出货不早睡|否|**D3.3（13:50）投箱 7 条后继续出门再钓 2 条**|
|`multi_work` 模型直选|`11/11`|**`18/18`（100%）**|
|体力/时间充沛时选非睡眠 / 早睡|多次早睡|**`17/17` / `0` 次早睡**|
|播种反向率|`11/15`（73.3%）|**`0/15`（`0.0%`，`24` 次移动，`0` 无效）**|
|浇水反向率|`13/15`（86.7%）|**`0/16`（`0.0%`，`50` 次移动，`0` 无效）**|
|睡觉 / 进屋反向率|存在振荡|**`0/6`（`0.0%`）/ `0/1`（`0.0%`）**|
|超时 / 异常|`0`|**`0`**|

### 每日活动时间分布（`C01c_dev_20261231_032125`）
- **D1（晴，6:00→9:50，230 分钟）**：`plant` 30m（15/15）、`clear` 20m（`10→0`）、`buy_1` 170m（20G 种第 16 株）。*D1.6 后因钓鱼春二开放、今日已购种且院内无杂物，仅剩睡觉（`single_option`）。*
- **D2（晴，6:00→19:30，810 分钟）**：`water` 20m（16/16）、`refill_can` 10m（`8→40`）、`buy_1` 200m（20G 种第 17 株）、`fish` 580m（4 趟全中，领竹竿 + 3 条普通鱼）。
- **D3（雨，周三皮埃尔休息，6:00→18:50，770 分钟）**：`fish` 760m（5 趟全中）、`ship` 10m（13:50 中途投箱 7 条），次晨 `ShippingMenu` 实收 `+310G`；**注意 `solo_d3` 中 `LevelUpMenu` 触发了大量重复 `menu_confirm` 点击**（最终关掉并进入 `ShippingMenu`，但未做到一次点中退出，详见第三节）。
- **独立 XML 核验（春 4 早）**：`day=4, money=770, crops=17 (phases=[2, 3]), fishing_xp=261`，背包留有 2 条鱼（Anchovy、Flounder）及 Bamboo Pole/Stone/Fiber/Wood；3/3 夜 `day_ending/saving/saved/day_started` 齐全且 `tick_drifts=0`；管理负控 `ADMIN_LOCKED`。

### 中间失败记录（已保留原始目录）
- `C01c_movecal_20261231_025944`：移除重复 `MovePosition` 后发现固定 `-3` tick 损耗（`T=1..3` 为 `0 px`）。
- `C01c_movecal_20261231_030335`：出生第 18 tick 提前发移动撞上开局冻结。
- `C01c_dev_20261231_030931`：D2 活跃至 17:20（补水、购种、钓 3 条、中途出货、`+60G`），**播种/浇水反向率 0.0%**；D3 失焦导致 `UpdateControlInput` 未触发停在床边 `[9,9]` → 已补失焦兜底并在 `032125` 完整跑通 3 天。
- `C01c_dev_20261231_031935`：`OnTickBegin`/`OnTickEnd` 出现固定 `-2` tick 损耗 → 已切回 `UpdateControlInputPrefix` 主路径 + 失焦兜底。

## 三、未解决问题与 C02 交接建议

1. **`LevelUpMenu` 重复点击 OK 缺陷（现场发现）**：`C01c_dev_20261231_032125` `solo_d3` 钓鱼升至 1 级弹出 `LevelUpMenu` 后，`menu_confirm` 连续返回 `ok=True clicked LevelUpMenu okButton` 约 400 次（界面仍保持 `LevelUpMenu`），最终才进入 `ShippingMenu`（疑为 `receiveLeftClick` 坐标/退出动画与 `SleepNightSkill` 无冷却连点导致）。下一批须排查 `LevelUpMenu.okButtonClicked()` / 按钮命中区域与防连点冷却。
2. **镰刀 `MeleeWeapon`（0 体力清草）**：仍未打通（当前用斧头耗 2 体力替代），需后续在 C# 端走 `setFarmerAnimating` / `DoDamage` 帧路径排查。
3. **D1 剩余时间利用**：D1 在 09:50 睡下是因为 `fish` 春二开放且 D1 无 `forage`/砍树/镇上采集。C02/后续可接入镇上/巴士站采集、砍树储备木材，使春一也能自然过到下午。
4. **傍晚收口前自动检查待卖物**：D2.10（19:30）与 D3.6（18:50）因时间已过 18:30/19:00 门控直接 `single_option` 睡觉，导致各留了 4 条 / 2 条鱼在背包里没投箱。建议允许 **18:30–20:30 在农场时仍保留 `ship` 选项**（顺手投箱不耗时太长！）。
5. **单次运行真实耗时偏长**：`032125` 钓 9 条鱼共耗时 **17m26s**（主要是 9 次 Farm↔Beach 往返与渲染帧）。若 C02c 要跑 8 根自主周，建议先实测 `watch=False` 下的 `step_until_event` 耗时或让一趟钓鱼支持连续多抛/留海边再决策。
6. **待实机验收项**：`--watch` 正常观看速度下的画面连续性及 `--monitor-port` 浏览器真实人工接管/恢复、`forage` 自然触发、成熟收割（春 5+）、`--mode lesson` 回归、以及 C02 的长期记忆/对话指导/自主周。
7. **默认禁用的外部 API 接口**：已在 [solo.py](file:///d:/Project/StarDeepValley/src/stardeep/agent/solo.py) 预留 `OpenAICompatConfig` + `choose_openai_compat`（单测验证未授权抛 `PermissionError`），未执行任何外部调用。
