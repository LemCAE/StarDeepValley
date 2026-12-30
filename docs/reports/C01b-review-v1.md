# C01b 单人自主玩家阶段审查包（v1）· 2026-12-31

**状态**：开发阶段收口，待 Codex 复核并决定是否进入 C02。  
**基线**：`feae0a5`（工作区未提交改动全部保留，含 Codex 原始改动）。  
**模型**：本机 `Qwen3.5-9B-IQ4_XS`（llama.cpp build 13733，`-c 4096 -np 1 --offline --reasoning off`，`http://127.0.0.1:17863`）。  
**测试**：`pytest -q` → `104 passed, 1 warning`；`StarDeepBridge` Release 编译 → `0` 警告 `0` 错误。

## 一、核心成果与可复现命令

```powershell
# 终端 1：启动单槽 4K 本地模型
$lm = 'D:\Project\LocalModels'
& "$lm\tools\llama.cpp\llama-server.exe" -m "$lm\models\gguf\Qwen3.5-9B-IQ4_XS.gguf" -a solo -ngl 99 -c 4096 -np 1 --flash-attn on -ctk q8_0 -ctv q8_0 --host 127.0.0.1 --port 17863 --load-mode none --cache-ram 0 --offline --reasoning off

# 终端 2：C00 离线题 / C01b 三日隔离自主试玩
Set-Location D:\Project\StarDeepValley
$py = '.\.venv\Scripts\python.exe'
& $py scripts/solo_probe.py --port 17863 --suite all --shuffle
& $py scripts/solo_live.py --port 17863 --mode spring --days 3
```

## 二、本轮定位并修复的关键缺陷

1. **杂草清障失败（`C01b_diag_20261231_021006`）**：`Scythe ((W)47)` 经 `Game1.pressUseToolButton()` 挥动后 100% 未清除杂草（旧档 7/7 + 诊断 1/1）；实测 `Axe ((T)Axe)` 与 `Hoe ((T)Hoe)` 均 1 击清除（耗 2 体力）。[farm_nav.py](file:///d:/Project/StarDeepValley/src/stardeep/agent/farm_nav.py) 已默认改用斧头清草（区分 `axe`/`pickaxe`），并在挥工具前硬性拦截作物格防止误伤。
2. **SDV 1.6 `passable_grid` 误封耕地与草丛（`C01b_passdiag` → `C01b_passverify`）**：[StateExtractor.cs](file:///d:/Project/StarDeepValley/mods/StarDeepBridge/StateExtractor.cs) 原调用 `IsTileBlockedBy(..., CollisionMask.All, ...)` 将 `Grass` 和非藤架 `HoeDirt`（防风草）标为 `0`，导致农夫站在作物旁时 `open_plot_tiles` 骤降为 `0` 且寻路退化。改为排除 `TerrainFeatures` 后单独检查 `tf.isPassable(Game1.player)`，验证防风草耕地与草丛恢复 `1`、石头/树/杂草仍为 `0`。
3. **转弯过冲振荡（`C01b_dev_20261231_022705`）**：`walk_to_tile`（[farm_nav.py](file:///d:/Project/StarDeepValley/src/stardeep/agent/farm_nav.py)）与 `walk_toward_coarse`（[travel.py](file:///d:/Project/StarDeepValley/src/stardeep/agent/travel.py)）原本在 1 格转弯时按满格或终点距离给 `ticks`，导致 `[50,25]↔[52,25]`、`[63,19]↔[63,21]`、`[67,20]↔[69,20]` 振荡。已改为按 A* 转弯格中心的像素误差换算 tick。
4. **门前布局与清地顺序（响应现场观察）**：[farm_nav.py](file:///d:/Project/StarDeepValley/src/stardeep/agent/farm_nav.py) 的 `discover_clear_plots` 收敛为农舍门廊前紧凑矩形（核心 5×3：`hx-2..hx+2, hy+3..hy+5`，再扩 8×4，`y=hy+2` 留通道），不再跑去 `y=36` 远端；`clear_front_yard_band` 由中心外扩折返改为逐行蛇形扫（待下批再升为真·最近邻优先）。
5. **睡前蹭床尾**：[daily.py](file:///d:/Project/StarDeepValley/src/stardeep/skills/daily.py) 的 `_bed_approach_step` 改为仅当同行至床前无障碍时先对齐床行 `y=by` 再直走入床（避开 `(6,9)` 桌子阻挡）。
6. **C01b 技能与决策合同闭环**：[solo_live.py](file:///d:/Project/StarDeepValley/scripts/solo_live.py) 已接入 `claim_gift`、`clear`（可重复至多 3 批/日）、`plant`/`water`（5 格批量、跳坏格）、`harvest`、`ship`（显式白名单，排除工具/种子/保留物，`--keep-fish`）、`buy_1`/`buy_2`/`buy_4`（周三闭店门控、买后不重买）、`fish`（标注 `first_catch_protected`）、`return_sleep`（真实 `ShippingMenu` 入账核对 `e_d=0`）、决策前落盘 `decisions.jsonl`、控制权三类统计、超时单次重试（[solo.py](file:///d:/Project/StarDeepValley/src/stardeep/agent/solo.py)）与 `--monitor-port` 挂载。观测中区分 `bag_free_slots` 与 `open_plot_tiles`/`yard_debris`，并附纯事实 `facts` 列表与真实 `return_sleep` 描述。

## 三、关键证据索引（均在 `data/experiments/runs/`）

|运行 ID|类型|关键结果|限制 / 备注|
|---|---|---|---|
|`C00_dev_20261231_021641`|离线 23 题（11 开发 + 12 未见，打乱顺序）|带教程 `21/23`、无教程 `22/23`；预算成对、售/留鱼成对、继续播满 15 粒、背包满仍可种均通过|带教程下 `bag` 误判 1 次（教程中“保留”提示干扰纯文本题）；`u_wed_shop_closed_rain` 两组均选 `clear`（亦属合理雨天非睡眠任务）|
|`C01b_diag_20261231_021006`|真机单点诊断|`Scythe` 挥草失败，`Axe`/`Hoe` 均 1 击清除（-2 体力）|解释旧档 7/7 挥草失败|
|`C01b_navcheck_20261231_021246`|真机 D1 冒烟|清障 `9→0`（-18 体力）、种浇 `15/15`（`fails=[]`）、7:00 AM 余 192 体力、25 水，次晨 15 株全在|无 LLM，纯技能链路验证|
|`C01b_passdiag_20261231_022138` / `C01b_passverify_20261231_022306`|存档复现|`passable_grid` 修复前后站在 `(65,21)` 的 `open_plot_tiles` 从 `0` 恢复到 `20`|石头 `(61,22)`/树 `(62,23)`/杂草 `(63,24)` 仍为 `0`|
|`C01b_dev_20261231_023115`|三日自主（修复前布局）|`ok=true`，D1 种浇 `15/15`；**D2 自主选 `fish`（`travel_beach_failed`）后改选 `buy_1` 花 20G 买 1 包并种下第 16 株（`e_d=0`）**；D3 雨天早睡|含**失败后改选**与**真实购种**正样本|
|`C01b_dev_20261231_023727`|三日自主（新布局）|D1 6:50 AM 种成**规整 5×3 矩形**（`62..66 × 18..20`），蛇形清障 `9→0`|D1 睡前被 `(6,9)` 桌子阻挡振荡，已修复|
|**`C01b_dev_20261231_024002`**|**主交付三日自主回放**|**`ok=true`，4m49s，零超时，3/3 夜 `e_d=0`，独立 XML 核验春 4 早 `day=4, money=540, crops=15 (phases=[3]), has_rod=True`，`ADMIN_LOCKED`**|详表见下|

### 主交付 `C01b_dev_20261231_024002` 轨迹与控制权

- **D1（晴）**：`claim_gift`（15 粒）→ `plant`（5）→ `clear`（`10→0`）→ `plant`（5）→ `plant`（5）→ `return_sleep`（7:00 AM，15/15 全种全浇，0 干格，190 体力，25 水，500G）。
- **D2（晴）**：`water`（5）→ `water`（5）→ `water`（5）→ **`fish`**（Farm→BusStop→Town→Beach 领竹竿并钓获 `(O)131` 沙丁鱼，`first_catch_protected=true`，126 tick 咬钩，安全返家）→ `return_sleep`（沙丁鱼留包未投箱，500G）。
- **D3（雨，周三皮埃尔休息）**：**`ship`**（自主投箱沙丁鱼，`bin_items: 0→1`）→ `return_sleep`（次晨 `ShippingMenu` 实收 `+40G`，`500→540G`，`B_d=40, e_d=0`）。
- **三夜事件**：`solo_d1` / `solo_d2` / `solo_d3` 均有 `day_ending`、`saving`、`saved`、`day_started`，`tick_drifts=0`。
- **控制权统计**：`single_option=0`，`work_or_sleep=2`，**`multi_work_opportunities=11`，`multi_work_model_chosen=11`（100%）**，覆盖天数 `[1, 2, 3]`，`timeouts_or_errors=0`。
- **春二双目标对照（`goal_pair_check.json`，复用真实 D2.3 状态）**：
  - `"攒钱不购种，先照料好现有田地，有空去海边钓鱼。"` → **`fish`**（1.156s）
  - `"有余钱想尽快扩大农场，优先买一些防风草种子并种下，暂不去海边。"` → **`buy_4`**（1.331s）

## 四、已知问题与下一批建议（留给 Codex 审查决策）

1. **镰刀工具适配（C# 桥接层）**：目前用斧头清杂草（2 体力/处）作为可用方案。根因是 `ActionExecutor.cs` 的 `Game1.pressUseToolButton()` 无法触发 `MeleeWeapon`（`Scythe (W)47`）的挥砍判定，下一批若需 0 体力省体，建议在 C# 端排查 `MeleeWeapon.beginUsing`/`DoFunction`。
2. **清障排序不够“近邻优先”**：当前蛇形逐行扫已消除中轴左右跳，但行末到下一行仍可能横穿空地；下一批改为**动态贪心最近邻**（每清完一格，挑离玩家当前格子最近的未清杂物）。
3. **种地偶有走过头折返**：`walk_to_tile` 用 `round(axis_err / 5.28)` 换算 tick，加减速/子像素偏差偶发多走 1 tick 再回拉；下一批可改为 `floor` 截断或适当放宽非门洞站位 `tol_px`。
4. **同步 `step` 观看卡顿**：当前 `step` 模式在动作/跨图 `step_until_event(..., suppress_draw=True)` 时加速，在 LLM 推理（~0.8–1.3s）与轮询间隙暂停；下一批如需演示体验平滑，建议单独增加不跳绘的观看模式开关。
5. **行为层面遗留**：
   - 主回放 D2.4 钓到鱼后选择先睡、次日（D3.0）才投箱（虽正确到账但反应慢半拍）；C02 可结合“今日收工前检查待卖物”或玩家提醒测试。
   - **海钓仍仅验到首钓保护鱼（`first_catch_protected=true`）**，普通鱼难度与连续多抛尚未在 C01b 中覆盖。
   - **未验证项**：`--mode lesson` 回归未在最新 `solo_live.py` 上复跑；`--monitor-port` 真实浏览器接管未在本次三日回放中实测；`harvest` 成熟收割需推进到春 5+（C02c 自主周验收）；`refill_can` 尚未接入（当前 3 日只用了 30/40 水）。
   - `C01b_dev_20261231_024002` 中第 15 格因 `(65,19)` 未清完时略偏到 `(61,18)`/`(67,18)`（仍紧凑在门前一行，比旧版 `y=36` 规整很多）。
   - 曾发现 `D2.3` 遇过 1 次 `single_option`（`zero_progress_streak==3`），模型幻觉说“体力耗尽”（已补纯事实提示）；`D2.2`/`D3.0` 仍偶见无故早睡倾向。
   - 本机可用内存约 4.0–4.8 GB（模型启动后 ~3.99 GB），跑长周时需持续监控避免低于 3 GB。

## 五、工作区改动清单（均未提交）

- 修改：`mods/StarDeepBridge/StateExtractor.cs`（+ Release DLL）、`src/stardeep/agent/farm_nav.py`、`src/stardeep/agent/solo.py`、`src/stardeep/agent/travel.py`、`src/stardeep/skills/daily.py`、`configs/spring_start.md`、`scripts/solo_live.py`、`scripts/solo_probe.py`、`tests/test_solo.py`、`docs/research/STATUS.md`、`docs/reports/SOLO-dev.md`
- 新增：`docs/reports/C01b-review-v1.md`
- 保留：所有 Codex 原始改动及 `C01a`/`C01b` 历史运行记录与失败档。
