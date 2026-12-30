# PERF-v1 · 真机环境安全加速专项报告

- **状态**：**核心高收益优化已落地并经实测验证**（`307×–533×` 微基准提速、`2.4×–7.1×` 端到端墙钟提速，零机制篡改，全部账差 `e_d=0`）
- **目标**：在不改变游戏物理机制（固定 `1/60s` 逻辑步长）、随机状态控制和根档独立性的前提下，降低 D16 / W17 / S19 / H22 的墙钟耗时。

## 1. 性能剖析与核心元凶定位

基于 `D16fish_dev14`、`D16shop_val01` 和微探针 `PERF_probe01` 的真实分解：

1. **最大隐藏瓶颈（占 `step_until_event` 耗时 `98.1%`！）**：
   - 在 `PERF_probe01` 的 200 tick 探针中，`Game1._update` 实际 CPU 耗时仅 **`47.55 ms`**（`0.24 ms/tick` ≈ `4,200 TPS`），但 `tail_ms` 高达 **`3,331.44 ms`**（`16.66 ms/tick`）。
   - 反编译确认 **`Game1.newDaySync.hasStarted()` 调用了 `NetSynchronizer.processMessages()`**，在白天单机环境下每次调用都阻塞约 **`16.7 ms`**！
   - 更关键的是，该调用此前不仅在 `StepUntilEvent` 里每 tick 触发，**也在 `StateExtractor.cs` 每次 `get_state` 里无条件触发**（包括 `hold_reel` 等全部单步操作）。
2. **协议往返瓶颈**：
   - 旧模式每次移动/等待都执行 `get_state` → TCP → `submit_action` → VSync 渲染 `step` → 再 `get_state`，单次固定开销约 `85–100 ms`。
3. **寻路低效瓶颈**：
   - 旧 24 格局部窗无权 BFS 频繁贴边撞木头并在 `Town↔Beach` / `BusStop` 出口震荡折返。

## 2. 已落地的安全加速方案与使用方式

1. **守卫 `Game1.newDaySync.hasStarted()`**（[RunModeController.cs](../../mods/StarDeepBridge/RunModeController.cs)、[StateExtractor.cs](../../mods/StarDeepBridge/StateExtractor.cs)）
   - 白天正常运行期（`!Game1.newDay && !isSaving && !inSaveMenu`）绝不调用 `hasStarted()`，仅在真正进入换日/存档阶段时查询。
   - **安全边界**：过夜、菜单、存档仍严格走原有 `skip_draw=0` 渲染模式（遵守 D13 无渲染卡 `SaveGameMenu` 红线）。
2. **C# 侧事件驱动步进 `step_until_event`**（[ModEntry.cs](../../mods/StarDeepBridge/ModEntry.cs)、[RunModeController.cs](../../mods/StarDeepBridge/RunModeController.cs)、[bridge_client.py](../../src/stardeep/client/bridge_client.py)）
   - 在 C# 内严格按 `FixedStep = 1/60s` 推进最多 `max_ticks`（每步同步递增 `_lastTotalGameTime`），遇到以下任一条件立即暂停返回：
     `location_changed`、`fade_to_black`、`event_up`、`menu_open`、`menu_changed`、`target_time_of_day`、`fishing_bite`、`fishing_reeling`、`fishing_caught`、`fishing_inactive`、`player_idle`、`stalled`，或遇到 `SaveGameMenu` / `game.IsSaving` / `Game1.newDay` 立即安全交回精确渲染模式。
   - 使用示例：`client.step_until_event(max_ticks=4000, target_time_of_day=900, stop_on=["menu_open", "event_up"])`。
3. **全局静态图 + 贴障惩罚 A\* + 单向出口 + 滑角/清障**（[farm_nav.py](../../src/stardeep/agent/farm_nav.py)、[travel.py](../../src/stardeep/agent/travel.py)）
   - `get_full_map` 入图一次性缓存非程序化地图（矿洞/火山保持局部观测），叠合实时 49×49 局部窗口；`travel.py` 对 `n=1` 拐弯限幅、中心对齐单向出出口。
4. **8 方向斜走原语（已实现底层接口，待后续消融启用）**（[ActionExecutor.cs](../../mods/StarDeepBridge/ActionExecutor.cs)）
   - 支持可选 `directions: [d1, d2]`（兼容原 `direction`），走原生 `MovePosition`；尚未接入上层赶路 A\*（避免在 D16 中途改动动作语义，留待 W17 后按需配对验证）。
5. **独立进程错峰并行 `--workers N`**（[d16_shop_live.py](../../scripts/d16_shop_live.py)、[d16_week_live.py](../../scripts/d16_week_live.py)）
   - 每个根档保持**完全独立进程、独立端口、独立 `saves/active` 与 Mod 副本**，仅错峰 `15s` 启动避免冷启动竞争（单实例内存约 `1.05 GB`）。

## 3. 实测前后对比

### 3.1 微基准（`PERF_probe01` → `PERF_probe02`）

|测试项（`step_until_event`）|修复前耗时 / TPS|修复后耗时 / TPS|加速倍率 / 相对实时|
|---:|---:|---:|---:|
|`10` ticks|`197.34 ms` / `50.7 TPS`|`1.59 ms` / **`6,289.3 TPS`**|`124×`（`105×` 实时）|
|`60` ticks|`1,039.07 ms` / `57.7 TPS`|`4.10 ms` / **`14,634.1 TPS`**|`253×`（`244×` 实时）|
|`200` ticks|`3,396.66 ms` / `58.9 TPS`|`6.37 ms` / **`31,397.2 TPS`**|**`533×`**（`523×` 实时）|
|`1,000` ticks|（约 `16.7s`）|`54.30 ms` / **`18,416.2 TPS`**|`307×` 实时|

### 3.2 真实端到端任务墙钟耗时

|场景 / 指标|优化前|优化后|提升与一致性|
|---|---|---|---|
|`travel_BusStop`（单根档）|`37.4s`（169 步）|**`0.6s`**（14 步）|**`62×`**，零折返|
|`travel_Town`（单根档）|`90.9s`（365 步）|**`0.7s`**（59 步）|**`130×`**|
|`travel_Beach` 上下折返（`0↔2`）|`45` 次|**`0` 次**|消除贴栏杆震荡|
|等鱼咬钩（`149–1,430` ticks）|`~100s`|**`0.027–0.084s`**|`>1,000×`，10k–17k TPS|
|等皮埃尔 9:00 开门（`6,550` ticks）|`~100s`|**`0.315s`**|`20,794 TPS`（`347×` 实时）|
|`hold_reel` 单次（`BobberBar` 精确模式）|`100.9 ms`|**`68.6 ms`**|`-32%`（移除 `hasStarted()`）|
|自然海钓单根档（含启动+2夜+出货）|`6m01s`（`dev15`）|**`2m33s–2m55s`**（`dev18`/`new02`）|**`2.1–2.4×`**，`6/6 e_d=0`|
|商店单根档（含启动+等开门+负控+种植+过夜）|`5m12s`（`val01`）|**`1m29s`**（`val02`）|**`3.5×`**，`e_d=0`|
|商店 6 根档确认（`--workers 2`）|`29m32s`（`new01`）|**`4m10s`**（`new02`）|**`7.1×`**，`5/5` 启动均 `e_d=0`|
|成对周实验 8 根档×2 组（`--workers 2` 错峰）|预估 `~5–6h`|**`40m19s`**（`new01`）|**`~8×`**，`56/56 e_d=0`|

## 4. 适用条件与保留红线
- **可用加速**：赶路、等开门、等咬钩等无交互长段使用 `step_until_event`；正式确认集并行须错峰 `>=15s` 并保持一档一进程。
- **强制精确模式**：`BobberBar` 控条、菜单/交易、投箱、跨夜、存档（`SaveGameMenu` / `IsSaving`）均保留渲染 `step(skip_draw=0)`。
- **残余耗时构成**（后续若还需加速）：单根档冷启动 `~25–30s`、每夜渲染过夜 `~14s`、`BobberBar` 逐 tick 控制 `~37s`。大规模 RL 训练仍应在 W17/S18/S19 校准后的 Python 模拟器中进行，真机仅用于校准与闭环确认。
- **尚未验证项**：同进程复用 SMAPI（`--reuse-process`）与 8 方向斜走对端到端游戏钟/墙钟的配对消融均保留为后续可选工作，当前正式确认未启用。
