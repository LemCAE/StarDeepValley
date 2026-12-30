# 通信协议规范 v0.1.0

## 1. 传输层

- Phase 0 默认传输：`127.0.0.1:17890` 本地回环 **TCP + NDJSON**（UTF-8 单行 JSON + `\n`）。
- 选型依据：零额外依赖、易于抓包和调试、C# `System.Text.Json` 与 Python `orjson` 均原生高速支持。
- 预留扩展：客户端与服务端均抽象 `Transport` 接口，后续在性能基准证明序列化/TCP 成为瓶颈时，可无缝替换为 Named Pipe 或 Memory-Mapped File 共享内存通道。

## 2. 消息信封

### 请求 (`ProtocolRequest`)
```json
{
  "protocol_version": "0.1.0",
  "request_id": "a1b2c3d4e5f6",
  "type": "get_state | submit_action | batch | pause | resume | step | reset | set_mode | admin | heartbeat | hello | metrics",
  "timestamp": 1735500000.123,
  "payload": {}
}
```

### 响应 (`ProtocolResponse`)
```json
{
  "protocol_version": "0.1.0",
  "request_id": "a1b2c3d4e5f6",
  "ok": true,
  "error_code": null,
  "error_message": null,
  "timestamp": 1735500000.124,
  "payload": {},
  "events": []
}
```

## 3. 版本兼容策略

- 主版本或次版本不一致（如 `0.1.x` vs `0.2.x`）时，握手阶段 (`hello`) 明确返回 `VERSION_MISMATCH`。
- 修订号（patch）向后兼容。

## 4. 状态按需裁剪 (`observation_scope`)

| Scope | 包含字段 | 典型消费者 |
|-------|----------|-----------|
| `minimal` | 基础玩家状态（无背包明细）、时间、菜单、事件 | 监控心跳、轻量规划 |
| `compact` | 玩家（含背包）、时间、钓鱼、任务、菜单、事件 | 通用任务调度 |
| `fishing` | 玩家、时间、钓鱼小游戏物理状态 | `Fishing` 技能策略 |
| `farming` | 玩家、时间、农田/作物/洒水器/加工机、地图 | `Farming` 技能策略 |
| `mine` | 玩家、时间、矿洞/怪物/矿石、地图 | `Mining` 技能策略 |
| `social` | 玩家、时间、NPC 位置/好感/日程、任务 | 社交与日程规划 |
| `full` | 全部结构化字段 | 数据记录、回放、调试 |

任何面向正式智能体的观测都会过滤 `FORBIDDEN_AGENT_KEYS`（如 `rng_internal`、`rng_seed`、`future_events`、`debug_only`、`env_admin`）。

## 5. 动作分级与特权隔离

- `AgentAction`：`A0`（按键/移动/持杆）、`A1`（移动至坐标/交互/选栏）、`A2`（钓鱼/耕地/播种/浇水/收获）、`A3`（任务）、`A4`（长期目标）。Pydantic 校验显式拒绝 `admin.*`、`cheat.*`、`set_money`、`give_item`、`reset` 等特权指令。
- `AdminCommand`：仅用于环境管理通道（`reset`、`load_scenario`、`pause`、`resume`、`step`、`set_mode`、`snapshot`），且服务端默认 `privileged_channel_enabled=false`。

### 种植实验扩展

玩家字段增加 `using_tool` 和 `water_left`，后者报告背包中第一把水壶的余量。单格技能 `parsnip_plot` 使用 `farming` 观测和 `target=[x,y]`。普通动作 `plant_seed` 要求手持种子并面向相邻地块，通过游戏自身的放置检查和放置操作执行。动作回执只说明调用结果，完成判定还需检查作物、地块和背包。按 `step` 模式实测的 tick 差计时。

`prepare_farm_trial` 仅限管理通道在隔离新档、首年春一、暂停状态使用。首次进入农场，随后重置限制区域与实验物资。它会清除区域内物体并重置时间，只供一次性实验档使用。策略动作接口拒绝此指令。见 [K04–K08](reports/K04-K08.md)。

池塘实验可在进入农场后传 `pond=true`，同时指定起点 `x`（62–69，排除 65）、`y`（28–32）、`water`（0–40）、`stamina`（4 至体力上限）与布尔值 `rocks`。沿用上述限制，清理范围改为 x=61–69、y=26–33，移除相交的大型资源块，准备四类种子和可选石障。任务执行期间禁止重置。

`map.refill_tiles` 列出观测区域内游戏允许补水的水源坐标，使用地图绝对坐标。技能 `pond_job` 以 `stance=[x,y]` 指定角色站位，`crop` 取 0–3，依次在北侧地块种防风草、土豆、羽衣甘蓝或花椰菜。补水任务使用站位 [69,30]，省略作物，确认 [70,30] 是水源后面向东使用普通 `use_tool`，待动画结束并核实初级水壶余量为 40。见 [K09–K12](reports/K09-K12.md)。

## 6. 批处理与事件推送

- `batch` 请求一次发送多条 `ProtocolRequest`，降低 RTT 开销；
- 游戏内事件（`day_started`、`fish_caught`、`item_added`、`menu_changed`、`location_warped`、`mode_changed`、`reset_completed` 等）随响应的 `events` 数组增量返回，避免独立轮询。
