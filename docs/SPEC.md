# malt_steep_cal 接口与数据契约规范

## 1. 领域实体与字段约束

### 1.1 发芽箱传感采样记录 (`SteepBoxSample`)

| 字段名 | 类型 | 单位 / 约束 | 说明 |
| --- | --- | --- | --- |
| `box_id` | `str` | 非空标识，如 `BOX-A01` | 发芽箱编号 |
| `batch_lot` | `str` | 非空标识，如 `LOT-202604-01` | 浸渍大麦批次号 |
| `sample_seq` | `int` | `>= 0` | 箱内采样序号 |
| `germination_hour` | `float` | 半开区间 `[window_start_h, window_end_h)` | 发芽累计小时数 |
| `steep_moisture_pct` | `float \| None` | 正常 `18.0 ~ 58.0` | 浸麦含水率（%） |
| `bed_air_temp_c` | `float \| None` | 正常 `6.0 ~ 34.0` | 麦层通风温度（°C） |
| `turn_cycle_per_day` | `float \| None` | 正常 `0.5 ~ 12.0` | 每日翻麦频次（次/天） |
| `co2_vol_pct` | `float \| None` | 正常 `0.02 ~ 7.5` | 箱内 CO2 体积分数（%） |
| `oxygen_uptake_ml_kg_h` | `float \| None` | 正常 `15.0 ~ 360.0` | 麦粒氧耗速率（mL/kg·h） |
| `extract_yield_pct` | `float` | 正常 `55.0 ~ 92.0` | 实验室测得糖化溶出度（%） |
| `grain_mass_kg` | `float` | `> 0` 为有效装粮，`<= 0` 视为空槽 | 发芽箱装粮质量 |
| `barley_cultivar` | `str` | 默认 `pilsner_spring` | 大麦品种标识（如 `winter_high_protein`） |
| `chamber_state` | `str` | `active` / `empty` / `maintenance` | 发芽箱物理槽位状态 |
| `is_padding` | `bool` | 默认 `False` | 是否为微批定长对齐填充槽位 |

规范键定义：`(box_id, batch_lot, int(round(germination_hour * 1000)), sample_seq)`。

### 1.2 门控裁决状态 (`GateDecision`)

- `accepted`：正常工况样本，`weight_factor = 1.0`。
- `long_tail_retained`：已登记品种（如 `winter_high_protein`、`munich_amber`）在合理长尾区间内的高湿/长发芽周期工况，`weight_factor = 1.0`。
- `degraded`：存在轻度热点或轻微偏离但尚未卡滞的发芽箱样本，按配置降权（默认 `weight_factor = 0.2`）。
- `quarantined`：翻麦卡滞（`turn_cycle_per_day < 0.5` 且 `co2_vol_pct >= 5.8`）或突破物理硬边界的异常样本，`weight_factor = 0.0`，不参与充分统计量归约。

## 2. 数值与一致性不变量

1. **五态重排等价**：对同一有效样本集合，分别执行（a）单条微批（`chunk=1`）、（b）固定微批（`chunk=4`）、（c）整批合算、（d）随机乱序排列、（e）非均匀多分片切分后归约，五种模式产出的充分统计量摘要哈希相同，更新后的权重各分量绝对差 `< 1e-12`。
2. **空槽位零稀释**：向批次注入任意数量的 `is_padding=True`、`chamber_state="empty"` 或 `grain_mass_kg <= 0` 槽位，有效总权重 `W_sum`、特征均值、梯度向量与更新权重均保持不变。
3. **边界半开不重算**：`germination_hour == window_end_h` 属于下一窗口，在当前窗口中被裁剪；`germination_hour == window_start_h` 保留在当前窗口。
4. **极端尺度安全**：特征值达到 `1e120` 或低至 `1e-120` 时，缩放输出全部为有限浮点数（无 `NaN`/`Inf`），且不发生全零塌缩。
5. **换版状态隔离与快照不可变**：切换 `rule_version` 后，旧规则的累积梯度、Gram 矩阵、样本计数与有效权重全部清零；未完成重置时拒绝混入不同版本的微批。同一规则名（`rule_version` 令牌）以新参数重新发布时，不得覆盖旧快照：每次内容不同的发布都追加一条不可变规则快照（首版快照键等于规则名，后续版本生成 `<name>@rev<N>-<digest>` 快照键与单调 `rule_revision`）。已提交分片、检查点与回执永久绑定其产出时的快照键；按规则名提交永远解析到该名最新快照（新工艺即时生效），而撤回历史批次一律按分片绑定的旧快照冻结参数重放，对账结果与原工艺从未接收该批完全一致。
6. **批前后残差守恒**：合法步长下，加权岭回归目标函数在更新后不劣于更新前（在最优解邻域内保持在数值容差以内），且 `active_weight + quarantined_weight + degraded_lost_weight == eligible_input_weight`。
7. **幂等载荷绑定**：`idempotency_receipts` 除 `idempotency_key` 外还保存规范化请求摘要（覆盖 `shard_id`、`chunk_size`、`rule_version` 令牌与归一化 `samples`，不含乐观锁修订号）。同键同载荷的原样重试（即使发生在换版之后）返回原回执且不新增任何记录；同键但采样或载荷变化时返回 `409 Conflict`（`code="idempotency_conflict"`，`detail_code="idempotency_payload_mismatch"`），绝不用原回执冒充新采样结果。

## 3. HTTP API 契约

所有请求与响应均采用 UTF-8 编码 JSON（`application/json; charset=utf-8`）。

- `GET /healthz` -> `200 OK`
  - 返回 `{"status": "ok", "active_rule_version": "<稳定规则名>", "active_version_id": "<不可变快照键>", "active_rule_revision": <int>, "current_revision": 0}`；`active_rule_version` 是发布/上报使用的规则名（同名改参数后不变），`active_version_id` 是回执与入账权重实际归属的不可变快照键。
- `GET /routes` -> `200 OK`
  - 返回已注册路由列表与简要说明。
- `POST /malting/batches/align` -> `200 OK` / `400 Bad Request` / `409 Conflict`
  - 请求体：`{"shard_id": "...", "idempotency_key": "...", "rule_version": "...", "expected_revision": 0, "chunk_size": 4, "samples": [...]}`
  - 重复提交相同 `idempotency_key` 且规范化载荷摘要一致时返回原始结果并标记 `"idempotent_replay": true`，不新增分片/检查点/回执记录；换版后的原样重试同样命中原回执，回执中的 `rule_version`/`version_id` 仍是原快照。
  - 相同 `idempotency_key` 但采样（或 `shard_id`/`chunk_size`/规则令牌）变化时返回 `409 Conflict`，`code="idempotency_conflict"`、`detail_code="idempotency_payload_mismatch"`，原回执与原账保持不变。
  - `expected_revision` 与该快照链当前修订号不一致时返回 `409 Conflict`（`code="revision_conflict"`）。
  - 成功回执额外携带 `version_id`、`rule_name`、`rule_revision`、`request_digest`，且 `rule_version`（快照键）与同次写入的 `batch_checkpoints.rule_version` 完全一致。
- `GET /malting/checkpoints?rule_version=...&limit=20` -> `200 OK`
  - 返回按修订号倒序排列的检查点列表；`rule_version` 可传稳定规则名（仅首版快照键与名相同）或回执中的不可变快照键。
- `POST /malting/shards/retract` -> `200 OK` / `404 Not Found` / `409 Conflict`
  - 请求体：`{"shard_id": "...", "reason": "...", "expected_revision": 1}`
  - 撤回指定分片并重放其所属**不可变规则快照**下的剩余 `active` 分片，返回回滚后的新修订检查点与权重摘要；结果等价于该工艺从未接收过被撤回分片。
- `POST /malting/rules/publish` -> `200 OK` / `400 Bad Request`
  - 请求体：`{"rule_version": "...", "means": [...], "stds": [...], "ridge_alpha": 0.1, "learning_rate": 0.15, "max_grad_norm": 10.0}`
  - 注册并激活新制麦规则版本，重置当前权重与累积态基线。`rule_version` 作为稳定规则名：首次发布生成同名不可变快照（`rule_revision=1`）；同名且内容相同的重复发布幂等返回原快照；同名但参数/基线改变时追加 `rule_revision` 递增的新不可变快照并激活，旧快照及其历史批次账目不被改写。响应回显 `rule_version`（规则名）并提供 `version_id`（快照键）与 `rule_revision`。

## 4. CLI 契约

入口命令：`python3 -m malt_steep_cal <subcommand> [options]`

- `demo`：运行内置多发芽箱示例数据，输出五态等价对拍结论、更新前后权重与溶出度残差 JSON。
- `bench --boxes N --chunk-size K`：生成 `N` 条合成发芽箱记录，测量吞吐率（`boxes_per_sec`）、分片处理 P95 延迟（`p95_ms`）与 `tracemalloc` 峰值内存（`peak_kb`），输出结构化 JSON。
- `fault-replay`：逐项回放窗口边界裁剪、空箱掩码过滤、极端尺度缩放、翻麦卡滞降权与冬大麦保留、换版重置以及分片撤回回滚，输出各项验收断言 JSON。
- `serve --host H --port P --db PATH`：启动多线程 HTTP 服务与 SQLite WAL 账本。

## 5. 二期契约预留

- `POST /malting/batches/align` 预留可选 `kiln_stage` 元数据字段（二期用于关联烘干窑阶段特征，当前版本默认按发芽阶段处理）。
- `GET /malting/checkpoints` 预留 `cultivar_group` 过滤参数（二期用于按大麦品种输出分组残差漂移报告）。
