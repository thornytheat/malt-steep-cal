> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# malt_steep_cal — 啤酒麦芽发芽箱翻麦浸渍溶出度微批梯度累积与重排等价

面向制麦车间多发芽箱（Saladin Box）浸渍、翻麦与通风阶段传感批次的纯 Python 3.11 数值校准服务。系统接收多箱含水率、麦层风温、翻麦频次、CO2 浓度与氧耗速率批次数据，执行严格时间窗裁剪、空槽位掩码过滤、极端尺度稳健缩放、离群卡滞分片降权、高精度确定性分片归约以及版本锁定微批岭回归权重更新，保障单条流式、微批、全批、乱序与不均分片五种调度形态得到一致的麦芽糖化溶出度预测权重。

## 快速验证与本机运行

本工程仅使用 Python 3.11 标准库，无需安装第三方依赖，可在本机直接运行全部单测与 CLI 探测命令：

```bash
# 运行全部单元测试（标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 若本机已安装 pytest，也可直接运行
pytest -q

# 运行端到端发芽箱批次对齐与五态重排等价演示
PYTHONPATH=src python3 -m malt_steep_cal demo

# 运行 O(N) 吞吐、P95 延迟与峰值内存基准
PYTHONPATH=src python3 -m malt_steep_cal bench --boxes 600 --chunk-size 6

# 运行故障回放（极端尺度、空槽掩码、翻麦卡滞隔离、换版重置与分片撤回）
PYTHONPATH=src python3 -m malt_steep_cal fault-replay

# 启动本机 HTTP 校准服务（默认监听 127.0.0.1:8080）
PYTHONPATH=src python3 -m malt_steep_cal serve --host 127.0.0.1 --port 8080 --db ./malthouse_local.sqlite3
```

## 领域架构与模块职责

源码位于 `src/malt_steep_cal/`，拆分为 7 个物理隔离的领域子包，跨模块交互仅经由公开契约（`contracts.py`）与服务门面（`service.py`）形成有向无环依赖：

- `steep_intake`：发芽箱温湿与氧耗批次接入，执行 `[window_start_h, window_end_h)` 半开时间窗裁剪、空箱/填充槽位掩码分离与规范键排序切分。
- `barley_scale`：按工艺规则版本锁定特征缩放基准，完成哨兵缺失值隔离、极端量级（`1e120` / `1e-120`）幅值缩放防溢出以及零方差列安全保护。
- `germinate_gate`：识别翻麦机卡滞、通风热点与超物理边界传感异常并执行隔离或降权，同时保留高蛋白冬大麦、慕尼黑琥珀麦芽等合法长尾高湿长周期工况。
- `kilnbed_fold`：对多发芽箱分片执行规范键排序、二叉树配对 50 位十进制精度归约与锚点平移二阶矩合并，抵抗大基数偏移抵消并确保五态数值等价。
- `enzyme_accum`：基于归约后的充分统计量执行加权平滑岭回归微批梯度累积、工艺换版旧状态强制清空以及全局梯度 L2 范数裁剪更新。
- `malthouse_db`：基于 SQLite WAL 持久化制麦工艺规则、批次检查点快照、幂等提交回执、乐观锁并发修订冲突校验以及迟到/异常分片撤回重算回滚。
- `extract_replay`：执行批前/批后加权溶出度残差与目标函数守恒对账、五态重排等价验证器以及流式 `O(N)` 吞吐与 `tracemalloc` 内存基准。

详细架构约束与数据契约参见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP 接口与持久化账本

服务内置 `http.server.ThreadingHTTPServer` 与 SQLite WAL 账本，提供以下接口：

- `GET /healthz`：服务探活与当前激活制麦规则版本状态。
- `GET /routes`：返回全部可用路由与方法说明。
- `POST /malting/batches/align`：提交发芽箱微批记录，支持幂等键（`idempotency_key`）与乐观锁修订号（`expected_revision`），冲突返回 `409 Conflict`。
- `GET /malting/checkpoints`：按规则版本查询历史检查点权重、摘要哈希与残差审计记录。
- `POST /malting/shards/retract`：按分片标识撤回已入账的异常或迟到发芽箱批次，基于剩余有效分片重放计算回滚后的精确权重。
- `POST /malting/rules/publish`：发布新制麦工艺规则版本，触发累积态隔离与新版本基准切换。

## 可选容器化运行

如需在独立容器中以生产形态运行本服务（宿主端口 `18545` 映射容器 `8080`，SQLite 数据挂载至持久化卷），可执行：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18545/healthz
docker compose down
```
