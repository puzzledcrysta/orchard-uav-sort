# orchard_uav_sort 系统设计

## 1. 分层架构与依赖拓扑

`src/orchard_uav_sort/` 下 8 个业务子包按单向有向无环图（DAG）分层，跨子包调用仅允许经过各子包的 `__init__`、`contracts` 与 `service` 公共接口：

```text
Layer 0: plot_intake          fleet_ckpt
              |   \             /   |
Layer 1:      |    drift_veto  /    |
              |        |      /     |
              +---> slope_norm      |
              |      /   |          |
Layer 2:      +-> canopy_agg        |
                     |              |
Layer 3:         sortie_rank <------+
                     |
Layer 4:     sortie_schedule  zone_audit
                     |              |
Layer 5:         uav_replay <-------+
```

`sortie_schedule` 位于 `sortie_rank` 与 `fleet_ckpt` 之下游、`zone_audit` 之间：它把只读的 `RankedSortieZone` 序列细化为带药箱/续航约束的架次清单，并复用 `fleet_ckpt` 的班次额度账本完成原子确认。它不触碰 `canopy_agg` / `slope_norm` 的精确归约路径，因此五路径位级等价契约保持不变。

入口编排层（`cli.py` 与 `http_api.py`）组合上述子包对外提供命令行子命令与 JSON HTTP 接口，所有运行时均依赖 Python 3.11 标准库（`sqlite3`、`decimal`、`http.server`、`hashlib`、`tracemalloc`、`argparse` 等）。

## 2. 精确归约与批不变实现

浮点加法不满足结合律，微批切分、乱序到达和分片归约会导致低位舍入误差并经由梯度裁剪与排序阈值放大。系统在 `canopy_agg` 与 `slope_norm` 中采用以下机制消除顺序相关性：

1. **规范键排序与高精度量化**：每个有效候选地块按 `(mission_query_id, plot_code)` 规范排序后，将特征值与面积权重转换为固定量化精度的 `Decimal` 表示，再按统一上下文完成累加与两遍平移中心化统计。
2. **分片中间量可结合合并**：山脊分片归约阶段仅输出带规范键集合的精确累加和（`sum_w`、`sum_wx`、`sum_w_dx2` 及逐特征梯度分子），跨分片合并与整批直接归约满足数学恒等。
3. **后归约单次裁剪**：排序损失梯度在全部有效微批合并完毕后统一做 L2 范数裁剪与步长衰减更新，避免因微批粒度不同而触发不一致的局部截断。

## 3. 事务隔离与审计对账

- `fleet_ckpt` 启用 `PRAGMA journal_mode=WAL` 与 `BEGIN IMMEDIATE` 事务，确保版本递增、幂等键判重与回滚切换具备串行化隔离语义。
- `zone_audit` 在提交前基于待落盘的排序输出计算规范 SHA-256 对账摘要，并在提交后以持久化状态重算复核；同时检测各山脊分片间的漂移幅度，超阈值或摘要不一致时将架次任务标记为 `HOLD`。
- `uav_replay` 提供确定性五路径模糊验证、并发回滚脏写重放测试与 `tracemalloc` 峰值内存压测，用于回归校验线性内存占用与状态一致性。

## 4. 架次编排与班次额度

- `sortie_schedule.SortieScheduleService` 是纯函数式规划器：输入 `RankedSortieZone` 与 `PlotCandidate`，按全局优先级键 `(-final_priority, plot_code, mission_query_id)` 归并，采用首次适配（first-fit）确定性打包，输出不可拆分的 `PlannedSortie`、被拒地块及裁定原因、`schedule_digest`。批次边界与到达顺序只影响输入切片，不影响归并后的决策。
- 截止裁定：`now_ts` 给定时，窗口在下班次前关闭的地块按 `deadline_ts` 提前、叠加 `sortie_count`/单架次能力检查；不可恢复的地块保留在 `deadline_at_risk_plot_codes` 以便调度在窗口关闭前裁定仍可接的地块。
- `fleet_ckpt` 新增 `shift_quota_ledger` 与 `sortie_bookings`：`confirm_sortie_bookings` 在单个 `BEGIN IMMEDIATE` 事务内按确定性顺序准入，跨连接争用时以退避重试 `BEGIN`，保证两队并发确认合计不超班次额度；`cancel_sortie_booking` 以补偿方式释放额度，回滚权重不影响 `ACTIVE` 架次。
- 压测：`run_schedule_benchmark` 对比“纯排序基线”与“排序 + 规划 + 确认”两条路径的耗时与 `tracemalloc` 峰值内存，硬性要求均 `<= 2x` 且排序摘要不变。

## 5. 后续阶段演进扩展点

系统在核心契约中预留了三个低耦合的二期演进接缝：

1. **多机型药箱载荷约束接缝**：`sortie_schedule` 已将 `RankPolicy` 的 Top-K 输出升级为带多无人机容量分配的架次编排器；后续可扩展为异构机队（不同药箱/续航）并引入路径级 TSP 优化，无需改动 `canopy_agg` 精确归约契约。
2. **动态微气象时序流接缝**：`drift_veto.contracts.WindSafetyPolicy` 与 `plot_intake.contracts.IntakeWindow` 已将风速判据与时间窗截断解耦，后续可接入实时气象站滑动窗口阵风预测序列与湿度蒸发漂移联合模型，无需重写持久化与审计层。
3. **分布式远端权重仓接缝**：`fleet_ckpt.service.FleetCheckpointStore` 将版本读写、CAS 提交、回滚与班次额度账本封装为清晰的服务方法，二期可平滑替换为远端关系型或分布式 Raft 元数据存储实现，同时保留本地 SQLite WAL 作为边缘机巢离线降级缓存。
