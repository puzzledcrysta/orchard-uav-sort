# orchard_uav_sort 业务与数值规约

## 1. 业务实体与输入契约

单条丘陵果园植保飞防作业区候选记录（`PlotCandidate`）包含以下字段：

| 字段 | 类型 | 单位 / 含义 | 约束 |
| :--- | :--- | :--- | :--- |
| `mission_query_id` | `str` | 调度任务查询标识 | 非空 |
| `plot_code` | `str` | 山地地块编号（如 `RIDGE-A-04`） | 同一查询内唯一 |
| `ridge_sector` | `str` | 所属山脊分片区（如 `north_ridge`） | 非空，默认 `default_ridge` |
| `slope_deg` | `float` | 坡度角（度） | 有限浮点数；异常哨兵需隔离 |
| `canopy_density_idx` | `float` | 冠层郁闭度指数 | `[0.0, 1.0]` 典型值 |
| `pest_pressure_idx` | `float` | 病虫害发生压力指数 | 非负浮点值 |
| `wind_gust_ms` | `float` | 瞬时阵风风速（m/s） | `< -50` 或非有限值视作传感器掉线哨兵 |
| `ferry_distance_m` | `float` | 起降坪至作业区往返航程（m） | 允许带超大海拔/基准偏置（如 `+1e9`） |
| `humidity_pct` | `float` | 环境相对湿度（%） | `[0.0, 100.0]` |
| `priority_score` | `float` | 人工标注或历史先验优先级分值 | 监督排序目标值 |
| `acreage_weight` | `float` | 地块有效作业面积权重（亩） | `<= 0` 或缓冲区标记时不参与统计 |
| `is_buffer_pad` | `bool` | 是否为对齐填充或禁喷缓冲隔离槽 | `True` 时严格零贡献 |
| `dispatch_ts` | `int` | 计划调度窗口时间戳（秒） | 大于 `cutoff_ts` 的未来记录严禁进入当期计算 |
| `deadline_ts` | `int \| None` | 防治作业窗口关闭时间戳（秒） | 可选；用于架次截止裁定 |
| `spray_volume_l` | `float \| None` | 该地块单次喷施药液量（升） | 可选；缺省按面积权重 × 亩均用量推导 |
| `flight_duration_min` | `float \| None` | 该地块单次飞行时长（分钟） | 可选；缺省按面积 + 往返航程 + 起降开销推导 |

## 2. 核心数值不变量

1. **五路径等价**：同一批地块在以下五种执行形态下，归一化特征统计、聚合排序梯度、更新后权重向量及 Top-K 排序序列必须按位一致：
   - 单地块微批（`batch_size = 1`）
   - 常规微批（`batch_size = 3` 或 `4`）
   - 全园整批（`batch_size = N`）
   - 乱序到达（任意排列输入）
   - 按 `ridge_sector` 分片并行归约后合并
2. **缓冲占位精确零贡献**：`is_buffer_pad=True` 或 `acreage_weight <= 0.0` 的地块在均值、方差、权重分母、梯度累积与 Top-K 候选集合中贡献精确为 `0`。
3. **未来调度窗截断**：所有 `dispatch_ts > cutoff_ts` 的记录在摄取阶段即被剔除，不得污染当期特征统计量或权重更新。
4. **大偏置平移不变与零方差保护**：特征平移任意大常偏置（如 `ferry_distance_m + 1e9`）后标准化中心化结果保持稳定；常数特征零方差时通过最小标准差下限保护，不产生 `NaN`/`Inf`；风速计掉线哨兵（`<= -50.0` 或非有限值）在统计和打分前被识别并按安全回退处理。
5. **强风漂移否决与降权**：当阵风超过飞行安全上限（默认 `8.5 m/s`）时强制否决隔离并记入 `vetoed_plots`；处于预警区间（`[5.5, 8.5] m/s`）时按确定性线性系数平滑降权。
6. **全局范数裁剪与平分决胜**：梯度 L2 范数裁剪仅在全量精确归约完成后执行一次，配合步长衰减更新权重；优先级分值相同时严格按 `(-final_priority, plot_code, mission_query_id)` 排序。

## 2A. 架次容量约束与班次额度

1. **地块不可拆分**：每个地块的药液量与飞行时长按 `SortieCapacityPolicy` 推导（或取显式 `spray_volume_l` / `flight_duration_min`）。单个地块需求超过药箱/续航时直接裁定 `exceeds_single_sortie_capacity`，绝不拆分到两架次。
2. **单架次不超物理上限**：每个 `PlannedSortie` 合计药液量 `<= tank_capacity_l`、合计时长 `<= endurance_min`（定点 tick 累加，避免浮点越界）。
3. **班次共享额度**：同一班次内的总用药量与总飞行时长受 `volume_quota_l` / `duration_quota_min` 约束，默认等于 `药箱 × 最大架次数` 与 `续航 × 最大架次数`。两队各自确认时，`fleet_ckpt.confirm_sortie_bookings` 在 `BEGIN IMMEDIATE` 事务内按 `(-priority, sortie_id, booking_key)` 确定性顺序准入，**合计永不超额**；重复确认同一幂等键不重复占用额度。
4. **截止裁定**：`now_ts` 已知时，防治窗口在下班次前关闭的地块优先排入当班；窗口已过（含 `deadline_guard_s` 保护）或需求超出单架次能力的地块裁定为 `deadline_missed_no_next_shift` 并列入 `deadline_at_risk_plot_codes`，供调度在窗口关闭前人工裁定。
5. **整园与乱序分批等价**：对同一已排序地块流，整园一次排期与任意乱序微批切分后的 `accepted_plot_codes` 与 `schedule_digest` 完全一致（`schedule_digest` 仅依赖优先级键与确定性打包，不依赖批次边界）。
6. **回滚不影响已确认架次**：权重版本回滚仅将衍生 checkpoint 标记 `ROLLED_BACK`，`sortie_bookings` 中 `ACTIVE` 的架次与其占用的班次额度保持有效，对账可按 `shift_id` 查回原结果。

## 3. SQLite WAL 持久化模型

持久化层使用 SQLite `WAL` 模式并包含六张表：

- `fleet_weight_versions`：版本化权重向量、学习率步长、父版本号与激活标记。
- `sortie_checkpoints`：批次检查点摘要、特征统计快照与关联权重版本。
- `mission_commit_log`：幂等提交键（`idempotency_key`）、任务编号、预期版本、新版本、对账摘要与状态。
- `vetoed_plots`：因强阵风漂移或传感器失效被否决隔离的地块及裁决原因。
- `shift_quota_ledger`：按班次聚合的总额度、已占用药液量与飞行时长、已确认架次数。
- `sortie_bookings`：逐架次幂等预约日志（班次、队伍、地块清单、药液/时长、状态、回滚时间）。

并发写入遵循乐观锁版本号校验（`expected_version`）；重复提交相同 `idempotency_key` 返回历史结果而不重复步进权重；回滚操作原子切换激活版本并拒绝基于过期版本的后续写入。架次预约通过 `confirm_sortie_bookings` 在单事务内串行准入，班次合计药液/时长永不超额。
