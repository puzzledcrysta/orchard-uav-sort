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

## 3. SQLite WAL 持久化模型

持久化层使用 SQLite `WAL` 模式并包含四张表：

- `fleet_weight_versions`：版本化权重向量、学习率步长、父版本号与激活标记。
- `sortie_checkpoints`：批次检查点摘要、特征统计快照与关联权重版本。
- `mission_commit_log`：幂等提交键（`idempotency_key`）、任务编号、预期版本、新版本、对账摘要与状态。
- `vetoed_plots`：因强阵风漂移或传感器失效被否决隔离的地块及裁决原因。

并发写入遵循乐观锁版本号校验（`expected_version`）；重复提交相同 `idempotency_key` 返回历史结果而不重复步进权重；回滚操作原子切换激活版本并拒绝基于过期版本的后续写入。
