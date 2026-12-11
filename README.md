> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# orchard_uav_sort — 丘陵果园植保飞防作业区排序微批分片聚合与批不变服务

面向丘陵山地果园植保无人机编队的作业区优先级排序与架次调度数值引擎。系统以纯 Python 3.11 标准库实现，保障单地块、微批、全园整批、乱序到达与山脊分片并行归约五种执行路径在数值上严格等价。

## 本地快速运行与验证

运行全量单元测试与核心 CLI 演示命令（零第三方依赖）：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
PYTHONPATH=src python3 -m orchard_uav_sort.cli demo
PYTHONPATH=src python3 -m orchard_uav_sort.cli bench --items 600 --batches 30
PYTHONPATH=src python3 -m orchard_uav_sort.cli schedule --items 60 --batches 6
PYTHONPATH=src python3 -m orchard_uav_sort.cli schedule-bench --items 600 --batches 30
PYTHONPATH=src python3 -m orchard_uav_sort.cli fault-replay
```

启动本地 HTTP 服务（默认监听 `127.0.0.1:18494`）：

```bash
PYTHONPATH=src python3 -m orchard_uav_sort.cli serve --host 127.0.0.1 --port 18494
```

## 核心架构与子包职责

代码位于 `src/orchard_uav_sort/`，按严格有向无环依赖划分为 9 个独立子包：

| 子包 | 职责 |
| :--- | :--- |
| `plot_intake` | 果园地块候选微批切片、缓冲区占位掩码标记与调度时间窗截断过滤 |
| `slope_norm` | 坡度/冠层密度/病虫害压力/阵风风速平移不变标准化、风速计掉线哨兵隔离与零方差保护 |
| `canopy_agg` | 多山脊候选特征与排序梯度规范键排序定长精度归约，保证五路径数值等价 |
| `sortie_rank` | 排序梯度聚合、全局范数裁剪、步长衰减更新与确定性平分决胜 Top-K 作业区排序 |
| `sortie_schedule` | 药箱/续航约束下的不可拆分架次打包、班次共享额度裁定、截止窗口裁决与整园/乱序分批不变性 |
| `drift_veto` | 强阵风药液漂移异常地块检测、平滑降权/隔离与飞行安全阈值裁决 |
| `fleet_ckpt` | SQLite WAL 权重版本锁定、乐观锁 CAS、幂等提交日志、班次额度账本、架次预约日志与回滚隔离 |
| `zone_audit` | 提交前后优先级分值对账摘要、跨山脊漂移遥测与异常架次任务暂挂 |
| `uav_replay` | 五路径批不变回归模糊器、并发版本回滚脏状态重放与线性有界内存压测 |

## HTTP API 路由

| 方法 | 路径 | 说明 |
| :--- | :--- | :--- |
| `GET` | `/healthz` | 服务存活与当前激活权重版本探测 |
| `GET` | `/routes` | 已注册 HTTP 路由清单 |
| `POST` | `/api/orchard/sort` | 执行微批排序、权重更新、对账审计与可选持久化提交 |
| `POST` | `/api/orchard/schedule` | 药箱/续航约束架次排期与可选班次额度原子确认（两队并发不超额） |
| `GET` | `/api/orchard/shift` | 查询班次额度账本与已确认架次预约（回滚后仍可对账） |
| `GET` | `/api/orchard/versions` | 查询权重版本历史与最新检查点 |
| `POST` | `/api/orchard/rollback` | 回滚激活权重至指定历史版本并校验隔离状态 |
| `GET` | `/api/orchard/audit` | 获取近期提交对账记录与风速否决地块清单 |

## 文档说明

- [需求与数值规约](docs/SPEC.md)：输入字段、数值不变量、异常边界与数据表结构。
- [系统设计](docs/DESIGN.md)：有向无环依赖分层、精确归约模型与后续演进扩展点。

## 可选容器化运行

如需在隔离容器内启动服务（监听宿主机 `18494` 端口）：

```bash
docker compose up -d --build
```
