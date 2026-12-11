> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 铌酸锂提拉晶体生长固液界面微批分片聚合与重排等价引擎（niobate_pull_bal）

面向铌酸锂（LiNbO3）提拉法（Czochralski）单晶生长温场监测与工艺参数辨识的纯 Python 3.11 标准库工程。系统针对多长晶炉坩埚热偶梯度、称重拉速与弯月面液位采样分片，输出籽晶拉速与固液界面凸度归约参数及五态重排对账单，确保单条流式、微批切分、整批合并、随机乱序与多炉分片五种执行路径在数值上严格等价。

## 本机一键测试与 CLI 探测

本项目仅依赖 Python 3.11 标准库，无需安装任何第三方包即可直接运行全量单元测试与命令行验证：

```bash
# 运行标准库全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 如本地已安装 pytest，也可直接执行
PYTHONPATH=src pytest -q

# 运行端到端固液界面聚合与五态等价演示
PYTHONPATH=src python3 -m niobate_pull_bal demo

# 运行吞吐、P95 延迟与内存峰值基准测试
PYTHONPATH=src python3 -m niobate_pull_bal bench --boules 600 --chunk 48

# 运行迟到分片撤回、换版隔离与离群降权故障回放
PYTHONPATH=src python3 -m niobate_pull_bal fault-replay

# 运行热场基准裁定回放（分批/整批等价、单炉异常保持、老化采纳、回滚恢复）
PYTHONPATH=src python3 -m niobate_pull_bal baseline-replay

# 启动本机 HTTP API 服务
PYTHONPATH=src python3 -m niobate_pull_bal serve --host 127.0.0.1 --port 18542 --db /tmp/niobate_journal.sqlite3
```

## 架构与模块划分

代码采用 `src/niobate_pull_bal/` 布局，按职责拆分为八个物理独立子包（单向无环依赖，跨包交互仅经由公开 `contracts` 或 `service`）：

| 子包目录 | 职责概要 |
| --- | --- |
| `boule_feed` | 长晶坩埚热偶/称重传感分片接入、半开生长阶段时间窗裁剪、填充槽掩码隔离、去重与规范键微批切分 |
| `melt_zscore` | 版本化温场五通道缩放、缺失哨兵隔离、极端尺度（`1e120`/`1e-120`）安全缩放与零方差通道保护 |
| `crucible_sum` | 多长晶炉分片确定性归约：规范键排序、定点 `10^15` 整数累加器与锚点平移并行轴方差归约 |
| `thermal_baseline` | 系统裁定热场基准：归约证据推导缩放剖面、炉级法定人数+连续持久度漂移裁决、按配方代次持久化与回滚恢复 |
| `meniscus_veto` | 坩埚液面振荡与热偶漂移离群分片降权/熔断拦截，以及肩部过渡高梯度长尾工况权重保护 |
| `pull_update` | 工艺代次锁定的籽晶拉速与界面凸度加权岭回归微批梯度累积、换版清零隔离与同步 L2 梯度裁剪 |
| `crystal_journal` | SQLite WAL 持久化日志、工艺规则代次表、热场基准代次表、批装配暂存表、检查点快照、幂等提交防重、乐观锁并发校验与迟到炉次撤回回滚 |
| `facet_verify` | 批前/批后界面凸度残差对账、五态重排逐项对拍验证与 O(N) 吞吐/P95/内存峰值基准 |

顶层编排与接口模块位于 `src/niobate_pull_bal/`：`pipeline.py`（端到端流水线协调）、`http_api.py`（标准库多线程 HTTP API）、`cli.py`（命令行入口）和 `__main__.py`。

## HTTP 接口清单

服务默认在容器内监听 `8080` 端口（宿主机映射 `18542`）：

- `GET /healthz`：存活探针与当前活跃工艺版本、检查点序号查询
- `GET /routes`：返回全部注册路由清单
- `POST /niobate/ingest-align`：接入多炉热偶分片，执行掩码清洗、系统裁定基准缩放、离群裁决、确定性归约、岭回归步进与重排对账，并按幂等键与乐观锁写入日志；携带 `batch_id` 时进入逻辑批装配（分片暂存），`finalize_batch=true` 时定稿并输出批对账单
- `GET /niobate/journal`：查询当前检查点快照、活跃工艺规则、已提交分片历史与活跃热场基准
- `GET /niobate/baseline`：查询系统裁定的热场基准代次、通道统计与裁定事件（对账单）
- `POST /niobate/retract-shard`：对指定迟到或异常炉次分片执行原子撤回与权重回滚（含已定稿批成员分片的校正重算）
- `POST /niobate/publish-rule`：发布新工艺规则代次并触发状态换版隔离；回滚到旧配方时自动恢复其已裁定的热场基准

## 配置与文档

- 工艺参数默认配置：`config/cz_recipe.json`
- 热场物理安全包络：`config/thermal_envelope.json`
- 架构与数值设计文档：`docs/DESIGN.md`
- 数据契约与接口规范：`docs/SPEC.md`

## 可选容器部署

如需通过容器启动隔离 HTTP 服务（仅单容器，无外部数据库依赖），可在项目根目录执行：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18542/healthz
```
