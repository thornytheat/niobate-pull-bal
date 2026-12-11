# 数据契约与接口规范（SPEC）

## 1. 业务实体与通道定义

### 1.1 原始传感帧 (`FurnaceFrame`)

每条长晶炉热场采样帧包含以下核心字段：

| 字段名 | 类型 | 单位 / 约束 | 说明 |
| --- | --- | --- | --- |
| `furnace_id` | `str` | 非空标识 | 长晶炉编号（如 `CZ-01`） |
| `boule_lot` | `str` | 非空标识 | 晶棒批次号（如 `LN2604-A`） |
| `growth_stage` | `str` | `seeding` / `necking` / `shoulder` / `body` / `tailing` | 晶体生长阶段 |
| `sample_seq` | `int` | `>= 0` | 炉内单调采样序号 |
| `ts_ms` | `int` | `>= 0` | 采样毫秒时间戳 |
| `melt_temp_c` | `float \| None` | `°C` | 熔体主控热偶温度 |
| `radial_grad_k_cm` | `float \| None` | `K/cm` | 固液界面径向温度梯度 |
| `axial_grad_k_cm` | `float \| None` | `K/cm` | 固液界面轴向温度梯度 |
| `crucible_rpm` | `float \| None` | `rpm` | 坩埚旋转速率 |
| `pull_mm_hr` | `float \| None` | `mm/h` | 籽晶提拉速度 |
| `meniscus_mm` | `float \| None` | `mm` | 弯月面液位高度 |
| `meniscus_osc_mm` | `float` | `>= 0.0` | 弯月面瞬时振荡峰峰值 |
| `target_pull_delta` | `float` | `mm/h` | 目标拉速修正量标签 |
| `target_convexity_mm` | `float` | `mm` | 固液界面凸度观测标签 |
| `slot_mask` | `int` | `0` 或 `1` | 微批有效槽位掩码（`0` 为补齐空槽） |
| `is_pad` | `bool` | 默认 `False` | 显式填充标记 |
| `recipe_version` | `str` | 默认跟随配置 | 采样所属工艺规则代次 |

### 1.2 规范排序键

所有分片归一化及重排对账均使用五元组规范键：
`(furnace_id, boule_lot, growth_stage, sample_seq, ts_ms)`。

去重键为三元组：`(furnace_id, boule_lot, sample_seq)`，同键保留时间戳更晚或首次规范条目（按规范键有序确定性选取）。

### 1.3 阶段时间窗规则

生长阶段时间窗为半开区间 `[window_start_ms, window_end_ms)`：
- `ts_ms == window_start_ms`：计入当前窗口。
- `ts_ms == window_end_ms`：排除出当前窗口，归属相邻下一窗口。

## 2. 数值稳定与缩放契约

- **缺失哨兵集合**：默认 `{-9999.0, -999.0, -99.99}` 以及 `None`、`NaN`、`+Inf`、`-Inf`。命中后该通道 `valid_mask[c] = 0`，不参与均值与标准差拟合，缩放输出置为 `0.0`。
- **极端尺度保护**：样本通道值位于 `1e120` 或 `1e-120` 量级时，方差估计先按最大绝对幅值进行比例缩放再求均方偏差，确保输出有限且保持相对精度。
- **零方差保护**：若某通道有效样本全部相等或标准差低于 `1e-300`，标记 `constant_channel = True`，缩放输出稳定为 `0.0`。
- **定点归约精度**：`crucible_sum` 与 `pull_update` 使用 `FIXED_SCALE = 10**15` 整数累加器，对 `1e9 + delta` 偏置序列使用锚点平移并行轴合并公式计算无偏/总体方差。

## 3. 物理安全裁决契约 (`meniscus_veto`)

| 场景 | 判定条件 | 处理动作 |
| --- | --- | --- |
| 熔体温度越界 | `melt_temp_c` 超出 `[1242.0, 1272.0]` | 硬拦截（`weight = 0.0`，`status = "vetoed"`） |
| 弯月面剧烈振荡 | `meniscus_osc_mm >= 1.15` | 硬拦截（`weight = 0.0`，`status = "vetoed"`） |
| 梯度超硬上限 | 径向 `> 85.0` 或轴向 `> 78.0` | 硬拦截（`weight = 0.0`，`status = "vetoed"`） |
| 放肩高梯度长尾 | `growth_stage == "shoulder"` 且梯度位于常规上限与肩部上限之间 | 保留工况，权重不低于 `shoulder_long_tail_floor_weight` (`0.72`) |
| 轻中度振荡/漂移 | `0.45 <= meniscus_osc_mm < 1.15` 或非放肩阶段超常规梯度 | 按衰减指数平滑降权（`status = "downweighted"`） |

## 4. 持久化与并发契约 (`crystal_journal`)

- **SQLite WAL 模式**：文件数据库自动开启 `PRAGMA journal_mode=WAL` 与 `PRAGMA busy_timeout=5000`。
- **幂等提交**：相同 `commit_key` 重复提交时直接返回首次记录（`replayed = True`），不重复叠加权重或推进 `occ_version`。
- **乐观锁**：提交请求必须携带 `expected_occ_version`，若与当前检查点版本不一致则拒绝写入并返回冲突错误（HTTP `409`）。
- **分片撤回**：`retract_shard(shard_id)` 查出该分片已提交的权重增量并执行反向抵消，标记分片为 `retracted` 且递增检查点版本号；重复撤回同一分片保持幂等。
- **热场基准表**：`thermal_baselines` 按 `(recipe_version, generation)` 持久化系统裁定的热场基准（缩放剖面 + 证据累加器），每个配方代次至多一条 `is_active = 1`；基准的播种/采纳与权重提交在同一事务内落库。
- **批装配表**：`batch_registry` 与 `batch_shards` 持久化逻辑批的分片暂存帧、定稿状态与定稿时的基准剖面/基态/增量，支持中断后续跑与定稿后单分片撤回重算。

## 4.1 热场基准裁定契约 (`thermal_baseline`)

热场基准（五通道 z-score 缩放剖面）由系统裁定，不再按单次上报重新拟合：

| 场景 | 判定条件 | 处理动作 |
| --- | --- | --- |
| 无活跃基准 | 配方代次下无任何基准 | 以本批归约证据播种 generation 1（`decision = "seed"`） |
| 单炉异常 | 某通道漂移炉数 < 法定人数（`furnace_quorum` 且占在检炉数比例 `furnace_quorum_ratio`），或方向不一致 | 基准保持不变（`decision = "reused"`），异常炉样本仍按 `meniscus_veto` 规则降权/熔断，不漏报 |
| 多炉同向漂移（未达持久度） | 法定人数确认漂移但连续批次数 < `persistence_commits` | 基准保持不变（`decision = "held"`），漂移证据并入待定累加器，连续计数 `streak + 1` |
| 保温罩老化式持续漂移 | `streak` 达到 `persistence_commits` | 由漂移窗口证据推导新一代基准并激活（`decision = "adopted"`），`streak` 清零 |
| 配方回滚 | `publish-rule` 回到已有基准的配方代次 | 恢复该配方已裁定的最高代次基准（事件 `restored`） |

- 基准推导是纯确定性的：通道均值/标准差由定点 `10^15` 锚点平移归约累加器计算，与读数分批、乱序无关。
- 漂移度量：每炉每通道均值相对活跃基准的 z 位移 `|mean_f - mean_b| / std_b >= drift_z_threshold` 记为漂移炉。
- 裁定参数见 `config/cz_recipe.json` 的 `baseline_adjudication` 节。

## 4.2 逻辑批装配契约（分批上报等价）

- 携带相同 `batch_id` 的上报视为同一逻辑批的分片：分片仅暂存（`status = "batch_pending"`），不推进 `occ_version`、不改变权重。
- 任一分片携带 `finalize_batch = true` 时触发定稿：合并全部未撤回分片（跨分片按去重键再去重）、裁定一次热场基准、执行一次同步步进、推进一次 `occ_version`，并输出五态对账单（`status = "batch_finalized"`）。
- 乱序分批与整批上报的拉速/凸度双项权重在 `1e-12` 容限内一致（定点整数累积 + 单次步进，实测为 0）。
- 同批重试（相同 `commit_key`）只生效一次；定稿重试返回已存对账单，不重复步进。
- 中断续跑：暂存分片与基准均在 WAL 日志中，进程重启后可继续补片并定稿。
- 撤回：暂存分片撤回仅标记剔除（不推进 `occ_version`）；已定稿批的成员分片撤回时，按定稿时保存的基态/超参/基准剖面重算剩余分片步进并施加校正增量；全部成员撤回后权重精确回到批前状态。

## 5. HTTP API 契约

| 方法与路径 | 请求体关键字段 | 响应状态与关键字段 |
| --- | --- | --- |
| `GET /healthz` | 无 | `200`: `status`, `active_recipe`, `occ_version` |
| `GET /routes` | 无 | `200`: `routes` 列表 |
| `POST /niobate/ingest-align` | `commit_key`, `shard_id`, `expected_occ_version`, `recipe_version`, `frames[]`, 可选 `window_start_ms`, `window_end_ms`, `chunk_size`, `batch_id`, `finalize_batch` | `200`: `commit_key`, `replayed`, `occ_version`, `reduction_digest`, `weights`, `baseline_statement`, `reconciliation`; 版本冲突 `409`, 工艺代次不匹配 `422` |
| `GET /niobate/journal` | 无 | `200`: `checkpoint`, `active_rule`, `commits`, `shards`, `active_baselines`, `recent_baseline_events` |
| `GET /niobate/baseline` | 查询参数 `recipe_version`（可选） | `200`: `active_baselines`, `baselines`, `recent_events`, `adjudication_config` |
| `POST /niobate/retract-shard` | `shard_id`, `reason` | `200`: `shard_id`, `retracted`, `occ_version`, `scope`, `weights`; 未找到 `404` |
| `POST /niobate/publish-rule` | `recipe_version`, `l2_lambda`, `learning_rate`, `max_grad_norm` | `200`: `recipe_version`, `occ_version`, `accumulator_reset`, `baseline_restored`, `active_baseline` |

## 6. CLI 命令契约

```text
python3 -m niobate_pull_bal demo
python3 -m niobate_pull_bal bench --boules <N> --chunk <C>
python3 -m niobate_pull_bal fault-replay
python3 -m niobate_pull_bal baseline-replay
python3 -m niobate_pull_bal serve --host <H> --port <P> --db <PATH>
```

`bench` 输出标准 JSON，包含 `boules`, `chunk_size`, `elapsed_ms`, `throughput_frames_per_sec`, `p95_ms`, `peak_kb` 及 `five_state_verified` 字段。`baseline-replay` 输出热场基准裁定回放对账单：分批/整批权重最大偏差、单炉异常保持（`reused`）、保温罩老化多炉持续漂移采纳（`held` → `adopted`）、配方回滚基准恢复（`baseline_restored`）与同批重试幂等（`replayed`）。

## 7. 二期契约扩展预留

- `FurnaceFrame` 支持在二期扩展 `rf_coil_kw` 与 `optical_diameter_mm` 可选通道，旧版配置读取时自动保持五通道向后兼容。
- `CrucibleReductionState` 序列化格式内置 `schema_version` 字段，便于跨厂区聚合服务直接合并远程分片摘要。
