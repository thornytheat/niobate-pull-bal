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

## 5. HTTP API 契约

| 方法与路径 | 请求体关键字段 | 响应状态与关键字段 |
| --- | --- | --- |
| `GET /healthz` | 无 | `200`: `status`, `active_recipe`, `occ_version` |
| `GET /routes` | 无 | `200`: `routes` 列表 |
| `POST /niobate/ingest-align` | `commit_key`, `shard_id`, `expected_occ_version`, `recipe_version`, `frames[]`, 可选 `window_start_ms`, `window_end_ms`, `chunk_size` | `200`: `commit_key`, `replayed`, `occ_version`, `reduction_digest`, `weights`, `reconciliation`; 版本冲突 `409`, 工艺代次不匹配 `422` |
| `GET /niobate/journal` | 无 | `200`: `checkpoint`, `active_rule`, `commits`, `shards` |
| `POST /niobate/retract-shard` | `shard_id`, `reason` | `200`: `shard_id`, `retracted`, `occ_version`, `weights`; 未找到 `404` |
| `POST /niobate/publish-rule` | `recipe_version`, `l2_lambda`, `learning_rate`, `max_grad_norm` | `200`: `recipe_version`, `occ_version`, `accumulator_reset` |

## 6. CLI 命令契约

```text
python3 -m niobate_pull_bal demo
python3 -m niobate_pull_bal bench --boules <N> --chunk <C>
python3 -m niobate_pull_bal fault-replay
python3 -m niobate_pull_bal serve --host <H> --port <P> --db <PATH>
```

`bench` 输出标准 JSON，包含 `boules`, `chunk_size`, `elapsed_ms`, `throughput_frames_per_sec`, `p95_ms`, `peak_kb` 及 `five_state_verified` 字段。

## 7. 二期契约扩展预留

- `FurnaceFrame` 支持在二期扩展 `rf_coil_kw` 与 `optical_diameter_mm` 可选通道，旧版配置读取时自动保持五通道向后兼容。
- `CrucibleReductionState` 序列化格式内置 `schema_version` 字段，便于跨厂区聚合服务直接合并远程分片摘要。
