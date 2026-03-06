# RCRL 修改记录

## 2026-01-28

### 1. 修复 lattice_planner 为空导致的崩溃

**问题**：`run_rcrl_carla.py` 直接使用 `self.planner.lattice_planner`，未初始化时为 `None`，导致 `AttributeError`。

**修复**：
- 在 `run_episode()` 中检测 `lattice_planner` 是否为空，若为空则初始化：
  ```python
  if self.planner.lattice_planner is None:
      from c2o_drive.utils.lattice_planner import LatticePlanner
      self.planner.lattice_planner = LatticePlanner(
          lateral_offsets=self.planner.config.lattice.lateral_offsets,
          speed_variations=self.planner.config.lattice.target_speeds,
      )
  ```

**文件**：`examples/run_rcrl_carla.py`

---

### 2. 修复 state features 提取方式错误

**问题**：`run_rcrl_carla.py` 中调用了不存在的 `_extract_state_features()` 方法。

**修复**：
- 使用 `RCRLPlanner` 内部的 `state_encoder.encode()` 生成特征，并转为 Tensor：
  ```python
  state_features = self.planner.state_encoder.encode(state, reference_path)
  state_features = torch.tensor(state_features, dtype=torch.float32, device=self.planner.device)
  ```

**文件**：`examples/run_rcrl_carla.py`

---

### 3. 修复约束模式工厂函数传参导致的类型错误

**问题**：`create_soft_constraint_planner()` / `create_hard_constraint_planner()` 的第一个参数是 `horizon`，但脚本传入了 `config` 对象，导致 `horizon` 变成 `RCRLPlannerConfig`，进而触发 `TypeError`。

**修复**：
- 不再调用工厂函数，直接用已配置好的 `config` 创建 `RCRLPlanner`。

**文件**：`examples/run_rcrl_carla.py`

---

### 4. 修复RCRL动作选择的输入维度错误

**问题**：`q_network` 期望 batch 维度，但脚本传入了一维特征，导致 `IndexError`。

**修复**：
- 在前向时增加 batch 维度，并按 dim=1 取 argmax：
  ```python
  state_features = torch.tensor(...).unsqueeze(0)
  action_idx = torch.argmax(q_values, dim=1).item()
  ```

**文件**：`examples/run_rcrl_carla.py`

---

### 5. RCRL 状态特征与 PPO 对齐

**问题**：RCRL 的特征编码与 PPO/其他算法不一致。

**修复**：
- 将 `StateEncoder` 改为 PPO 同款手工特征（归一化位置/速度、heading、goal 相对位移、最近 N 个 agent 相对位移与 heading），并按 `state_dim` padding。

**文件**：`src/c2o_drive/algorithms/rcrl/state_encoder.py`

---

### 6. 追加“直行超低速”单条轨迹（action_dim=16）

**需求**：保持原有 15 条轨迹不变，仅增加一条 `(lateral=0, speed=0.2)`。

**修复**：
- `LatticePlannerConfig` 增加 `extra_low_speed`，`num_trajectories` 自动 +1。
- RCRL 生成轨迹时传入 `extra_low_speed`，并同步 `get_n_actions()`。

**文件**：
- `src/c2o_drive/algorithms/rcrl/config.py`
- `src/c2o_drive/algorithms/rcrl/planner.py`

---

### 7. 训练曲线图补充 80%/90% 收敛统计

**需求**：图里显示达到 80%/90% 需要的步数，以及达到前的碰撞/near-miss 次数。

**修复**：
- `MetricsCollector` 计算 steps_to_80/90 与事件统计
- RCRL 训练曲线图展示这些指标

**文件**：
- `src/c2o_drive/utils/metrics_collector.py`
- `examples/run_rcrl_carla.py`

---

### 8. 启动日志打印 extra_low_speed

**需求**：确认第16个动作是否生效。

**修复**：
- 启动配置和 planner 创建后打印 `extra_low_speed`

**文件**：
- `examples/run_rcrl_carla.py`

---

### 9. 80%/90% 判定窗口改为 30

**需求**：原窗口 100 过大，改为 30。

**修复**：
- `get_episodes_to_threshold` / `get_steps_to_threshold` / `get_events_before_threshold` 默认窗口改为 30

**文件**：
- `src/c2o_drive/utils/metrics_collector.py`

---

### 10. 80%/90% 需连续 5 个窗口达标

**需求**：避免第 1 集就被判定达标。

**修复**：
- 判定必须连续 5 个滑动窗口达标，且至少从第 30 集开始

**文件**：
- `src/c2o_drive/utils/metrics_collector.py`

---

### 11. RCRL 选动作调试打印

**需求**：定位“一直选同一个动作”的原因。

**修复**：
- 在 `select_action` 打印 epsilon、safe_count、selected_action

**文件**：
- `src/c2o_drive/algorithms/rcrl/planner.py`

---

### 12. RCRL 筛选风险调试打印

**需求**：打印每次筛选的风险信息，判断是否选错轨迹。

**修复**：
- 新增 `ConstraintEnforcer.compute_risks()`，打印选中轨迹 risk、top风险轨迹、safe_indices 示例

**文件**：
- `src/c2o_drive/algorithms/rcrl/constraints.py`
- `src/c2o_drive/algorithms/rcrl/planner.py`

---

### 13. 启动时打印代码路径

**需求**：确认运行的是当前仓库版本。

**修复**：
- 启动时打印 `c2o_drive`、`rcrl.planner`、`carla.simulator` 的 `__file__`

**文件**：
- `examples/run_rcrl_carla.py`

---

### 14. RCRL select_action 入口调试

**需求**：确认是否进入 `select_action()`。

**修复**：
- 在 `select_action()` 入口打印 `[RCRL] select_action called`

**文件**：
- `src/c2o_drive/algorithms/rcrl/planner.py`

---

### 15. RCRL 训练脚本接入安全筛选与风险打印

**问题**：`run_rcrl_carla.py` 直接 `argmax(q)`，未走安全筛选与风险打印，且未同步 `_last_action_idx`。

**修复**：
- 在 `run_episode()` 中计算可达集、应用 hard/soft 约束再选动作
- 打印筛选统计（eps/safe/risk/top_risk）
- 同步 `planner._last_action_idx`

**文件**：
- `examples/run_rcrl_carla.py`

---

### 16. LatticePlanner 初始化补齐轨迹数量与超低速

**问题**：训练脚本里候选轨迹只有 10 条，未包含 extra_low_speed，筛选失真。

**修复**：
- 初始化 LatticePlanner 时传入 `num_trajectories` 与 `extra_low_speed`
- 打印实际 num/extra_low_speed 到日志

**文件**：
- `examples/run_rcrl_carla.py`

---

### 17. 降低 ego 可达集扩张半径以区分风险

**需求**：风险几乎相同，缺少区分度。

**修复**：
- `ego_expand_radius` 从 1 调为 0
- 启动日志打印 `Ego expand radius`

**文件**：
- `src/c2o_drive/algorithms/rcrl/config.py`
- `examples/run_rcrl_carla.py`

---

### 18. 风险输出扩展为 top10

**需求**：只打印前三个风险不够观察。

**修复**：
- `top_risk` 输出扩展为 top10

**文件**：
- `src/c2o_drive/algorithms/rcrl/planner.py`

---

### 19. 风险统计输出增强

**需求**：确认是否只有前三个，且风险值几乎相同。

**修复**：
- 输出 topK 数量、unique 风险数量、min/max，risk 精度提升到 6 位

**文件**：
- `src/c2o_drive/algorithms/rcrl/planner.py`

---

### 20. 可达集网格更细 + 启动打印

**需求**：风险区分度仍偏低。

**修复**：
- `grid_cell_size` 从 0.5 调为 0.25
- 启动日志打印 `Grid cell size`

**文件**：
- `src/c2o_drive/algorithms/rcrl/config.py`
- `examples/run_rcrl_carla.py`

---

### 21. 训练脚本风险打印改为 top10 + 统计

**问题**：run_rcrl_carla.py 仍使用 top3 打印格式。

**修复**：
- top10 + unique/min/max 风险统计

**文件**：
- `examples/run_rcrl_carla.py`

---

### 22. 打印轨迹与环境车可达集

**需求**：打印轨迹点坐标和环境车可达集，定位筛选问题。

**修复**：
- 打印前10条轨迹的前10个点
- 打印每个agent前5个timestep的可达集

**文件**：
- `examples/run_rcrl_carla.py`

---

### 23. 打印 ego 可达集与重叠统计

**需求**：验证风险是否有区分度，并定位重叠来源。

**修复**：
- 打印前3条轨迹的 ego 可达集（前5步）及 size
- 打印前3条轨迹与 agent 可达集的重叠数量（前5步）

**文件**：
- `examples/run_rcrl_carla.py`

- 2026-02-03: RCRL reachability grid_cell_size set to 0.1 (finer grid for more risk discrimination).

- 2026-02-03: RCRL reachability grid_cell_size set to 0.05 (further finer grid).

- 2026-02-03: RCRL soft_penalty_weight set to 1e5 to amplify risk penalties.

- 2026-02-03: RCRL run output trimmed to only keep risk summary (reachability coordinate dumps disabled).

- 2026-02-03: RCRL risk summary now includes penalty=risk*soft_penalty_weight.

- 2026-02-03: RCRL run switched to episode-level update (single transition with total reward) to align with Rainbow DQN.

- 2026-02-03: RCRL min_buffer_size lowered to 100 to start updates earlier.

- 2026-02-03: Added RCRL eval mode (--eval) for deterministic actions and no training updates.

- 2026-02-03: RCRL run supports --load checkpoint; added reward_breakdown.txt and episode_summary.csv logs (aligned with PPO/Rainbow).

- 2026-02-03: Added CARLA reachability visualization (--draw-reachability) drawing all timesteps for selected ego and nearest agent; configurable life time.

- 2026-02-03: Added offline reachability plots (--save-reachability) showing all 16 ego trajectories and all agent reachable sets; saved under outputs/.../reachability/.

- 2026-02-03: Removed CARLA in-world reachability drawing options to avoid runtime errors; keep offline plot only.

- 2026-02-03: Guarded reachability plot against invalid cell indices before converting to world coords.

- 2026-02-03: Fixed reachability plot invalid 'continue' by guarding selected-trajectory highlight block.

- 2026-02-03: Reachability plot now labels each trajectory with its id at centroid; removed cluttered legend.

- 2026-02-03: Reachability save now also writes 2D grid indices to episode_XXXX_cells.txt for all trajectories and agents.
