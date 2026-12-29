# `acoustics-agent` 正演模型全集与同环境传播损失（TL）对比报告

> 所有对比结果均由隔离脚本 [run_comparison.py](run_comparison.py) 在当前源码下实测生成；原始数组与统计指标保存在 [results_data.npz](results_data.npz)、[summary.json](summary.json) 与 [metrics.csv](metrics.csv)。

---

## 一、`acoustics-agent` 所有正演模型清单

依据 [pyacoustics/models.py](../../../pyacoustics/models.py#L22-L37) 中的 `MODEL_CATALOG` 与 `MODEL_PROVIDERS`，仓库共有 **14 个正式登记模型**（含 9 个共同 2D 传播模型、1 个规范 3D 传播模型、1 个外部 3D 模型、3 个专用非水声 TL 模型），外加 [pyacoustics/solvers/](../../../pyacoustics/solvers/) 下 **6 个实验性弱形式辅助模块**。

### 1. 正式登记模型（14 个）

| 分类 | 模型名 | 物理家族 | 后端 / Provider | 共同环境 TL 对比支持情况与边界 |
| --- | --- | --- | --- | --- |
| 共同 2D 传播模型 | `bellhop` | 射线 / 高斯波束 | `native` (`PyBellhop`)、`at` (`bellhop.exe`) | 支持；高频几何近似，低频/焦散区与波动解存在差异 |
| 共同 2D 传播模型 | `kraken` | 简正波（实轴/复微扰） | `native` (`PyKraken + Field`)、`at` (`kraken.exe + field.exe`) | 支持；默认相速度搜索带 `[min(c_water), bottom.c_p]`，不含连续谱 |
| 共同 2D 传播模型 | `snap` | 简正波（复流体束缚极点） | `native` | 支持；仅束缚模态求和，不含连续/泄漏谱 |
| 共同 2D 传播模型 | `snaprd` | 分段绝热简正波 | `native` | 支持；在距离无关（RI）共同场景下与 `snap` 数值逐位一致 |
| 共同 2D 传播模型 | `prosim` | 绝热简正波 | `native` | 支持；共同 2D 入口共享 `snaprd`（`SNAPRD fallback`） |
| 共同 2D 传播模型 | `ramgeo` | 宽角 Padé 抛物方程（PE） | `native` | 支持；含近场与连续谱贡献（需足够 Padé 阶数与底部吸收缓冲） |
| 共同 2D 传播模型 | `oast` | 波数积分（FFP / Bessel） | `native` | 支持；完整谱积分（含束缚模态与连续谱），可作全波动参考锚点 |
| 共同 2D 传播模型 | `orca` | 复简正波 / 兼容谱 | `native` | 支持；共同复流体分支共享 `oast` 谱积分内核（`-conj(OAST)`，TL 完全相同） |
| 共同 2D 传播模型 | `gama` | 射线 / 本征射线混合 | `native` | 等声速场景已对齐 Fortran `kb2=40` / `cutdb=60 dB` 向量化镜像与截断；深海多层已接入 SAGA 三段慢度 `a`-轴多周期 RR/RSR/SRBR 求解器，全网格收敛 |
| 规范 3D 传播模型 | `bellhop3d` | 三维高斯波束 | `native` (`PyBellhop3D`)、`at` (`bellhop3d.exe`) | 支持 7 轴输出；需显式设置 `receiver_bearings=[0.0]` 与精细方位扇区 |
| 外部 3D 传播模型 | `field3d` | 三维简正波场合成 | 仅外部 AT (`field3d.exe`) | 无共同 `ForwardModel` 编译器（`external only`），需先独立计算模态文件 |
| 专用领域模型（非水声 TL） | `oasr` | 分层介质反射系数 | legacy 入口 | 输出反射损失（dB vs 掠射角/频率），非传播 TL |
| 专用领域模型（非水声 TL） | `popp` | 海底/海面混响 | legacy 入口 | 输出混响级（dB vs 时间），非传播 TL |
| 专用领域模型（非水声 TL） | `tpem` | 电磁抛物方程（EM PE） | legacy 入口 | 输出电磁路径损耗/杂波，非水声 TL |

### 2. 未注册的实验性弱形式数值模块（6 个）

位于 [pyacoustics/solvers/](../../../pyacoustics/solvers/) 的实验级算子（非注册 `ForwardModel` provider）：
`weak_depth`、`weak_field`、`weak_open`、`weak_contour`、`weak_condensed`、`weak_condensed_parallel`。

---

## 二、同环境参数条件（Benchmark 场景定义）

两个标准物理场景均直接取自 [pyacoustics/benchmarks/ocean.py](../../../pyacoustics/benchmarks/ocean.py)：

1. **场景 A：`pekeris100`（浅海等声速波导）**
   - 水深 `200 m`，等声速 `c = 1500 m/s`，密度 `1.0 g/cm³`，无水体吸收，真空海面。
   - 液态半无限海底：`c_p = 1800 m/s`、`c_s = 0`、`ρ = 1.8 g/cm³`、`α_p = 0.5 dB/λ`。
   - 频率 `100 Hz`，声源深 `z_s = 50 m`，接收深度 `z_r = [50, 100, 150] m`，水平距离 `0.5–20.0 km`（步长 `100 m`，共 `196` 点）。
   - `kraken` 显式放宽相速度搜索带至 `phase_speed_limits=(1500.0, 20000.0)`（原生端同步开启 `radial_transform="hankel"`）以覆盖近场高相速度泄漏谱。
   - `gama` 使用默认 `GamaRayControls()`（等声速自适应 `maximum_bounces` + `cutoff_db=60.0` dB 动态截止）在全量 `3 × 196 = 588` 格点上完成对比（耗时 `0.03 s`）。
2. **场景 B：`munk50`（深海声道波导）**
   - 水深 `4000 m`，81 层线性插值 Munk 声速剖面（声道轴 `1300 m`），相同液态海底参数。
   - 频率 `50 Hz`，声源深 `z_s = 100 m`，接收深度 `z_r = [100, 1000, 1300] m`，水平距离 `1.0–100.0 km`（步长 `500 m`，共 `199` 点）。
   - `kraken` 显式设置 `phase_speed_limits=(1490.0, 10000.0)`（原生端 `radial_transform="hankel"`）以纳入首影区陡角度海底反射泄漏模态；`bellhop` 采用精细射线控制（`beams=2001, step_m=25.0`，原生端 `beam_batch_size=200`）。
   - `gama` 在 80 层梯度剖面下自动切换至 SAGA 对齐的三段慢度 `a`-轴多周期求解器（`gama_stratified_multicycle_grid`），包含多周期 RR/RSR/SRBR 路径、焦散极值细分与 `cutoff_db=60.0 dB` 动态剪枝，覆盖全量 `3 × 199 = 597` 格点（耗时 `2.97 s`）。
   - `munk50` 差值子图以全波动模型 `OAST (native)` 为 `0 dB` 参考基线。
3. **三维模型对齐设置（`bellhop3d`）**
   - `elevation_angles=(-80°, 80°)`、`num_elevation_beams=1001`、`step_size=50 m`、`receiver_bearings=[0°]`；方位扇区取 `(-5°, 5°)` / `41` 束（`pekeris100`）与 `(-2.5°, 2.5°)` / `21` 束（`munk50`），保持相同的 `0.25°` 方位角度分辨率，从而与二维点源解收敛。

---

## 三、传播损失（TL）随距离变化对比曲线

### 1. 浅海 `pekeris100` 全模型 TL-距离曲线与误差分布

![Pekeris100 跨模型 TL 随距离变化对比](pekeris100_tl_comparison.png)

### 2. `pekeris100` 共享内核一致性与原生 vs Fortran AT 对标检查

![Pekeris100 共享内核一致性与 AT 对标](pekeris100_shared_kernels.png)

### 3. 深海 `munk50` 全模型 TL-距离曲线与误差分布

![Munk50 跨模型 TL 随距离变化对比](munk50_tl_comparison.png)

---

## 四、定量误差对比与物理差异解读

下表统计全网格上的绝对 TL 误差（单位：dB，所有通过模型 `finite_fraction = 1.0000`）：

### 1. `pekeris100`（`3 × 196 = 588` 格点）

| 模型 [Provider] | 耗时 (s) | 中位 TL (dB) | vs `kraken[at]` (Median / P95 / RMSE) | vs `oast[native]` (Median / P95 / RMSE) |
| --- | ---: | ---: | --- | --- |
| `kraken[at]` | 0.03 | 64.67 | 0.000 / 0.000 / 0.000 | 0.009 / 0.052 / 0.029 |
| `kraken[native]` | 0.59 | 64.67 | 0.001 / 0.006 / 0.005 | 0.009 / 0.054 / 0.029 |
| `snap[native]` | 0.66 | 64.74 | 0.018 / 0.538 / 0.545 | 0.001 / 0.540 / 0.544 |
| `snaprd[native]` | 0.64 | 64.74 | 0.018 / 0.538 / 0.545 | 0.001 / 0.540 / 0.544 |
| `prosim[native]` | 0.64 | 64.74 | 0.018 / 0.538 / 0.545 | 0.001 / 0.540 / 0.544 |
| `oast[native]` | 2.20 | 64.68 | 0.009 / 0.052 / 0.029 | 0.000 / 0.000 / 0.000 |
| `orca[native]` | 2.22 | 64.68 | 0.009 / 0.052 / 0.029 | 0.000 / 0.000 / 0.000 |
| `ramgeo[native]` | 1.80 | 64.69 | 0.007 / 0.042 / 0.022 | 0.010 / 0.081 / 0.042 |
| `bellhop[at]` | 0.09 | 64.64 | 0.507 / 2.956 / 1.575 | 0.518 / 2.995 / 1.597 |
| `bellhop[native]` | 3.90 | 64.61 | 0.583 / 3.704 / 1.745 | 0.596 / 3.784 / 1.767 |
| `bellhop3d[at]` | 1.13 | 65.26 | 0.695 / 3.423 / 1.813 | 0.699 / 3.485 / 1.832 |
| `bellhop3d[native]` | 29.06 | 65.30 | 0.784 / 3.622 / 1.949 | 0.777 / 3.651 / 1.967 |
| `gama[native]` | 0.03 | 64.60 | 0.584 / 3.714 / 1.729 | 0.591 / 3.766 / 1.752 |

### 2. `munk50`（`3 × 199 = 597` 格点）

| 模型 [Provider] | 耗时 (s) | 中位 TL (dB) | vs `kraken[at]` (Median / P95 / RMSE) | vs `oast[native]` (Median / P95 / RMSE) |
| --- | ---: | ---: | --- | --- |
| `kraken[at]` | 0.22 | 84.66 | 0.000 / 0.000 / 0.000 | 0.008 / 0.062 / 0.088 |
| `kraken[native]` | 2.31 | 84.68 | 0.006 / 0.037 / 0.082 | 0.005 / 0.043 / 0.046 |
| `snap[native]` | 2.18 | 84.82 | 0.691 / 8.972 / 3.876 | 0.694 / 8.959 / 3.877 |
| `snaprd[native]` | 2.20 | 84.82 | 0.691 / 8.972 / 3.876 | 0.694 / 8.959 / 3.877 |
| `prosim[native]` | 2.20 | 84.82 | 0.691 / 8.972 / 3.876 | 0.694 / 8.959 / 3.877 |
| `oast[native]` | 4.39 | 84.69 | 0.008 / 0.062 / 0.088 | 0.000 / 0.000 / 0.000 |
| `orca[native]` | 4.41 | 84.69 | 0.008 / 0.062 / 0.088 | 0.000 / 0.000 / 0.000 |
| `ramgeo[native]` | 6.41 | 84.70 | 0.010 / 0.076 / 0.086 | 0.003 / 0.024 / 0.013 |
| `bellhop[at]` | 0.85 | 83.97 | 0.981 / 7.876 / 4.006 | 0.993 / 7.855 / 4.000 |
| `bellhop[native]` | 8.55 | 83.96 | 0.972 / 7.830 / 3.956 | 0.980 / 7.872 / 3.949 |
| `bellhop3d[at]` | 10.98 | 84.80 | 1.336 / 8.192 / 3.935 | 1.341 / 8.234 / 3.928 |
| `bellhop3d[native]` | 184.78 | 84.77 | 1.350 / 8.114 / 3.949 | 1.358 / 8.161 / 3.942 |
| `gama[native]` | 2.97 | 83.94 | 0.932 / 7.872 / 3.942 | 0.935 / 7.818 / 3.935 |

### 3. 核心现象与物理解释

1. **全波动模型与宽谱简正波全距离高度收敛**：放宽 `kraken` 相速度上限（`pekeris100` 取 `20000 m/s`、`munk50` 取 `10000 m/s`）后，`oast`、`orca`、`ramgeo` 与 `kraken`（原生及 AT）在两个场景下中位差仅为 **0.003–0.010 dB**（P95 为 **0.024–0.081 dB**），消除了此前深海 `1–15 km` 首影区高达 ~20 dB 的截断偏差。
2. **纯束缚模态求解器的固有边界**：`snap`、`snaprd`、`prosim` 仅搜索水体/临界角以内束缚极点，因此在 `munk50` 的 `1–15 km` 首影区仍保留大角度泄漏谱缺失（`vs oast` P95 为 `8.959 dB`），但在 `>20 km` 导波与会聚区与全波动解收敛一致。
3. **同内核模型与原生 vs Fortran AT 高度一致**：
   - `snap` / `snaprd` / `prosim` 之间、以及 `oast` / `orca` 之间在两场景下 TL 差异最大值为 **`0.000e+00 dB`**；
   - `kraken` 原生与 AT 对照中位差 `0.001–0.006 dB`（P95 为 `0.006–0.037 dB`）；
   - `bellhop` 与 `bellhop3d` 原生 vs AT 中位差 `0.019–0.103 dB`（P95 为 `0.098–0.606 dB`），仅在极深干涉谷处出现窄尖峰；
   - `bellhop3d` 需将方位角间隔控制到 `0.25°` 量级（而非粗放的 `1.0°`），才能在对称波导中消除二维/三维高斯波束正交采样偏差。
4. **射线模型适用边界清晰**：
   - `bellhop` 在 `pekeris100 (100 Hz)` 整体中位差约 `0.5–0.6 dB`；在 `munk50 (50 Hz)` 低频会聚区（约 `50 km`）受几何声学焦散奇异影响，峰值较波动解偏高；
   - `gama` 阶段 1 接入等声速向量化镜像快路径与 Fortran `cutdb=60 dB` 动态早停后，在 `pekeris100` 全 588 格点耗时 `0.03 s` 且与 `bellhop[native]` 中位差 `0.014 dB`；阶段 2 接入三段慢度 `a`-轴多周期求解器后，在深海 `munk50` 全 597 格点耗时 `2.97 s`、与 `bellhop[native]` 中位差收敛至 **`0.036 dB`**（MAE `0.135 dB`、P95 `0.483 dB`、vs `oast[native]` 中位差 `0.935 dB`）。

---

## 五、GAMA 阶段 1 与阶段 2 修订详情与前后对比

针对初版对比中 `gama` 在 `pekeris100` 偏差过大（中位差 `5.184 dB`）以及深海多层 `munk50` 被探针上限拒绝的问题，对照 SAGA GAMA Fortran 源码（`saga_getdat1.f` 默认 `cutdb=60 dB`、`saga_getdat3.f` 默认 `kb2=40`、`rays.f`/`rdrcalc.f`/`rdrlay.f`/`tmatlay.f`/`found.f`/`raycalc.f` 慢度 `a`-轴三段查表）已完成阶段 1 与阶段 2 修订。

### 1. 代码修改摘要

1. **阶段 1：等声速向量化镜像快路径与动态截止**（[pyacoustics/solvers/gama.py](../../../pyacoustics/solvers/gama.py)）：
   - 新增 `gama_isovelocity_reflected_grid`：对常声速水体按总反射阶数 $k = \text{surface} + \text{bottom}$ 向量化求解全 `(nz, nr)` 网格镜像路径，复用 OASR 复液态半空间反射解析公式（与标量 `gama_fluid_boundary_reflection` 误差 `< 1.5e-14`）；引入 `cutdb=60 dB`（`cutmag = 1e-3`）弱声线剪枝，当连续两阶所有接收点贡献均低于最强到达 `-60 dB` 时提前终止。
   - 抽取共享 helper `_gama_stratified_reflected_field_with_count`，消除层状场景下统计路径条数时重复求根的开销。
2. **阶段 2：SAGA 对齐的分层三段慢度 `a`-轴多周期求解器**（[pyacoustics/solvers/gama.py](../../../pyacoustics/solvers/gama.py)、[pyacoustics/models.py](../../../pyacoustics/models.py)）：
   - 新增 `gama_stratified_multicycle_grid` 与 `_eval_gama_linear_section`：在间断面与临界慢度对齐的 `a`-轴上预先计算顶/中/底三段线性剖面水平距离/走时积分及转向标记，对焦散极值（$dR/da = 0$）自动二分加密，并用保括号牛顿-二分逐根冻结求解全多周期 RR/RSR/SRBR 本征射线；保留几何转向 Maslov $-\pi/2$ 与焦散逆行 $+\pi/2$ 相移。
   - 在 `GamaRayControls` 与 `_gama_plan` 中为多层海洋自动选择并激活 `stratified_multicycle_path`，替代此前按层几何试探导致的探针组合爆炸。
3. **单元测试补齐**（[tests/unit/test_gama_ocean.py](../../../tests/unit/test_gama_ocean.py)）：新增 `cutoff_db` 非法值拒绝、等声速快路径对比、分层多周期解退化回等声速一致性，以及 `munk50` 全网格对 `Bellhop` 中位/MAE 精度收敛校验（5 个相关测试文件共 `218 passed`）。

### 2. `pekeris100` 与 `munk50` 修订前后实测对比

| 场景 / 阶段 | 计算范围与设置 | 耗时 (s) | 中位 TL (dB) | vs `oast[native]` (Med / P95 / RMSE) | vs `kraken[at]` (Med / P95 / RMSE) | vs `bellhop[native]` (Med / P95) |
| --- | --- | ---: | ---: | --- | --- | --- |
| `pekeris100` 修订前 | 局部 `zr=100 m`, `98` 点, `b<=4` | 29.12 | 72.72 | 5.184 / 11.913 / 6.653 dB | 5.199 / 11.940 / 6.516 dB | — |
| **`pekeris100` 阶段 1 后** | **全网格 `3×196=588` 点, `auto / 60 dB`** | **0.03** | **64.60** | **0.591 / 3.766 / 1.752 dB** | **0.584 / 3.714 / 1.729 dB** | **0.014 / 0.126 dB** |
| `munk50` 阶段 2 前 | 80 层剖面被 `max_path_probes` 拒绝 | 0.00 | — | 入口拒绝 | 入口拒绝 | — |
| **`munk50` 阶段 2 后** | **全网格 `3×199=597` 点, `stratified_multicycle / 60 dB`** | **2.97** | **83.94** | **0.935 / 7.818 / 3.935 dB** | **0.932 / 7.872 / 3.942 dB** | **0.036 / 0.483 dB** |

---

## 六、当前误差排名与各模型仍存差异的系统归因

### 1. 相对 `OAST (native)` 的误差排名实测

- **深海 `munk50`（`3 × 199 = 597` 点）**：
  - `SNAP` / `SNAPRD` / `PROSIM` 在 **P95（`8.959 dB`）** 上最大（集中在 `1–15 km` 首影区，在图面上最显眼）；
  - `Bellhop3D`（`1.341–1.358 dB`）、`Bellhop`（`0.980–0.993 dB`）与 `GAMA`（`0.935 dB`）在中位差上大于 `SNAP`（`0.694 dB`），在 **RMSE（`3.928–4.000 dB`）** 与 **最大单点差（`23.91–32.36 dB`）** 上也大于 `SNAP`（`3.877 dB` / `22.63 dB`）。
- **浅海 `pekeris100`（`3 × 196 = 588` 点）**：
  - `SNAP` / `SNAPRD` / `PROSIM` 误差很小（`0.001 / 0.540 dB`），仅在 `< 2.5 km` 近场存在局部差异；
  - 射线模型（`Bellhop`、`GAMA`、`Bellhop3D`）误差最大（中位差 `0.518–0.777 dB`，P95 为 `2.995–3.784 dB`，最大 `9.15–14.64 dB`）。

### 2. 各模型仍存差异的 5 类物理与数值根源

1. **全波动模型与宽谱简正波间的微小残差（`0.003–0.010 dB`）**
   - `OAST` / `ORCA`（波数积分）、`RAMGeo`（20 阶 Padé PE）与 `Kraken (wide c_ph)` 之间的微小差异，主要来自 PE 步进与有限底部吸收缓冲近似、OAST 有限波数域采样与窗函数截断，以及标准实轴 Kraken 的一阶微扰吸收与 AT `field.exe` 渐近 Hankel 近似。
2. **纯束缚模态求解器缺少连续谱/泄漏谱（`SNAP` / `SNAPRD` / `PROSIM`）**
   - 该系列求解器仅在实/微扰束缚域内寻找导波极点，不含相速度高于海底纵波声速（$c_{\text{ph}} > 1800\text{ m/s}$）的大掠射角海底透射/泄漏模态，因此在 `munk50` 的 `1–15 km` 首影区（以及 `pekeris100` 的 `< 2.5 km` 极近场）明显低估声强。
3. **低频高频近似局限（`Bellhop`、`GAMA`）**
   - 在 `50–100 Hz` 频段，几何射线与高斯波束缺少有限波长衍射、海底临界角附近的侧面波（head / lateral wave）以及 Goos–Hänchen 束位移修正；同时在 `munk50` 约 `50 km` 会聚区出现焦散奇异过冲，长程传播后相位累积偏差也会导致干涉谷峰轻微错位。
4. **三维波束扇区离散化残差（`Bellhop3D`）**
   - `Bellhop3D` 在有限方位扇区（`0.25°` 间隔）上做二维高斯波束叠加积分，会比纯二维轴对称 `Bellhop` 多引入约 `0.2–0.3 dB` 的数值积分残差。
5. **原生实现 vs Fortran AT 的工程差异（`0.001–0.103 dB`）**
   - AT 输出文件（`.shd` 与深度坐标）采用单精度 `float32`，且在干涉极深相消谷处小振幅差异经 `-20 log10(|p|)` 放大后表现为个别窄尖峰（全局中位差仅 `0.001–0.103 dB`）。
