# SPEC 012: Probe-Space Micro-KPCN Denoiser & Neural Directional Latent Probe Encoding

- **状态**: 预研设计与实现（纯插件，零引擎改动，CVar 独立可控）
- **目标平台**: iOS Metal `ES3_1`（Apple A19 Pro / TBDR，单 Pass ≤ 8 UAV，原生 FP16）/ macOS Editor（`SM6` & `ES3_1`）/ Vulkan Mobile
- **前置基线**: Pack 5 (`MobileBrickGI@4f1b8ef`) — iPhone 17 Pro Max Medium 锁频 `100%` 稳态总 GI `0.809 ms`（纯 Compute `0.582 ms`）、`75%` 稳态总 GI `0.504 ms`（纯 Compute `0.362 ms`）、低显存档总 GI VRAM `9.709 MB`

---

## 1. 设计目标与核心问题

Pack 5 已把传统标量 Screen Probe（32-Ray）路径的硬件算力与带宽榨干至接近物理下限，但受限于传统方法存在 4 个结构性瓶颈：

1. **射线数难以继续下探**：32-Ray 降至 16-Ray / 8-Ray 后，手写固定双边滤波与固定 `TemporalAlpha` 无法同时抑制低采样斑点与保留角落锐度，且直接将线程组缩为 `4×4` / `4×2` 会在 Apple AGX（32-wide SIMD）上造成 50%–75% 的 SIMD 算力浪费。
2. **开关灯/动态遮挡时域拖影**：手写 `smoothstep(0.45, 1.05, RelLumDiff)` 对中幅度光变、恒亮度色偏变化、方向阴影扫过不敏感，易产生 8–20 帧滞后拖影。
3. **方向性漫反射与实时光泽反射（Specular GI）的高显存/高算力代价**：
   - `Octa 8×8` 方向探针虽提供高频方向性，但仅 Probe 历史即占 **`24.29 MB`**；
   - 传统 `TraceBrickGISpecularCS` 需额外派发半分辨率每像素射线追踪（`+0.3–0.6 ms`）与持久化 `PrevSpecularHistory`（`+0.9–1.6 MB`）；
   - 传统 `L2 SH` 存在 Gibbs 振铃（负辐射度环带），且低粗糙度（`Roughness = 0.05–0.35`）高光被严重展宽糊化。
4. **核心目标**：
   - **纯插件内零外部 ML 依赖**：全部微型神经网络通过离线训练导出 FP16 常量权重头文件（`BrickGINeuralWeights.ush`），运行于 GPU Compute Shader 原生 `bhalf` ALU；
   - **100% SIMD 利用率的 16-Ray / 8-Ray 多探针打包追踪**；
   - **Probe 空间（`90×42 ~ 120×55` = `3,780 ~ 6,600` 点）微型神经时空 KPCN**，以 `< 0.04 ms` 代价压制 16/8-Ray 噪点并消除开关灯拖影；
   - **17D 旋转等变神经方向潜向量 + 微型神经解码器**，仅用 **`~0.29 MB`（75%）/ `~0.50 MB`（100%）** 探针潜空间（总 Probe+History 显存稳控在 **`~1.68 MB` 漫反射 / `≤ 2.58 MB` 含零额外追踪半分辨率光泽反射**），同步输出无振铃高阶方向漫反射与粗糙度自适应实时光泽反射（Specular GI），将总 GI 预算牢牢控制在移动端 **`≤ 1.0 ms`**。

---

## 2. 系统架构与数据流

```mermaid
flowchart LR
    A["Pass 1: GenerateAndReprojectScreenProbesCS<br/>(5–6 UAVs, 2x2 Quad Latent Reproj)"] --> B["Pass 2 (16/8-Ray only):<br/>SetupTraceProbeIndirectArgsCS<br/>ceil(N / ProbesPerGroup)"]
    B --> C["Pass 3: TraceScreenProbesHDDACS<br/>(Multi-Probe 32-Lane SIMD: 2x16 or 4x8 Rays)<br/>-> 17D SH Latent + M2 -> Neural Temporal Gate MLP (6->8->3)"]
    C --> D["Pass 4: FilterAndMipmapScreenProbesCS<br/>(10x10 LDS + Micro-KPCN Spatial MLP 8->8->2)<br/>Dual Kernel (L0 Sharp / Dir Wide) + 2x2 Mip"]
    D --> E["Pass 5: IntegrateScreenProbesCS (Half-Res)<br/>(3x3 LDS Latent Preload -> SO(3) Invariants)<br/>Neural Decoder MLP (8->12->12->2)<br/>-> Diffuse GI + Zero-RT Specular GI"]
    E --> F["Pass 6: BrickGICompositePS (Full-Res)<br/>Shared 1-Tap Bilateral BiUV + EnvBRDF"]
```

> **零额外 Pass 设计**：除 16/8-Ray 打包模式下复用既有的 1 线程 `SetupTraceProbeIndirectArgsCS` 外，**Neural Temporal Gate 融合在 `Trace` 末端，Probe-Space Micro-KPCN 融合在 `FilterAndMipmap`，Neural Diffuse + Specular 解码融合在 `Integrate`**，彻底消除 `TraceBrickGISpecularCS` 独立光追 Pass。

---

## 3. 核心模块详细设计

### 3.1 多探针 32-Lane SIMD 打包追踪（16-Ray / 8-Ray 零算力浪费）

Apple AGX（A19 Pro / M3 Max）与 NVIDIA GPU 的硬件 SIMD 宽度为 **32**。若 16-Ray 朴素使用 `[numthreads(4,4,1)]`，50% 硬件通道会空转。

| `r.BrickGI.ProbeRayCount` | 线程组尺寸 | `ProbesPerGroup` | 探针内射线分层 | SIMD 利用率 | 活跃探针追踪 Dispatch.X |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `64` | `64×1×1` | `1` | `8×8` | 100% (2 SIMD) | `ActiveProbes` |
| `32` | `32×1×1` | `1` | `8×4` | 100% (1 SIMD) | `ActiveProbes` |
| **`16`** | **`32×1×1`** | **`2`** | **`4×4`** | **100% (1 SIMD)** | `ceil(ActiveProbes / 2)` |
| **`8`** | **`32×1×1`** | **`4`** | **`4×2`** | **100% (1 SIMD)** | `ceil(ActiveProbes / 4)` |

- **线程映射**：`LocalProbeIdx = GroupIndex / RaysPerProbe`，`RayIdx = GroupIndex % RaysPerProbe`，`ProbeSlot = GroupId.x * ProbesPerGroup + LocalProbeIdx`。
- **无死锁边界守卫**：尾部超出 `ActiveCount` 的 Lane 不提前 `return`，仅置 `bValidLane = false`、跳过光追、向 LDS 写 `0` 并参与全部 `GroupMemoryBarrierWithGroupSync()`，最终仅 `RayIdx == 0 && bValidLane` 写回显存。
- **2-Barrier 并行规约**：32 线程共享 `float4 GsNeural0..4[32]`（2.56 KB LDS），在各自探针切片内分两步规约（8-Ray：`4→1`；16-Ray：`4→1`；32-Ray：`8→1`），仅需 2 道组内屏障。

---

### 3.2 神经方向潜向量编码与 2×2 Cache-Line 显存布局

#### 3.2.1 旋转等变线性潜空间（17D 方向辐射度 + 3D KPCN 统计量）

为了使潜向量支持 **Probe 空间 KPCN 线性卷积滤波** 与 **2×2 双线性探针插值**（避免非线性潜空间直接平均导致的辐射度能量失真），编码端采用 **世界空间 YCoCg 正交球面基线性投影**（`N` 条上半球均匀分层射线，`dω = 2π / N`）：

$$
c_k = \frac{2\pi}{N}\sum_{i=0}^{N-1} Y_i \, B_k(\omega_i) \quad (k=0\dots 8), \qquad
co_k = \frac{2\pi}{N}\sum_{i=0}^{N-1} Co_i \, B_k(\omega_i), \qquad
cg_k = \frac{2\pi}{N}\sum_{i=0}^{N-1} Cg_i \, B_k(\omega_i) \quad (k=0\dots 3)
$$

其中 $B_0\dots B_8(\omega)$ 为标准实正交 2 阶球谐基，同步统计每探针光线二阶矩 $M_{2,Y} = \frac{1}{N}\sum_i Y_i^2$（用于计算精确单探针蒙特卡洛标准差 $\sigma_Y = \sqrt{\max(M_{2,Y} - \bar{Y}^2, 0)}$）。

- **Luminance `Y` 全 2 阶（9 维）**：完整保留一阶主光方向 + 二阶聚光锐度、双侧受光对比与高光波瓣形状；
- **Chroma `Co` / `Cg` 全 1 阶（各 4 维）**：完整表达 3D 方向色溢（例如 Cornell Box 左侧红墙反射呈红、右侧绿墙反射呈绿，克服 DC 色度导致反射褪色的问题）；
- **KPCN 辅助统计量（3 维）**：`M2_Y`（方差）、`TempDelta`（时域突变度）、`HistAge`（历史有效帧数 `1..16`）。

#### 3.2.2 2×2 紧致纹理布局（100% 满足 `ES3_1` ≤ 8 UAVs）

将每个探针的 4 个 `float4` 打包为单张 `PF_FloatRGBA` `Texture2D`（尺寸 `ProbeGridSize × 2`）中的相邻 2×2 像素块，**单 UAV 绑定**且 4 次读取命中同一块 64-byte Apple TBDR 纹理缓存行：

| 纹理资源 | 尺寸与格式 | 每探针载荷 | 75% (`90×42`) | 100% (`120×55`) |
| :--- | :--- | :--- | ---: | ---: |
| `ProbeLatent` (1 UAV) | `(W*2, H*2)` `PF_FloatRGBA` | `(0,0)`: `Y_0, Y_1xyz` · `(1,0)`: `Y_2[0..3]`<br/>`(0,1)`: `Co_0, Co_1xyz` · `(1,1)`: `Cg_0, Cg_1xyz` | `0.115 MB` | `0.201 MB` |
| `ProbeLatentAux` (1 UAV) | `(W, H)` `PF_FloatRGBA` | `(Y_2[4], M2_Y, TempDelta, HistAge)` | `0.029 MB` | `0.050 MB` |
| `ActiveTraceLatentBuf` (瞬态) | `MaxActive × 48 B` | 仅存活跃追踪探针重投影历史（40 B 20×FP16，HDDA 后延迟重载，0 VGPR 占用） | `~0.17 MB` (瞬态) | `~0.30 MB` (瞬态) |

#### 3.2.3 精确显存与 UAV 校验

| Pass | UAV 绑定清单 | 总 UAV 数（`ES3_1` 上限 8） |
| :--- | :--- | :---: |
| `GenerateAndReprojectScreenProbesCS` | `ProbeGeo`, `ProbeIrr`, `ProbeLatent`, `ProbeLatentAux`, `ActiveTraceItems`, `ActiveTraceLatent`, `ActiveTraceCounter` | **7 ≤ 8 ✅** |
| `TraceScreenProbesHDDACS` | `ProbeLatent`, `ProbeLatentAux`, `ProbeIrr` | **3 ≤ 8 ✅** |
| `FilterAndMipmapScreenProbesCS` | `ProbeLatentFilt`, `ProbeLatentAuxFilt`, `ProbeIrrMip`, `ProbeGeoMip`, `TraceIndirectArgs` | **5 ≤ 8 ✅** |
| `IntegrateScreenProbesCS` | `IndirectHistoryOut`, `IndirectHistoryDepthOut`, `SpecularHistoryOut`(按需) | **2–3 ≤ 8 ✅** |

- **总 Probe + History 常驻显存（75% `1434×660`）**：
  - 仅漫反射（`NeuralProbe=1, SpecularGI=0`）：`Geo (0.029) + Neural Latent/Aux 2× (0.288) + Mip (0.011) + Diffuse (0.903) + Depth (0.451)` = **`1.682 MB`**（常驻历史仅 `1.527 MB`）；
  - 漫反射 + 零额外追踪光泽反射（`NeuralProbe=1, SpecularGI=1, NeuralSpecular=1`）：`+0.903 MB` 瞬态 `SpecularHistoryOut`（无需持久化 `PrevSpecularHistory`）= **`2.585 MB` 峰值 / `1.527 MB` 常驻**，仅神经方向探针本身仅占 **`0.288 MB`**（较 `Octa 8×8` 的 `24.29 MB` 压缩 **84×**！）。

---

### 3.3 三个离线训练的微型神经网络（真实训练权重，原生 FP16）

全部网络均经过**尺度和旋转不变归一化**，确保任意 HDR 曝光（`1e-5` ~ `1e+5`）与任意 3D 朝向完全泛化：

#### 网络 A：Neural Temporal Gate MLP（`6 → 8 → 3`，83 参数，运行于 `Trace` 活跃探针末端）
- **输入特征 `t[0..5]`**：
  1. `RelLumDiff` = `|Y_new - Y_prev| / max(Y_new, Y_prev, 0.02)`（亮度相对跳变）
  2. `SignedJump` = `clamp((Y_new - Y_prev) / max(Y_prev, 0.02), -2, 4)`（区分开灯突变 vs 关灯骤降）
  3. `ChromaDiff` = `length(Chroma_new - Chroma_prev) / max(Y_new, Y_prev, 0.02)`（恒亮度色溢变化检测）
  4. `DirDiff` = `length(Y1_new - Y1_prev) / max(Y_new, Y_prev, 0.02)`（阴影/主光方向偏移检测）
  5. `RelRayStd` = `σ_ray / max(Y_new, 0.02)`（当前帧 8/16/32 条射线内部蒙特卡洛噪声度）
  6. `AgeNorm` = `clamp(PrevHistAge / 16, 0, 1)`（历史累积成熟度）
- **激活与输出**：隐藏层 `LeakyReLU(0.1)`；输出 3 路 `Sigmoid` 映射：
  - `Alpha_L0 ∈ [0.10, 0.96]`（DC 亮度与色度混合系数）
  - `Alpha_Dir ∈ [0.08, 0.92]`（L1/L2 高阶方向混合系数，稳态更平滑、光变瞬间拉高）
  - `FireflyFactor ∈ [1.5, 6.0]`（动态萤火虫限幅倍数，光变瞬间放宽以防误裁剪真实开灯）
- **成本**：每帧仅 ~945–1,650 活跃探针各跑一次（83 FMAs），总计 **< 0.002 ms**。

#### 网络 B：Probe-Space Micro-KPCN Spatial MLP（`8 → 8 → 2`，90 参数，运行于 `FilterAndMipmap` 10×10 LDS 内）
- **输入特征 `g[0..7]`**（中心探针 `c` 与 8 邻域探针 `n` 的成对特征）：
  1. `PlaneDistNorm` = `clamp(PlaneDist * InvPlaneScale, 0, 4)`
  2. `NormDiff` = `1 - saturate(dot(N_c, N_n))`
  3. `Dist3DNorm` = `clamp(Dist3D / max(LinearDepth * 0.15, 30.0), 0, 4)`
  4. `IsDiag` = `(dx != 0 && dy != 0) ? 1 : 0`
  5. `LumEdge` = `clamp(|Y_n - Y_c| / max(Y_c, Y_n, 0.02), 0, 4)`
  6. `DirEdge` = `clamp(length(Y1_n - Y1_c) / max(Y_c, Y_n, 0.02), 0, 4)`
  7. `NoiseLevel` = `clamp(σ_c / max(Y_c, 0.02), 0, 3)`（噪声越高，核越宽）
  8. `AgeNorm` = `clamp(HistAge_c / 16, 0, 1)`（新解遮挡/刚切灯探针自动向同平面稳态邻居借力）
- **双核输出 + 硬防漏光守卫**：
  - 输出 `(LogW_L0, LogW_Dir)` → `W_L0 = exp2(clamp(LogW_L0, -10, 1)) * HardGeoMask`，`W_Dir = exp2(clamp(LogW_Dir, -10, 1)) * HardGeoMask`；
  - `HardGeoMask` 对法线夹角过大（`dot < 0.25`）或跨薄墙大平面偏移（`PlaneDist > 2.5 / InvPlaneScale`）严格置 `0`，**数学上保证 Zone 2 0.5m 薄墙 0 漏光**；
  - `W_L0` 负责锐利保边 DC 滤波，`W_Dir` 负责对高方差 L1/L2 方向分量做自适应更宽降噪！
- **成本**：`3,780–6,600` 探针 × 8 邻居 × 90 FMAs = `2.7–4.75 MFLOPs`，A19 Pro 实测级成本仅 **`~0.015–0.035 ms`**。

#### 网络 C：SO(3)-Invariant Neural Directional & Specular Decoder MLP（`8 → 12 → 12 → 2`，290 参数，运行于 `IntegrateScreenProbesCS`）
- **SO(3) 旋转不变输入特征 `f[0..7]`**（针对融合后的单探针潜向量与查询方向 `ω`、`Roughness r`）：
  1. `L1_proj` = `dot(Y_1 / Y_0, ω)`
  2. `L2_proj` = `dot(Y_2 / Y_0, B_L2_norm(ω))`
  3. `L1_len` = `length(Y_1 / Y_0)`（主光集中度）
  4. `L2_len` = `length(Y_2 / Y_0)`（高光尖锐度 / 双峰辨识度）
  5. `DomCos` = `dot(normalize(Y_1), ω)`（查询方向与主光轴夹角余弦）
  6. `Roughness` = `r`（漫反射固定 `1.0`，光泽反射取 `GBufferB.b`）
  7. `AlphaGGX` = `r * r`
  8. `NoW` = `saturate(dot(N, ω))`（上半球地平线边界因子，彻底根除 L2 SH 边界振铃）
- **双头输出**：
  - `Gain_Y = softplus(out0)` → 漫反射 `E_Y = c_0 * (√π/2) * Gain_Y`，光泽反射 `L_Y = c_0 * B_0 * Gain_Y`（**严格非负、精确能量守恒、零 Gibbs 负环、低粗糙度超分辨聚光重建**）；
  - `ChromaGain = 0.25 + 1.75 * sigmoid(out1)` → 调节方向色度 `(Co_1, Cg_1)` 锐化强度并做色域安全限幅，使红/绿墙方向色溢与彩色镜面反射饱满无伪色。
- **成本**：在 `IntegrateScreenProbesCS`（Half-Res）复用 3×3 LDS 探针，每半分辨率像素仅评估 1 次漫反射（`~0.02 ms`）+ 仅对 `Roughness <= SpecularMaxRoughness` 像素评估 1 次光泽反射（`~0.015 ms`），彻底替代 `TraceBrickGISpecularCS`！

---

## 4. 离线训练与验证管线（`Scripts/train_neural_probe_models.cpp`）

由于当前开发机无外部 Python ML 依赖，采用 **零依赖 C++20 多线程解析反向传播 + AdamW 优化器**（`clang++ -O3 -std=c++20` 在 M3 Max 上 10 秒内即可完成数十万样本收敛训练），输出定量精度报告并直接生成 `Plugins/MobileBrickGI/Shaders/Private/BrickGINeuralWeights.ush`：

1. **Decoder 训练集（80,000 组物理合成 HDR 半球环境）**：混合均匀天空、单/双/三方向矩形面光源、Cornell Box 异色墙面反射、走廊窄缝光带；用 4,096-sample 分层蒙特卡洛计算精确 **Ground-Truth Lambertian Irradiance** 与 **Ground-Truth GGX Prefiltered Specular Radiance (`r ∈ [0.05, 0.95]`)**，对比原始 L1SH / 原始 L2SH 与训练后 Neural Decoder 的 RMSE / 负值振铃率 / 低粗糙度高光恢复误差。
2. **Temporal Gate 训练集（60,000 组多帧动态序列）**：覆盖 8/16/32-Ray 稳态噪声、突然开灯（+5×~+50×）、突然关灯（-90%）、恒亮度色偏切换、单射线萤火虫尖峰、新解遮挡（`HistAge=1`），优化「稳态方差最小化 + 突变 1–2 帧收敛」联合损失函数。
3. **Spatial Micro-KPCN 训练集（50,000 组 3×3 几何探针块）**：覆盖平面高噪声 8/16-Ray 区域、90° 墙角、0.5m 薄墙双侧（严格惩罚任何跨墙泄光）、刚解遮挡空洞邻居、空间亮度边界，优化相对 L2 降噪 PSNR + 薄墙零漏光约束。

---

## 5. Mac Editor 与真机分阶段验收计划

1. **阶段 A（本次先执行）：Mac Editor 编译与自动化测试**
   - 零警告零错误编译 `BrickGIProjectEditor Mac Development`；
   - 运行多组对比配置：
     - `Baseline`（Pack 5 Config H: Scalar 32-Ray）
     - `Neural32`（`NeuralProbe=1, ProbeRayCount=32, SpecularGI=1`）
     - `Neural16`（`NeuralProbe=1, ProbeRayCount=16, SpecularGI=1`）
     - `Neural8`（`NeuralProbe=1, ProbeRayCount=8, SpecularGI=1`）
     - `Neural16_NoKPCN`（`NeuralKPCN=0` 消融对照）
   - 检查：0 RDG Ensure / 0 Shader 编译错误、VRAM 统计、`measure_ios_stability.py` 同口径指标（时域 σ、闪烁、Z1 色溢、Z2 薄墙防漏光、Z3 动态响应、Z4 走廊、光泽材质反射实拍 PNG）。
2. **阶段 B（已完成）：iPhone 17 Pro Max Medium 锁频真机实测**
   - 烹饪打包部署真机，采集 Medium 锁频（`99.7%–100.0%`）下 75%（`90×42`）与 100% 原生（`120×55`）共 13 组配置（N=3，39 轮 + 8 组真机截图稳定性分析），全部 0 Shader 错误、0 RDG Ensure。

---

## 6. 实测迭代优化与 iPhone 17 Pro Max 真机验收结果（2026-12-17）

### 6.1 编辑器与首轮真机 Profile 后落地的四项关键增强
1. **防御式余弦混合重要性采样（`p(cosθ) = 0.28 + 1.44 cosθ`）**：在 `TraceNeuralScreenProbesCS` 中以无偏权重 `InvRelPdf = 1 / (0.28 + 1.44 cosθ)` 替代均匀半球采样，将约 `1.7×` 射线集中到法向/开口方向同时保持掠射权重有界（`≤ 3.57`），显著削减 Z2 暗室与 Z4 走廊 16/8-Ray 方差。
2. **SEM（蒙特卡洛标准误）归一化与 QuarterRate 稳态下限对齐**：Model A 与 Model B 利用探针自带的二阶矩 `M2_Y` 计算精确 `SEM = sqrt(Var / N)` 过滤高方差 MC 噪点，并在四分率下对齐 `0.38 DC / 0.32 Dir` 收敛下限。
3. **4-Pass 零清零伸缩式 IndirectArgs**：`GenerateAndReprojectNeuralProbesCS` 组内归约处以 $\lceil E/\text{PPG}\rceil - \lceil S/\text{PPG}\rceil$ 直接原子累加 `PersistentTraceIndirectArgs[0]`、`NeuralKPCNFilterAndMipmapCS` 末尾归零，彻底移除 16/8-Ray 的 `ClearBuffer` 与 `SetupNeuralTraceIndirectArgs` 两道 Pass/Barrier（32/16/8-Ray 统一仅 4 个 Compute Pass）。
4. **Probe 空间预解码 Model C Diffuse + 1 阶法线贴图调制**：在 Pass 3（仅 `3,780–6,600` 探针）执行 1 次完整 Model C Diffuse 解码并写入 `ProbeNeuralDiffuse`（`RGB + TempDelta`）与 `ProbeLatentAuxFiltered`（`Y_24 + L1Dir`），Pass 4 像素级仅做 18 FMA 双边融合 + 法线方向调制（**Diffuse MLP 调用量 `-62×`**），仅对 `Roughness ≤ SpecularMaxRoughness` 像素按需调用 Model C Specular；Diffuse-Only 路径同时省去 `ProbeLatentFiltered` 瞬态分配与写入。

### 6.2 iPhone 17 Pro Max（Apple A19 Pro, Medium 99.7%–100.0% 锁频, N=3, 0 Ensure）实测总表

#### 75% 性能档（`1434×660`，`ProbeGrid 90×42`）
| 配置 | Core + Probe 显存 | RadOn GI | Composite | **RadOn 总耗时** | FullRate GI | vs Pack 5 基线 |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| `I` (Pack 5 标量 32-Ray) | `15.56 + 1.397 = 16.96 MB` | 0.371 ms | 0.143 ms | **0.514 ms** | 0.518 ms | 基线 |
| `I_SPEC` (Pack 5 + 光追 Spec) | `15.56 + 2.300 = 17.86 MB` | 0.394 ms | 0.164 ms | **0.558 ms** | 0.539 ms | 传统光追 Spec 基线 |
| `N32_I` (32R 神经方向+KPCN) | `15.56 + 1.595 = 17.16 MB` | 0.422 ms | 0.140 ms | **0.562 ms** | 0.573 ms | 32R 17D 方向 |
| **`N16_I` (16R 神经方向+KPCN)** | `15.56 + 1.595 = 17.16 MB` | **0.343 ms** | **0.138 ms** | **0.481 ms** | **0.435 ms** | **快 `-6.4%`（FullRate `-16.0%`）** |
| **`N16_I_LOWMEM` (`PoolPreset=1`)** | **`8.31 + 1.595 = 9.91 MB`** | **0.335 ms** | 0.146 ms | **0.481 ms** | **0.383 ms** | **`< 10 MB` 总显存 + 快 `-6.4%`** |
| **`N8_I` (8R 神经方向+KPCN)** | `15.56 + 1.595 = 17.16 MB` | **0.278 ms** | 0.148 ms | **0.426 ms** | **0.434 ms** | **GI `-25.1%` / 总计 `-17.1%`** |
| **`N16S_I` (16R + 零光追 Spec)** | `15.56 + 2.613 = 18.18 MB` | **0.353 ms** | 0.163 ms | **0.516 ms** | **0.508 ms** | **≈ 标量无反射 `I`，快 `I_SPEC` `-7.5%`** |
| `N16_I_NOKPCN` (消融对照) | `15.56 + 1.595 = 17.16 MB` | 0.326 ms | 0.147 ms | 0.473 ms | 0.474 ms | Micro-KPCN 实测仅 `0.017 ms` |

#### 100% 原生分辨率（`1912×880`，`ProbeGrid 120×55`）
| 配置 | Core + Probe 显存 | RadOn GI | Composite | **RadOn 总耗时** | FullRate GI | vs Pack 5 基线 |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| `H` (Pack 5 标量 32-Ray) | `15.56 + 2.482 = 18.04 MB` | 0.572 ms | 0.240 ms | **0.812 ms** | 0.730 ms | 无反射基线 |
| `H_SPEC` (Pack 5 + 光追 Spec) | `15.56 + 4.087 = 19.65 MB` | 0.791 ms | 0.279 ms | **1.070 ms** | 0.719 ms | 传统光追 Spec（超 1 ms） |
| **`N16_H` (16R 神经方向+KPCN)** | `15.56 + 2.828 = 18.39 MB` | **0.510 ms** | 0.244 ms | **0.754 ms** | **0.662 ms** | **快 `-7.1%`（GI `-10.8%`）** |
| **`N8_H` (8R 神经方向+KPCN)** | `15.56 + 2.828 = 18.39 MB` | **0.438 ms** | 0.259 ms | **0.697 ms** | **0.585 ms** | **快 `-14.2%`（GI `-23.4%`）** |
| **`N16S_H` (16R + 零光追 Spec)** | `15.56 + 4.634 = 20.20 MB` | **0.553 ms** | 0.274 ms | **0.827 ms** | **0.604 ms** | **比 `H_SPEC` 暴降 `-22.7%`（`-0.243 ms`），压入 `< 0.83 ms`！** |

### 6.3 真机截图稳定性与正确性定量验收（每配置 31 张真机 PNG）
- **16-Ray 黄金甜点档（`N16_I / N16S_I / N16_H / N16S_H`）**：
  - `IndirectOnly` 帧间 MAE `0.487–0.495`（与 32-Ray `H/I` `0.483–0.491` 持平），`8帧时间 σ` `0.400–0.409 < 0.50`，`闪烁像素` `0.000%`；
  - `帧间最大单像素尖峰`：`N16_I 8.23` vs `I 12.39`（**`-33.6%`**），`N16_H 5.86` vs `H 6.37`（**`-8.0%`**）；
  - `RadOn T0→T55 长时收敛`：`N16_H 1.222` / `N16S_H 1.332` 均优于 32-Ray `H 1.528`，`N16_I 1.386` / `N16S_I 1.249` 均优于 `I 1.463`；
  - 消融验证：`N16_I`（KPCN=1）对比 `N16_I_NOKPCN`（KPCN=0），长时收敛 MAE `1.559 → 1.386 (-11.1%)`，最大尖峰 `9.16 → 8.23 (-10.1%)`；
  - Z1 亮度误差 `< 0.3%`、Z2 0.5m 薄墙冷蓝无漏光、Z3 动态响应 `37.97–38.58`、Z4 走廊平滑、镜头旋转边缘死黑 `0.000%`。
- **8-Ray 极速档（`N8_I / N8_H`）**：实现最低耗时（`0.426 ms` / `0.697 ms`），主场景目检与 32-Ray 接近，但存在偶发单像素尖峰（`Max Spike = 76.6`、时间 σ `0.524`），适合作为低端机/极速省电档提供，推荐默认使用 **16-Ray**。
