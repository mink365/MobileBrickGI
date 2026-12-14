# MobileBrickGI Spec 007 — 画质与性能联合优化实现及对比报告

- **测试引擎**：UE 5.9.0（零引擎源码修改）
- **测试平台**：Windows 11 / AMD Ryzen 9 9950X / NVIDIA GeForce RTX 5080（`DesktopSM6` + `MobileES31` 双路径，1280×720）
- **对标基准**：UE 5.9.0 Lumen（同机位、同曝光、`IndirectIntensity=1.0, SkyIntensity=1.0`）
- **验证状态**：全部 6 组场景与性能用例通过（`GI/Engine ERR_COUNT = 0`，`Pending Queue = 0`，0.5m 薄墙零漏光）

---

## 一、实现清单（7 项架构与 Shader 优化）

### A. 显存与 GPU 性能优化

1. **Transient 1D `LightingDirectBuf` 替代 4 MB 持久化 `VisFacesDirect` Atlas**
   - **修改文件**：`BrickGIViewExtension.h/.cpp`、`BrickGIShaders.h`、`BrickDirectLighting.usf`、`BrickRadiosity.usf`
   - **实现**：移除持久化 `1024×1024 R11G11B10F` `BrickVisFacesDirect`（4.000 MB），改为 Stage 2 内按当帧 `MaxLightingFaces` 动态分配的 RDG Transient `RWStructuredBuffer<FVector4f>`（约 144 KB）。`BrickDirectLightingCS` 以线性索引 `Idx` 顺序写入、`BrickRadiosityCS` 顺序读取，同时消除随机 2D Atlas 散写并提升 L2 Cache 命中率。
   - **收益**：立省 **4.000 MB** 常驻显存。

2. **按需分配 Legacy 贴图（默认 `HDDAOpt=1` 退役 `BrickOpacityAtlas` + `BrickBitMask`）**
   - **修改文件**：`BrickGIViewExtension.h/.cpp`、`BrickGIShaders.h`、`BrickVisFaceCompact.usf`
   - **实现**：`AcquirePoolTextures(..., bNeedLegacyHDDA)` 在默认 `r.BrickGI.HDDAOpt=1`（VoxelRT 64-bit Leaf BitMask）下仅创建 1×1×1 / 1×1 占位贴图，并向 `PrepareCompact / VisFaceCompact / BuildBitMasks / ClearCS` 传递 `WriteLegacyMasks=0` 跳过全部写入；若运行时切回 `HDDAOpt=0` 则自动重建完整 Legacy 贴图，保持 100% 运行时 A/B 兼容。
   - **收益**：立省 **2.031 MB** 常驻显存，减少体素化期 3D 贴图写带宽。

3. **`BrickRadiosityCS` 零反照率早退 + 8-Ray 精确 4×2 分层采样**
   - **修改文件**：`BrickRadiosity.usf`、`BrickGISubsystem.cpp`
   - **实现**：
     - 读取 `Albedo` 后对 `max(Albedo) < 0.01` 的纯黑面直接早退写 `Direct`（跳过全部 HDDA 射线）；
     - 将 2D 分层网格由正方形 `GridDim` 改为精确矩形 `GridX × GridY`（8 条射线精确映射 `4×2` 覆盖 `[0,1)^2`，零空格偏差）；
     - 结合 R2 低差异时域旋转与 `alpha=0.25` 多帧累积，默认 `r.BrickGI.RadiosityRays` 由 `16` 收敛为 `8`。
   - **收益**：`BrickRadiosity` GPU 耗时在 SM6 下降 **-45%（0.222 → 0.122 ms）**，在 ES31 下降 **-50.5%（0.182 → 0.090 ms）**。

4. **`TraceScreenProbesHDDACS` 紧凑 `DispatchIndirect` + 持久化零缓冲**
   - **修改文件**：`BrickGIScreenProbe.usf`、`BrickGIShaders.h/.cpp`、`BrickGIViewExtension.h/.cpp`
   - **实现**：
     - 在非 `Octa` 默认路径（L1SH / Scalar）中，`ReprojectScreenProbesCS` 直接写入最终 `ProbeIrradiance / ProbeSH_R/G/B`，同时将需要追踪的 ~25% 活跃/空洞探针（含历史 `PrevIrr / PrevSH`）压入 `RWActiveTraceItems`（总 UAV 数严格为 7，满足 Mobile ES3.1 ≤ 8 限制）；
     - 新增 1 线程 `SetupTraceProbeIndirectArgsCS`，使 `TraceScreenProbesHDDACS` 仅发射 `ActiveTraceCount`（~25%）个线程组，跳过 ~75% 空转线程组并消除 4 张冗余 `Probe*Reproj` 中间贴图；
     - 新增持久化 4 字节 `ZeroUintBuffer`，消除 `AdaptiveProbes=0` 时每帧 `DummyZeroBuf` 分配与 `AddClearUAVPass`。
   - **收益**：消除 ~75% 探针空转调度与冗余拷贝，Screen Probe 显存再降 `1.696 → 1.599 MB`。

5. **CPU 视锥优先光照轮询 + 消除每帧 HashMap 堆分配**
   - **修改文件**：`BrickGISubsystem.h/.cpp`
   - **实现**：维护持久化 `ActiveBrickKeys`（替代每帧 `BricksTable.GetKeys(AllKeys)` 堆分配），批量游标排空 `WaitForInjectBricks`（替代循环 `RemoveAt(0)`），并将每帧 `BricksToLight` 预算拆分为 **50% 视锥内近距（<40m，75° 锥角）优先 + 50% 全局轮询**，相机快速转头时 2–3 帧即可同步屏幕受光面。

---

### B. 画质优化

6. **`TraceScreenProbesHDDACS` 短距 6-Step 屏幕空间首跳追踪（`r.BrickGI.ScreenTrace=1`）**
   - **修改文件**：`BrickGIScreenProbe.usf`、`BrickGIShaders.h`、`BrickGISubsystem.cpp`、`BrickGIViewExtension.cpp`
   - **实现**：在调用 `TraceBrickHDDA` 之前，对每条探针射线执行 6 步二次间距屏幕空间步进（`10cm..~1.8m`），起点沿法线与相机方向双偏置防自相交；厚度严格钳制在 `clamp(ScreenLinZ * 0.035, 12.0, 30.0)`（严格小于 50cm 薄墙，保证 Zone 2 零漏光）。命中后直接组合 `SceneColor * InvPreExp + (Albedo / PI) * PrevIndirectHistory` 并**提前跳过 HDDA**；移动端 TBDR Pre-Lighting 路径自动通过 `bAllowScreenDirectRescue=false` 禁用。
   - **收益**：补齐亚体素微接触遮蔽与薄旗帜/石柱精细色溢，Sponza `2FR` 拱顶相对 Lumen 跃升至 **50.4%**（较 V5 再翻倍，较 V1 提升 **+46×**）。

7. **`BrickHwVoxelizer.usf` 边缘投影剔除 + `BrickVoxelize.usf` 亚体素 Emissive 覆盖率守恒**
   - **修改文件**：`BrickHwVoxelizer.usf`、`BrickVoxelize.usf`
   - **实现**：
     - 使用精确顶点插值几何法线 `MaterialParameters.TangentToWorld[2]` 剔除 `|AxisAlign| < 0.15` 的纯侧向冗余投影（实测验证：不可在 `16×16` 体素光栅 RT 上用 `ddx/ddy` 做主轴丢弃，否则 2×2 quad 辅助像素会导致斜屋顶产生 1 体素针孔漏光）；
     - 在 `BrickVoxelResolveCS` 中对 `Emissive` 乘以亚体素面积覆盖率因子 `EmisCoverage = saturate(float(Count) * 0.17)`，满覆盖墙面（`Count >= 6`）保持 100%，细小自发光物体（`Count = 1..3`）按实际截面积能量守恒衰减。
   - **收益**：Case 1 Emissive 过曝从 `211.5% → 159.1%`（`LeftCurtain` `308.6% → 213.5%`），同时 `2FR` 屋顶 100% 密闭无漏光。

---

## 二、GPU 性能与显存实测对比（`L_BrickGI_Test` 1280×720 `ProfileGPU` 稳态）

| 指标 / GPU Pass | SM6 修复前基线 | SM6 V4 | SM6 V5 | **SM6 V6 (Spec 007)** | **V6 vs 修复前** | ES31 修复前基线 | ES31 V4 | ES31 V5 | **ES31 V6 (Spec 007)** | **V6 vs 修复前** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BrickDirectLighting`** | `0.021 ms` | `0.053 ms` | `0.023 ms` | **`0.022 ms`** | +0.001 ms | `0.017 ms` | `0.042 ms` | `0.019 ms` | **`0.021 ms`** | +0.004 ms |
| **`BrickRadiosity`** | `0.199 ms` | `0.231 ms` | `0.222 ms` | **`0.122 ms`** | **-38.7%** | `0.152 ms` | `0.184 ms` | `0.182 ms` | **`0.090 ms`** | **-40.8%** |
| **`BrickGI.LightingInjection`** | `0.237 ms` | `0.300 ms` | `0.261 ms` | **`0.161 ms`** | **-32.1%** | `0.185 ms` | `0.241 ms` | `0.215 ms` | **`0.126 ms`** | **-31.9%** |
| **`BrickGI.FinalGather`** | `0.079 ms` | `0.075 ms` | `0.077 ms` | **`0.078 ms`** | **-1.3%** | `0.071 ms` | `0.069 ms` | `0.072 ms` | **`0.072 ms`** | +0.001 ms |
| **GI 稳态总 GPU 耗时** | `0.316 ms` | `0.375 ms` | `0.338 ms` | **`0.239 ms`** | **-24.4%（快于修复前）** | `0.256 ms` | `0.310 ms` | `0.287 ms` | **`0.198 ms`** | **-22.7%（快于修复前）** |
| **实占常驻总显存 VRAM** | `33.79 MB` | `33.79 MB` | `33.79 MB` | **`27.66 MB`** | **-6.13 MB (-18.1%)** | `33.79 MB` | `33.79 MB` | `33.79 MB` | **`27.66 MB`** | **-6.13 MB (-18.1%)** |

> 常驻显存构成：修复前 = Core 9 (`28.094 MB`) + `VisFacesDirect` (`4.000 MB`) + ScreenProbe (`1.696 MB`) = `33.790 MB`；Spec 007 = Core (`26.062 MB`, Legacy 贴图 0 B) + `VisFacesDirect` (`0 MB`, Transient 144 KB) + ScreenProbe (`1.599 MB`) = **`27.661 MB`**。

---

## 三、全场景画质实测对比（对标 UE 5.9.0 Lumen）

### 1. Sponza 二楼走廊 `2FR`（`-BrickGIHdrShots` EXR 线性亮度均值）

| ROI 区域 | UE 5.9.0 Lumen | 修复前 V1 (`HwVox=0`) | V5 (`HwVox=1`) | **V6 (`HwVox=0`)** | **V6 (`HwVox=1`)** | V6 (`HwVox=1`) 较 V1 提升 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full** | `0.02958` | `0.02728` (92.2%) | `0.02906` (98.3%) | `0.02846` (96.2%) | **`0.02850` (96.4%)** | +4.5% |
| **VaultCeiling（拱顶）** | `0.00281` | `0.00003` (1.1%) | `0.00065` (23.3%) | `0.00048` (17.0%) | **`0.00141` (50.4%)** | **+46×** |
| **LeftWall（左侧砖墙）** | `0.00085` | `0.00001` (1.1%) | `0.00051` (59.5%) | `0.00040` (46.6%) | **`0.00105` (123.6%)** | **+105×** |
| **CorridorFloor（地面）** | `0.00119` | `0.00001` (0.5%) | `0.00053` (44.5%) | `0.00053` (44.4%) | **`0.00172` (144.5%)** | **+172×** |
| **FarBackWall（远端墙）** | `0.03972` | `0.03523` (88.7%) | `0.03673` (92.5%) | `0.03656` (92.0%) | **`0.03657` (92.1%)** | +3.8% |
| **SunlitPillars（受光柱）** | `0.12779` | `0.12148` (95.1%) | `0.12653` (99.0%) | `0.12498` (97.8%) | **`0.12342` (96.6%)** | +1.6% |

### 2. Sponza Case 1 Emissive / AtriumWide / `L_BrickGI_Test` 回归

| 测试场景 / 指标 | UE 5.9.0 Lumen | V4 (`HwVox=1`) | **V6 (`HwVox=1`)** | 结论 |
| :--- | :---: | :---: | :---: | :--- |
| **Sponza Emissive Full** | `0.10139` | `0.21441` (211.5%) | **`0.16131` (159.1%)** | 亚体素覆盖率守恒有效抑制过曝 |
| **Sponza Emissive LeftCurtain** | `0.02261` | `0.06977` (308.6%) | **`0.04827` (213.5%)** | 明显向 Lumen 收敛 |
| **Sponza Emissive UpperArch** | `0.15080` | `0.28414` (188.4%) | **`0.21182` (140.5%)** | 明显向 Lumen 收敛 |
| **Sponza AtriumWide Full / Gallery** | `0.03137` / `0.04682` | 101.1% / 96.2% | **`92.6%` / `85.8%`** | 与 Lumen 接近且接触阴影更锐利 |
| **Cornell Zone 1 BackWall (SM6 / ES31)** | `0.7058` | `0.758` / `0.760` | **`0.778` / `0.783`** | 双端高度一致 |
| **Zone 2 0.5m ThinWall Anti-Leak (SM6 / ES31)** | 无漏光 | `R/B = 0.487` / `0.487` | **`R/B = 0.437` / `0.434`** | **零漏光，较修复前更干净** |

---

## 四、新增/变更 CVar 速查

| CVar | 新默认值 | 说明 |
| :--- | :---: | :--- |
| `r.BrickGI.ScreenTrace` | `1` | 6-step 短距屏幕空间首跳追踪（0=纯 HDDA，1=ScreenTrace + HDDA 回退） |
| `r.BrickGI.RadiosityRays` | `8`（原 `16`） | 每面多反弹射线数（精确 4×2 矩形分层，-45%～-51% Radiosity GPU 耗时） |
| `r.BrickGI.IndirectIntensity` | `1.0` | 物理间接漫反射倍率 |
| `r.BrickGI.SkyIntensity` | `1.0` | 与 UE 5.9.0 Lumen 对齐的天空光 GI 倍率 |

---

## 五、SSAO 必要性 A/B 对比测试（`r.AmbientOcclusionLevels=-1` vs `0`）

由于 UE Deferred 的 `ScreenSpaceAO` 在 `MobileBrickGI` 之前运行（`BasePass → SSAO → ApplyAOToSceneColor → Lights → PrePostProcess(MobileBrickGI)`），SSAO 并不作用于 BrickGI 间接漫反射，而 Spec 007 的 `r.BrickGI.ScreenTrace=1` 已在 BrickGI 内部完成近距接触遮蔽与色溢计算。

### 1. GPU 耗时节省（RTX 5080，1280×720，`DesktopSM6` `ProfileGPU`）

| GPU Pass | SSAO ON（`-1`） | SSAO OFF（`0`） | 节省 |
| :--- | :---: | :---: | :---: |
| `AmbientOcclusionSetup 640×360` | `0.005 ms` | `0`（消除） | `-0.005 ms` |
| `AmbientOcclusionPS 640×360` | `0.020 ms` | `0`（消除） | `-0.020 ms` |
| `AmbientOcclusionPS 1280×720` | `0.026 ms` | `0`（消除） | `-0.026 ms` |
| `DiffuseIndirectComposite (ApplyAOToSceneColor)` | `0.009 ms` | `0`（消除） | `-0.009 ms` |
| **合计节省** | **`0.060 ms`** | **`0.000 ms`** | **`-0.060 ms`（相当于 `FinalGather` 的 77%）** |

> 移动端 `MobileES31` 默认 `r.Mobile.AmbientOcclusion=0`（0 Pass）；开启 `MobileBrickGI` 后无需再启用移动端 GTAO（可省 ~0.6–1.5 ms）。

### 2. 画质差异统计（SSAO OFF vs ON）

| 场景 | 平均亮度变化 | MAD | PSNR | 结论 |
| :--- | :---: | :---: | :---: | :--- |
| **Sponza `2FR`** | `-0.32%` | `0.00012` | **`65.95 dB`** | 肉眼完全一致 |
| **Sponza `AtriumWide`** | `+0.00%` | `0.00002` | **`69.54 dB`** | 像素级一致 |
| **Cornell Box Zone 1** | `-0.52%` | `0.00327` | **`45.22 dB`** | 方块落地接触缝无损失 |
| **Zone 4 Corridor** | `+0.19%` | `0.00141` | **`51.55 dB`** | 肉眼无差异 |

**推荐配置**：在 `Config/DefaultEngine.ini` 中关闭冗余 SSAO：
```ini
r.AmbientOcclusionLevels=0
r.Mobile.AmbientOcclusion=0
```
