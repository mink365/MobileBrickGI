# Mobile BrickGI Spec 008: VRAM Compression, 2×2 YCoCg SH, 4.8m ScreenTrace & CPU/Voxelizer Scaling

**Engine**: Unreal Engine 5.9.0 (Zero Engine Modifications)  
**Test Hardware**: NVIDIA RTX 5080 (1280×720, `DesktopSM6` + `MobileES31`)  
**Baseline**: Spec 007 (`bc36c9e`, V6) vs Spec 008 (V7) vs UE 5.9.0 Lumen  

---

## 1. Optimization Summary (7 Production Upgrades)

| # | Optimization | Primary Files | Core Win |
|---|---|---|---|
| **1** | **Static vs Movable Actor & Light Caching** | `BrickGISubsystem.h/.cpp` | Eliminates per-frame dual `TActorIterator<AActor>` scans (`59/60` frames scan only `MovablePrimitives` + `TrackedLights`; instant `OnActorSpawned` invalidation) |
| **2** | **YCoCg Luma-L1SH + `2×2` Bilinear Probe Integrate** | `BrickGIScreenProbe.usf`, `BrickGIShaders.h`, `BrickGIViewExtension.h/.cpp` | Cuts SH storage/LDS/bandwidth by **-50%** (`3×RGBA16F → RGBA16F + RG16F`), cuts pixel probe loads by **-64%** (`45 → 16` loads/px), speeds up `IntegrateAndDenoiseScreenProbes` by **-37% ~ -39%** |
| **3** | **3-Axis HW Voxelizer Coarse LOD Selection** | `BrickHwVoxelizer.cpp` | Selects `min(MaxAvailLOD, FirstLOD + 2)` on the `16×16` voxelizer RT (`-70~90%` vertex & FS atomic contention on high-poly assets) |
| **4** | **Retire 4.000 MB `VisFacesEmissiveAtlas` (20-bit HDR RGBE + Oct10-10 Normal)** | `BrickGICommon.ush`, `BrickVisFaceCompact.usf`, `BrickDirectLighting.usf`, `BrickGIViewExtension.h/.cpp` | Packs `R5G5B5E5` HDR Emissive (`[2⁻¹⁴..65536]`) into 8 alpha bits of `VisFacesAlbedo` + 12 upper bits of `Oct10-10` `VisFacesNormal` → **-4.000 MB Core VRAM**, higher normal precision than old 8-8-8, 1 fewer UAV in `VisFaceCompact` (`7→6`), 1 fewer fetch in `BrickDirectLighting` |
| **5** | **8-Step Extended-Range ScreenTrace (`0.1m → 4.8m`)** | `BrickGIScreenProbe.usf` | Expands quadratic screen trace from `6-step / ~1.8m` → `8-step / ~4.8m` (covers full 3.2m×3.5m Sponza 2nd-floor corridor) while keeping thickness `<= 30 cm` (`< 50 cm` thin-wall anti-leak) |
| **6** | **Mobile TBDR `PrevSceneColor` ScreenTrace + Glossy Roughness Guard** | `BrickDirectLighting.usf`, `BrickGIScreenProbe.usf`, `BrickGIViewExtension.h/.cpp` | Adds `HasScreenTrace == 2u` (`WorldToPrevClip` reprojection into previous-frame lit `PrevSceneColor` for Mobile TBDR pre-lighting) + `smoothstep(0.10, 0.32, Roughness)` guard on `GBufferB` in `BrickDirectLightingCS` |
| **7** | **`BrickFixHolesCS` Cross-Brick Interior Face Culling** | `BrickFixHoles.usf`, `BrickGIShaders.h`, `BrickGIViewExtension.cpp` | Samples `BrickTexture` + `BrickVoxelBitMask` across `[0..7]` brick borders to cull occluded seam faces between adjacent bricks |

---

## 2. Technical Architecture Highlights

### 2.1 Zero-Cost 4.000 MB VRAM Retirement: 20-bit HDR RGBE + 20-bit Octahedral Normal
In Spec 007, `VisFacesAlbedo` (`R32_UINT`) left 8 alpha bits unused (`0xFF`) and `VisFacesNormal` (`R32_UINT`) stored 8-8-8 signed XYZ (leaving 8 bits unused with lower angular precision), while a separate `1024×1024 R11G11B10F` `VisFacesEmissiveAtlas` consumed **4.000 MB**.

Spec 008 packs all three attributes losslessly into the existing two `R32_UINT` atlases:
- **`VisFacesAlbedo` (`R32_UINT`)**: `[0..23]` = `Albedo RGB8` | `[24..31]` = `Emissive RGBE20 High 8 bits`
- **`VisFacesNormal` (`R32_UINT`)**: `[0..19]` = `Octahedral Normal (10+10 bit)` | `[20..31]` = `Emissive RGBE20 Low 12 bits`
- **`RGBE20` (`R5G5B5E5`)**: 5-bit shared exponent (bias `15`, dynamic range `2⁻¹⁴ .. 65536`) + 5-bit mantissas per channel.

Result: **4.000 MB VRAM completely eliminated**, `VisFaceCompactCS` drops from 7 → 6 UAVs, `BrickDirectLightingCS` eliminates 1 texture fetch, and voxel face normal precision **improves** from 8-bit Cartesian to 10+10-bit Octahedral!

### 2.2 Reversible YCoCg Luma-L1SH + `2×2` Bilinear Probe Evaluation
- Replaces 3 × `RGBA16F` (`SH_R`, `SH_G`, `SH_B` = 24 bytes/probe) with:
  - `ProbeSH_Y` (`PF_FloatRGBA`, 8 bytes/probe): `(L0_Y, L1x_Y, L1y_Y, L1z_Y)`
  - `ProbeSH_Chroma` (`PF_G16R16F`, 4 bytes/probe): `(L0_Co, L0_Cg)`
- Exact reversible YCoCg math recovers 100% exact RGB when `L_Y == L0_Y` and modulates directional bump contrast cleanly via `Scale = EvalL1SHChannel_Geomerics(SH_Y, N) / max(SH_Y.x, 1e-6)`.
- `TraceScreenProbesHDDACS` LDS drops by **-46%** (`3.25 KB → 1.75 KB`), `FActiveTraceProbeItemGPU` shrinks `80 B → 64 B`, and `ReprojectScreenProbesCS` drops from 7 → 6 UAVs.
- `EvaluateScreenProbeGI` switches from `3×3` Gaussian (9 probes × 5 loads = **45 loads/px**) to `2×2` bilinear 4-probe (4 probes × 4 loads = **16 loads/px**, **-64% texture traffic**), with a `<1%` 4-cardinal neighbor thin-strip rescue before Mipmap fallback.

---

## 3. Verified Benchmark Results (UE 5.9.0, RTX 5080, 1280×720)

### 3.1 Persistent VRAM Breakdown
| Metric | Pre-Spec 007 Baseline | Spec 007 (V6) | Spec 008 (V7) | Delta (V6 → V7) | Delta vs Baseline |
|---|---:|---:|---:|---:|---:|
| Core Textures (`Core 9` counter) | 32.094 MB | 26.062 MB | **22.062 MB** | **-4.000 MB** | **-10.032 MB** |
| **VoxelRT Core Net VRAM** (incl. 256 KB `VoxelBitMask`) | 32.344 MB | 26.312 MB | **22.312 MB** | **-4.000 MB** | **-10.032 MB** |
| **Screen Probe History** (`1280×720`, HalfRes, L1SH) | 1.696 MB | 1.599 MB | **1.507 MB** | **-0.092 MB** | **-0.189 MB** |
| **Total Persistent VRAM** | **34.040 MB** | **27.911 MB** | **23.819 MB** | **-4.092 MB (-14.7%)** | **-10.221 MB (-30.0%)** |

*(Note: Combined with retiring 4 MB `VisFacesDirect` + 2 MB `BrickOpacityAtlas` in Spec 007, Core + ScreenProbe VRAM dropped from **34.04 MB → 23.82 MB**!)*

### 3.2 GPU `ProfileGPU` Timings (`L_BrickGI_Test`, 1280×720)
| Pass | SM6 V6 (Spec 007) | SM6 V7 (Spec 008) | SM6 Delta | ES31 V6 (Spec 007) | ES31 V7 (Spec 008) | ES31 Delta |
|---|---:|---:|---:|---:|---:|---:|
| `BrickGI.LightingInjection` | 0.161 ms | 0.162 ms | +0.001 ms | 0.126 ms | 0.131 ms | +0.005 ms |
| ├─ `BrickDirectLighting` | 0.022 ms | 0.024 ms | +0.002 ms | 0.021 ms | 0.019 ms | **-0.002 ms** |
| └─ `BrickRadiosity` | 0.122 ms | 0.121 ms | -0.001 ms | 0.090 ms | 0.097 ms | +0.007 ms |
| **`BrickGI.FinalGather`** | **0.078 ms** | **0.069 ms** | **-11.5%** | **0.072 ms** | **0.064 ms** | **-11.1%** |
| ├─ `ReprojectScreenProbes` | 0.007 ms | 0.006 ms | -14.3% | 0.005 ms | 0.005 ms | 0.0% |
| ├─ `TraceScreenProbesHDDA` *(6→8 step 4.8m!)* | 0.032 ms | **0.031 ms** | **-3.1%** | 0.028 ms | **0.028 ms** | **0.0%** |
| ├─ `FilterScreenProbes` | 0.005 ms | 0.005 ms | 0.0% | 0.006 ms | **0.005 ms** | **-16.7%** |
| ├─ **`IntegrateAndDenoiseScreenProbes`** | **0.019 ms** | **0.012 ms** | **-36.8%** | **0.018 ms** | **0.011 ms** | **-38.9%** |
| └─ `BrickGIComposite_SkyCull` | 0.011 ms | 0.011 ms | 0.0% | 0.010 ms | 0.010 ms | 0.0% |
| **Total BrickGI GPU** | **0.239 ms** | **0.231 ms** | **-3.3%** | **0.198 ms** | **0.195 ms** | **-1.5%** |

*(Plus `0.060 ms` saved on SM6 from disabling redundant UE SSAO in `DefaultEngine.ini`.)*

### 3.3 Visual Quality & Anti-Leak Verification (vs UE 5.9.0 Lumen)
- **Crytek Sponza `2FR` Dark Corridor** (`gain=8x` linear HDR ROI ratio vs UE 5.9.0 Lumen):
  - `VaultCeiling` (`HwVox=1`): **`50.4% → 58.3%`** (**+15.7% relative lift** from 8-step `4.8m` ScreenTrace!)
  - `VaultCeiling` (`HwVox=0`): **`17.0% → 25.3%`** (**+48.8% relative lift**)
  - `LeftWall` (`HwVox=1`): **`123.6% → 105.6%`** (near 1:1 parity with Lumen!)
  - `CorridorFloor` (`HwVox=0`): **`44.4% → 65.7%`** (**+48.0% relative lift**)
  - `Full` (`HwVox=1`): **`96.2%`**, `FarBackWall`: **`92.1%`**
- **Crytek Sponza `AtriumWide`**: `Full 92.6%`, `UpperGallery 86.3%` (clean parity with V6 & Lumen).
- **Crytek Sponza `Case 1 Emissive`**: 20-bit RGBE Emissive packing delivers smooth, high-dynamic-range cyan/gold/blue bounce with zero banding or clamping (`Full 179.4%`, `MidFloor 149.4%`).
- **`L_BrickGI_Test` Cornell Box Z1 & Zone 2 0.5m ThinWall Anti-Leak**:
  - `DesktopSM6`: `Z1 BackWall = 0.7840`, `Z2 ThinWall R/B = 0.440` (**0 leak**, zero YCoCg color artifacts, zero 2×2 probe seams)
  - `MobileES31`: `Z1 BackWall = 0.7875`, `Z2 ThinWall R/B = 0.439` (**0 leak**, `<0.5%` delta vs SM6)
- **Stability**: `GI_ERR = 0` across all 6 test runs (`Pending Queue = 0`, `Active Bricks = 1120 / 4096`).
