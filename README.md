# MobileBrickGI

A **zero-engine-modification** pure dynamic voxel Global Illumination (GI) plugin for **Unreal Engine 5.8** targeting both **Mobile (`PCD3D_ES3_1` / Vulkan / Metal)** and **Desktop (`PCD3D_SM6`)** shading paths.

> Companion benchmark project, Crytek Sponza & Cornell/ThinWall/Dynamic test levels, automated `ProfileGPU` harness, and full Spec 001–006 experiment reports: **[mink365/BrickGIProject](https://github.com/mink365/BrickGIProject)**

---

## Key Capabilities

- **Zero Engine Source Modifications**: Integrates cleanly via UE 5.8 public `FSceneViewExtensionBase`, `AddSimpleMeshPass`, `FMeshMaterialShader`, named `FMeshPassProcessor` (`EMeshPass::Num`), and RDG Compute/Raster passes.
- **Zero-GS 3-Axis Hardware Rasterization Voxelizer (`r.BrickGI.HwVoxelize 1`)**:
  - Evaluates the **full UE Material Graph** (per-pixel BaseColor textures, NormalMap, WPO, `Masked` AlphaTest cutouts, `TwoSided` foliage/curtains, Legacy PBR on ES3.1 & Substrate PBR on SM6) inside a single `AddSimpleMeshPass` with 1 UAV (`RWBuffer<uint>`).
  - **0 bytes** CPU→GPU triangle upload (no `bAllowCPUAccess` required); automatically recovers from UE5 on-demand material shader compilation.
  - Also includes fallback Compute Triangle-AABB voxelizer (`r.BrickGI.HwVoxelize 0`) for legacy devices without FS UAV atomics.
- **VoxelRT-Inspired Integer Bitmask HDDA (`r.BrickGI.HDDAOpt 1`)**:
  - 5-level bitmask traversal (`BrickGroupBitMask` → `BrickTexture` → `BrickBitMask` → `256 KB` 4×4×4 leaf `BrickVoxelBitMask`) with branchless integer stepping and `0.5m` thin-wall anti-leak isolation.
- **Multi-Bounce Brick Radiosity (`r.BrickGI.Radiosity 1`)**:
  - Amortized round-robin + newly-voxelized brick direct lighting & cosine-weighted hemisphere multi-bounce radiosity in compact 6-face visible-face atlas pages.
- **World-Space Pre-Convolved Octahedral + Mobile Adaptive Screen Probes (`r.BrickGI.Octa 1`, `r.BrickGI.AdaptiveProbes 1`)**:
  - `O(N+M)` SH3 tree reduction → `6×6+1px` Octahedral irradiance expansion (`r.BrickGI.OctaSHConv 1`) + `2×2` stochastic 1-probe integration (`r.BrickGI.OctaStochastic 1`).
  - Mobile-friendly Lumen-style Adaptive Screen Probes using 100% 1D buffer atomics (`≤ 6` UAVs) + `DispatchIndirect` (`0.009–0.014 ms` total across 3 passes).

---

## Verified Performance Highlights (1280×720, UE 5.8.4)

| Benchmark | `MobileES31` | `DesktopSM6` |
| :--- | :--- | :--- |
| Crytek Sponza (262k tris, 25 PBR mats, `25 cm` voxels) — Active Voxelization (`k=15` bricks/frame) | **`0.554 ms`** (`-28.8%` vs Compute) | **`0.543 ms`** (`-36.8%` vs Compute) |
| Dynamic Moving Objects (`L_BrickGI_Test` Zone 3) — Live Re-Voxelization | **`0.034 ms`** (`-46.0%` vs Compute) | **`0.049 ms`** (`-31.0%` vs Compute) |
| Crytek Sponza Steady-State FinalGather (`Octa + SHConv + Stochastic + Adaptive`) | **`0.156 ms`** | **`0.163 ms`** |

---

## Installation

1. Clone or add this repository as a Git submodule under your UE 5.8 project's `Plugins/` directory:
   ```bash
   git submodule add https://github.com/mink365/MobileBrickGI.git Plugins/MobileBrickGI
   ```
2. Enable `"MobileBrickGI"` in your `.uproject` file and build your project (`Development Editor` / `Development`).

---

## Key Console Variables (CVars)

| CVar | Default | Description |
| :--- | :--- | :--- |
| `r.BrickGI.Enable` | `1` | Enable / disable MobileBrickGI |
| `r.BrickGI.HwVoxelize` | `0` | `0` = Compute Triangle-AABB, `1` = Zero-engine-mod 3-Axis HW Rasterization Voxelizer |
| `r.BrickGI.VoxelSizeCm` | `50.0` | Voxel edge size in cm (`25.0` recommended for architectural scenes like Sponza) |
| `r.BrickGI.HDDAOpt` | `1` | Integer bitmask + 256 KB leaf-mask HDDA |
| `r.BrickGI.Radiosity` | `1` | Multi-bounce voxel radiosity |
| `r.BrickGI.Octa` | `0` | `1` = World-space pre-convolved 8×8 Octahedral irradiance probes |
| `r.BrickGI.OctaSHConv` | `0` | `1` = SH3 tree-reduction → Octa irradiance expansion |
| `r.BrickGI.OctaStochastic` | `0` | `1` = Lumen-style 2×2 stochastic 1-probe integration |
| `r.BrickGI.AdaptiveProbes` | `0` | `1` = Mobile-friendly Adaptive Screen Probes (+25% adaptive slots) |
| `r.BrickGI.HalfRes` | `1` | `1` = Half-res screen probe integration + bilateral upsample |
| `r.BrickGI.DebugView` | `0` | `0`=Final, `1`=IndirectOnly, `2`=Voxel6FaceLighting, `3`=ProbeAtlas, `4`=DirectOnly, `5`=VoxelNormal, `6`=HDDAHeatmap |
| `BrickGI.DumpStats` | (cmd) | Print core VRAM, active bricks, pages, and CVar state |
