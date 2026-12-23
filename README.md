# MobileBrickGI

> A **zero-engine-modification**, pure dynamic voxel Global Illumination (GI) plugin for **Unreal Engine 5.8 / 5.9**, engineered for **Mobile (`PCD3D_ES3_1` / Vulkan / iOS Metal ES3.1)** and **Desktop (`PCD3D_SM6`)** open-world games.

`UE 5.8 / 5.9` · `0-Line Engine Mod` · `iPhone 17 Pro Max: 0.831 ms` · `4K OpenWorld: 0.181 ms (ES3.1)` · `VRAM: 9.91 – 20.07 MB`

<table>
  <tr>
    <td width="33.3%" align="center">
      <img src="./Docs/assets/still_cornell_box.png" width="100%" alt="Cornell Box" />
      <br /><sub><strong>Cornell Box</strong> · Multi-Bounce Diffuse GI</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="./Docs/assets/still_sibenik_material_trio.png" width="100%" alt="Sibenik Cathedral Material Trio" />
      <br /><sub><strong>Sibenik Cathedral</strong> · Hybrid Mirror Specular GI</sub>
    </td>
    <td width="33.3%" align="center">
      <img src="./Docs/assets/hero_openworld_4k.png" width="100%" alt="4km x 4km Open World" />
      <br /><sub><strong>4km × 4km Open World</strong> · 0.181 ms (ES3.1)</sub>
    </td>
  </tr>
</table>

## Table of Contents

- [Overview](#overview)
  - [1. Hybrid Voxelization](#1-hybrid-voxelization)
  - [2. Sparse Brick Pool & 2-Level Clipmap](#2-sparse-brick-pool--2-level-clipmap)
  - [3. Unified Lighting & Multi-Bounce Radiosity](#3-unified-lighting--multi-bounce-radiosity)
  - [4. Neural FinalGather, VBAO & Hybrid Specular GI](#4-neural-finalgather-vbao--hybrid-specular-gi)
- [Results](#results)
  - [4K Open World (ES3.1, 24/24 Views)](#4k-open-world-l_openworld_4k_brickgi-es31-2424-views)
  - [Real-Device iPhone 17 Pro Max (iOS Metal ES3.1)](#real-device-iphone-17-pro-max-ios-metal-es31)
- [Installation & Quick Start](#installation--quick-start)
- [Console Variables (CVars)](#console-variables-cvars)
- [Show Off](#show-off)
  - [Dynamic GI & Real-Time Updates](#dynamic-gi--real-time-updates)
  - [High-Resolution Renders](#high-resolution-renders)

---

**Companion Benchmark & Technical Reports**: 4km × 4km Open World & Crytek Sponza test levels, automated `ProfileGPU` harness, and Spec 001–027 technical reports → **[mink365/BrickGIProject](https://github.com/mink365/BrickGIProject)**

Computing fully dynamic indirect illumination on mobile GPUs without hardware ray tracing or engine source patches is a tightly constrained systems problem. `MobileBrickGI` computes real-time indirect diffuse, glossy/mirror specular reflections, textured emissive area lights, ambient occlusion, capsule soft shadows, and 2-bounce voxel radiosity strictly inside **Mobile ES3.1 hardware limits** (`≤ 16` SRV, `≤ 8` UAV, no Geometry Shader, no `MultiDrawIndirect`, no 64-bit atomics).

---

## Overview

`MobileBrickGI` is a four-stage dynamic voxel GI pipeline that attaches cleanly through Unreal Engine's public `FSceneViewExtensionBase`, `AddSimpleMeshPass`, `FMeshMaterialShader`, and `FRDGBlackboard` APIs — requiring **zero engine source modifications**.

<p align="center">
  <img src="./Docs/assets/pipeline_architecture.jpg" width="100%" alt="MobileBrickGI 4-Stage Pipeline Architecture" />
  <br /><sub><em>MobileBrickGI 4-stage pipeline architecture</em></sub>
</p>

### 1. Hybrid Voxelization

- **3-Axis Hardware Rasterizer (`r.BrickGI.HwVoxelize 1`)**: Evaluates the full UE Material Graph (per-pixel albedo, normals, emissive textures, `Masked`, `TwoSided`) directly into `8³` Bricks with `0` bytes of CPU→GPU triangle upload; includes a Compute Triangle-AABB fallback (`r.BrickGI.HwVoxelize 0`) for legacy GPUs.
- **1-Dispatch Terrain CS (`0.004 ms`)**: Directly voxelizes `ALandscape` heightfields without mesh draw overhead.
- **GPU-Driven HISM Indirect**: Per-brick AABB culling + single-pass batched `DrawIndexedIndirect` for dense instanced foliage (`DrawCall -97.5%`).

### 2. Sparse Brick Pool & 2-Level Clipmap

- **Far (`4m/brick`) + Near (`2m/brick`, `34 KB`) Toroidal Clipmaps**: Supports seamless open-world traversal with **O(1) LRU eviction** and IGN cascade dithering.
- **20-bit HDR RGBE + Oct10-10 Normal Packing**: Paired with an `R16_UINT` indirection atlas (`33.80 MB → 20.07 MB` Standard / **`9.91 MB`** `LOWMEM`, **`-70.7%` VRAM**).
- **5-Level Hierarchical Bitmask**: Enables branch-minimized integer bitmask traversal (`Macro → Brick → Sub-Brick → Voxel`).

### 3. Unified Lighting & Multi-Bounce Radiosity

- **8-Lane Unified Lighting (`Radiosity -77.7%`)**: Evaluates directional sun/sky, emissive surfaces, and up to **64 dynamic lights via Per-Brick RIS** (`2.81×–3.07×`).
- **2-Bounce 6-Face Anisotropic Radiosity**: Runs with **Async VisFace Page Reclaim (`0.002 ms`)** and 6-face directional opacity + depth-tilt normal offsets isolating **`0.5m` thin walls** under strong exterior light.

### 4. Neural FinalGather, VBAO & Hybrid Specular GI

- **17D Neural Latent Probes & 3× FP16 KPCN**: Screen-space **Adaptive Probes** (`≤ 6` UAV) trace **5-level Integer Bitmask HDDA** + **8-Ray Folded-vMF MIS**, compress into **17D Neural Latent Probes**, and denoise with a **3× FP16 KPCN** kernel.
- **Unified Screen-Space Composite**: Combines **4-Quadrant VBAO**, **64-Capsule Tile Soft Shadows**, and **On-Demand Hybrid Mirror Specular GI**.

---

## Results

### 4K Open World (`L_OpenWorld_4K_BrickGI`, ES3.1, 24/24 Views)

| Metric | GPU / CPU Cost | Highlights |
| :--- | :---: | :--- |
| **`MobileBrickGI` Total GPU** (avg / med / max) | **`0.181 / 0.182 / 0.197 ms`** | Full 4km × 4km open world on ES3.1 |
| **`VoxelizeAndCompact` GPU** | **`0.055 ms`** | Terrain CS (`0.004 ms`) + HISM Indirect (`0.002 ms`) |
| **GameThread `scan` (med)** | **`0.018 ms`** | Event-driven invalidation (`-96.0%`) |
| **RenderThread `avgPrims` scanned** | **`500` prims** | `32×32` static spatial grid (`-91.7%`) |

### Real-Device iPhone 17 Pro Max (iOS Metal ES3.1)

| Profile | GPU Time (Sponza / Test) | Resident VRAM | Notes |
| :--- | :---: | :---: | :--- |
| **Hybrid Mirror (`HybridMirror08_75`)** | **`0.974 ms`** | `20.07 MB` | On-demand glossy/mirror specular + 17D Neural + KPCN |
| **Pure Neural (`PureNeural_75`)** | **`0.831 ms`** | **`9.91 MB`** (`LOWMEM`) | `-70.7%` VRAM, 87-round locked-clock `0` Ensure |
| **Steady-State Mobile (`N16_I`)** | **`0.481 ms`** | `9.91 MB` | Sub-0.5ms mobile GI budget |

---

## Installation & Quick Start

1. Add `MobileBrickGI` as a Git submodule under your UE 5.8 / 5.9 project's `Plugins/` directory:
   ```bash
   git submodule add https://github.com/mink365/MobileBrickGI.git Plugins/MobileBrickGI
   ```
2. Enable `"MobileBrickGI"` in your `.uproject` file and build (`Development Editor` / `Development`).
3. Tune for your target scene via `DefaultEngine.ini` or runtime console:
   - **Open World (Mobile ES3.1)**: `r.BrickGI.VoxelSizeCm 50.0` · `r.BrickGI.HalfRes 1` · `r.BrickGI.QualityTier 1`
   - **Architectural / Indoor Showcase**: `r.BrickGI.VoxelSizeCm 25.0` · `r.BrickGI.SpecularGI 1` · `r.BrickGI.NeuralMirrorMaxRoughness 0.08`

---

## Console Variables (CVars)

| Category | CVar | Default | Description |
| :--- | :--- | :---: | :--- |
| **Core** | `r.BrickGI.Enable` | `1` | Enable / disable MobileBrickGI |
| **Core** | `r.BrickGI.QualityTier` | `-1` | Quality preset (`0`=Low `<0.09ms`, `1`=Medium, `2`=High, `3`=Ultra, `-1`=Manual) |
| **Voxelization** | `r.BrickGI.HwVoxelize` | `1` | `1` = Zero-engine-mod 3-Axis HW Rasterizer, `0` = Compute Triangle-AABB |
| **Voxelization** | `r.BrickGI.VoxelSizeCm` | `50.0` | Far voxel size in cm (`25.0` recommended for architectural scenes like Sponza) |
| **Lighting** | `r.BrickGI.Radiosity` | `1` | Multi-bounce 6-face voxel radiosity (8-Lane Unified Lighting) |
| **FinalGather** | `r.BrickGI.NeuralProbe` | `1` | 17D Neural Latent Probes + 8-Ray Folded-vMF MIS |
| **FinalGather** | `r.BrickGI.NeuralKPCN` | `1` | 3× FP16 KPCN spatial-temporal denoising filter |
| **FinalGather** | `r.BrickGI.AdaptiveProbes` | `0` | Mobile-friendly Adaptive Screen Probes (`+25%` adaptive slots, `≤ 6` UAV) |
| **Specular** | `r.BrickGI.SpecularGI` | `1` | On-Demand Hybrid Mirror Specular GI |
| **Specular** | `r.BrickGI.NeuralMirrorMaxRoughness` | `0.08` | Roughness threshold for mirror-grade specular ray tracing |
| **Performance** | `r.BrickGI.HalfRes` | `1` | Half-resolution screen probe integration + bilateral upsample |
| **Performance** | `r.BrickGI.QuarterRate` | `1` | Quarter-rate temporal probe update schedule for mobile GPU budgets |
| **Diagnostics** | `r.BrickGI.DebugView` | `0` | `0`=Final, `1`=IndirectOnly, `2`=Voxel6Face, `3`=ProbeAtlas, `4`=DirectOnly, `5`=VoxelNormal, `6`=HDDAHeatmap |
| **Diagnostics** | `BrickGI.DumpStats` | *(cmd)* | Print VRAM footprint, active bricks/pages, clipmap state, and active CVars |

---

## Show Off

### Dynamic GI & Real-Time Updates

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./Docs/assets/cornell_dynamic_gi.gif" width="100%" alt="Cornell Box Dynamic GI" />
      <br />
      <strong>Cornell Box · Dynamic Light &amp; Multi-Bounce Color Bleed</strong><br />
      <sub>Real-time moving light driving 2-bounce 6-face voxel radiosity and dynamic red/green wall color bleeding.</sub>
    </td>
    <td width="50%" align="center">
      <img src="./Docs/assets/sibenik_dynamic_light.gif" width="100%" alt="Sibenik Nave Dynamic Light" />
      <br />
      <strong>Sibenik Nave · Sweeping Dynamic Light &amp; Hero Trio</strong><br />
      <sub>Real-time moving light across the Gothic nave and hero sculptures with temporally stable diffuse bounce and thin-wall anti-leak.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./Docs/assets/sibenik_arealight.gif" width="100%" alt="Sibenik Textured Emissive Area Light" />
      <br />
      <strong>Sibenik Cathedral · Textured Emissive Area Light</strong><br />
      <sub>Zero-GS 3-axis HW rasterizer evaluates full UE Material Graphs directly into <code>8³</code> Bricks for colored indirect bounce and glossy reflections.</sub>
    </td>
    <td width="50%" align="center">
      <img src="./Docs/assets/sibenik_material_trio.gif" width="100%" alt="Sibenik Material Trio Specular GI" />
      <br />
      <strong>Sibenik Material Trio · Hybrid Mirror Specular GI</strong><br />
      <sub>Multi-roughness specular GI across chrome sphere, glossy jade Dragon, golden Buddha, and rough mirror wall via 17D Neural Probes + KPCN.</sub>
    </td>
  </tr>
</table>

### High-Resolution Renders

<table>
  <tr>
    <td width="50%" align="center">
      <img src="./Docs/assets/still_sibenik_material_trio.png" width="100%" alt="Sibenik Material Trio High-Res Still" />
      <br />
      <strong>Material Trio · On-Demand Hybrid Mirror Specular GI</strong><br />
      <sub>Mirror-grade chrome reflections, glossy jade &amp; gold micro-roughness, and diffuse multi-bounce GI in a unified pipeline.</sub>
    </td>
    <td width="50%" align="center">
      <img src="./Docs/assets/still_sibenik_arealight.png" width="100%" alt="Sibenik Textured Area Light High-Res Still" />
      <br />
      <strong>Textured Emissive Area Light · Full Material Graph</strong><br />
      <sub>Per-pixel emissive textures, albedo, normals, <code>Masked</code>, and <code>TwoSided</code> evaluated with <code>0</code> CPU triangle upload.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="./Docs/assets/hero_emissive_materials.png" width="100%" alt="Emissive Materials Multi-Bounce GI" />
      <br />
      <strong>Emissive Materials · 2-Bounce 6-Face Radiosity</strong><br />
      <sub>Purely dynamic emissive surfaces driving multi-bounce color bleeding with zero precomputed lightmaps or probes.</sub>
    </td>
    <td width="50%" align="center">
      <img src="./Docs/assets/hero_openworld_4k.png" width="100%" alt="4km x 4km Open World" />
      <br />
      <strong>4km × 4km Open World · <code>0.181 ms</code> Total GPU (ES3.1)</strong><br />
      <sub><code>5,748</code> StaticMesh prims, 4km <code>ALandscape</code>, 31 HISMs via 2-level toroidal clipmap &amp; GPU-Driven HISM Indirect.</sub>
    </td>
  </tr>
</table>
