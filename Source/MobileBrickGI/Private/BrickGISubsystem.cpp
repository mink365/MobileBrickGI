#include "BrickGISubsystem.h"
#include "MobileBrickGI.h"
#include "BrickGIViewExtension.h"
#include <algorithm>
#include "Engine/World.h"
#include "HAL/PlatformTime.h"
#include "Misc/Crc.h"
#include "Engine/StaticMesh.h"
#include "StaticMeshResources.h"
#include "Components/StaticMeshComponent.h"
#include "Components/SkeletalMeshComponent.h"
#include "Components/InstancedStaticMeshComponent.h"
#include "Components/HierarchicalInstancedStaticMeshComponent.h"
#include "CollisionQueryParams.h"
#include "Components/DirectionalLightComponent.h"
#include "Components/PointLightComponent.h"
#include "Components/SpotLightComponent.h"
#include "Components/RectLightComponent.h"
#include "Components/SkyLightComponent.h"
#include "Materials/MaterialInterface.h"
#include "Engine/Texture2D.h"
#include "GameFramework/PlayerController.h"
#include "Camera/PlayerCameraManager.h"
#include "EngineUtils.h"
#include "LandscapeProxy.h"

#if WITH_EDITOR
#include "Editor.h"
#include "LevelEditorViewport.h"
#endif

TAutoConsoleVariable<int32> CVarBrickGIEnable(
	TEXT("r.BrickGI.Enable"), 1,
	TEXT("Enable/disable Mobile BrickGI (0=Off, 1=On)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIRadiosity(
	TEXT("r.BrickGI.Radiosity"), 1,
	TEXT("Enable multi-bounce Brick Radiosity (0=1-Bounce Direct Only, 1=Multi-Bounce)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIQuarterRate(
	TEXT("r.BrickGI.QuarterRate"), 1,
	TEXT("Update 1 of 4 Screen Probes per 2x2 virtual group per frame (SIGGRAPH 2024 p.25)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIDebugView(
	TEXT("r.BrickGI.DebugView"), 0,
	TEXT("0=FinalComposite, 1=IndirectGIOnly, 2=Voxel6FaceLighting, 3=ScreenProbeAtlas, 4=DirectOnly(NoGI), 5=Voxel6FaceNormal, 6=HDDAItersHeatmap"), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIBricksPerFrame(
	TEXT("r.BrickGI.BricksPerFrame"), 15,
	TEXT("Max dirty bricks voxelized per frame (SIGGRAPH 2024 default k=15)."), ECVF_Default);

TAutoConsoleVariable<int32> CVarBrickGILightingBricksPerFrame(
	TEXT("r.BrickGI.LightingBricksPerFrame"), 32,
	TEXT("Max bricks updated for DirectLighting + Radiosity per frame."), ECVF_Default);

TAutoConsoleVariable<int32> CVarBrickGIRadiosityRays(
	TEXT("r.BrickGI.RadiosityRays"), 8,
	TEXT("Cosine-weighted hemisphere HDDA rays per visible voxel face for multi-bounce radiosity (default 8 = exact 4x2 stratified)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<float> CVarBrickGIIndirectIntensity(
	TEXT("r.BrickGI.IndirectIntensity"), 1.0f,
	TEXT("Multiplier for BrickGI indirect diffuse irradiance."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<float> CVarBrickGISkyIntensity(
	TEXT("r.BrickGI.SkyIntensity"), 1.0f,
	TEXT("Multiplier for SkyLight GI evaluation (1.0 = physical parity with UE Lumen EvaluateSkyRadiance)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<float> CVarBrickGIVoxelSizeCm(
	TEXT("r.BrickGI.VoxelSizeCm"), 50.0f,
	TEXT("Voxel edge size in cm (default 50.0 = 0.5m per SIGGRAPH 2024)."), ECVF_Default);

TAutoConsoleVariable<float> CVarBrickGITemporalAlpha(
	TEXT("r.BrickGI.TemporalAlpha"), 0.08f,
	TEXT("Temporal accumulation blend factor for screen-space indirect GI."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIForceReset(
	TEXT("r.BrickGI.ForceReset"), 0,
	TEXT("Set to 1 to force a full BrickGI reset and re-voxelization."), ECVF_Default);

TAutoConsoleVariable<int32> CVarBrickGIHDDAOpt(
	TEXT("r.BrickGI.HDDAOpt"), 1,
	TEXT("0=Baseline SIGGRAPH 2024 3D Opacity+FloatDiv HDDA, 1=VoxelRT Integer-Bitmask+256KB 64-bit Leaf VoxelBitMask HDDA."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIL1SH(
	TEXT("r.BrickGI.L1SH"), 1,
	TEXT("0=Isotropic scalar Screen Probe irradiance, 1=Brixelizer-inspired L1 SH directional Screen Probes (Geomerics non-linear anti-ringing)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIHalfRes(
	TEXT("r.BrickGI.HalfRes"), 1,
	TEXT("0=Full-res Screen Probe Integrate & TemporalDenoise, 1=Half-res (-75% pixels/VRAM) + Full-res 2x2 depth/normal bilateral upsample."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIOcta(
	TEXT("r.BrickGI.Octa"), 0,
	TEXT("0=Scalar/L1SH Screen Probes, 1=Direction-level 8x8 per-probe radiance atlas (Spec 004): direction-level temporal + spatial filtering and cos-weighted per-pixel-normal gather. Forces L1SH off."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<float> CVarBrickGIOctaTemporalAlpha(
	TEXT("r.BrickGI.OctaTemporalAlpha"), 0.14f,
	TEXT("Temporal accumulation weight for world-space pre-convolved Irradiance Octahedron probes (matches scalar probe alpha 0.14)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIOctaSHConv(
	TEXT("r.BrickGI.OctaSHConv"), 0,
	TEXT("Spec 004 Lumen-inspired opt: 0=direct 64-ray cosine convolution per 8x8 texel, 1=O(N+M) SH3 tree reduction -> 6x6+1px Octa irradiance expansion."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIOctaStochastic(
	TEXT("r.BrickGI.OctaStochastic"), 0,
	TEXT("Spec 004 Lumen-inspired opt: 0=deterministic 3x3 (<=9-tap) Octa integrate, 1=Lumen-style 2x2 stochastic 1-probe (1-tap) Octa integrate."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIAdaptiveProbes(
	TEXT("r.BrickGI.AdaptiveProbes"), 0,
	TEXT("Spec 005 Lumen-inspired Mobile Adaptive Screen Probes: 0=uniform 80x45 grid only, 1=reserve +25% adaptive slots below uniform atlas via 1D buffer atomics + DispatchIndirect."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIUniformSampling(
	TEXT("r.BrickGI.UniformSampling"), 0,
	TEXT("Diagnostic (Spec 004): 1 = scalar Screen Probes trace with uniform hemisphere sampling + explicit cosine weights instead of cosine importance sampling."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIHwVoxelize(
	TEXT("r.BrickGI.HwVoxelize"), 0,
	TEXT("Spec 006: 0=Compute Triangle-AABB voxelizer, 1=Zero-engine-mod 3-Axis Hardware Rasterization voxelizer (full UE Material Graph, zero CPU vertex copy)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIHalfProbeRays(
	TEXT("r.BrickGI.HalfProbeRays"), 0,
	TEXT("Mobile GPU opt: 0=64 rays/probe (8x8), 1=32 rays/probe (8x4, single 32-lane Apple GPU SIMDGroup -> -50% probe HDDA trace cost)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGILightingUpdateInterval(
	TEXT("r.BrickGI.LightingUpdateInterval"), 1,
	TEXT("Steady-state voxel LightingInjection frame interval: 1=every frame, 2=every 2nd frame (newly voxelized bricks still light immediately)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGITileComposite(
	TEXT("r.BrickGI.TileComposite"), 0,
	TEXT("Engine TBDR merge (opt-in, requires engine hook): 0=standalone BrickGIComposite pass, 1=merge BrickGIComposite into Mobile Deferred LightingAndFog tile RenderPass."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGICompositeSkyCull(
	TEXT("r.BrickGI.CompositeSkyCull"), 1,
	TEXT("TileComposite=1 or standalone Composite: 0=full-screen BrickGIComposite (no depth test), 1=hardware Early-Z cull of sky pixels (DeviceZ <= 1e-6)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGICompositeFastPath(
	TEXT("r.BrickGI.CompositeFastPath"), 1,
	TEXT("Half-Res BrickGIComposite upsample: 0=4-tap depth-bilateral on all pixels, 1=GatherRed 1-tap bilinear fast path on flat regions + 4-tap fallback on edges."), ECVF_RenderThreadSafe);


TAutoConsoleVariable<int32> CVarBrickGIAdaptiveLightingInterval(
	TEXT("r.BrickGI.AdaptiveLightingInterval"), 1,
	TEXT("When the camera is static AND no brick was newly voxelized, multiply LightingUpdateInterval by this factor (radiosity converges slower but the 2.0 ms LightingInjection pass runs less often). 1=off."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIStaticCameraFrames(
	TEXT("r.BrickGI.StaticCameraFrames"), 24,
	TEXT("Frames without camera movement before the renderer is treated as static for r.BrickGI.AdaptiveLightingInterval."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIAdaptiveChangeHoldUpdates(
	TEXT("r.BrickGI.AdaptiveChangeHoldUpdates"), 30,
	TEXT("After a geometry (re-voxelize/clear) or light/sky change, keep the normal relight interval until every active brick got this many more round-robin updates (30 = matches baseline convergence in -BrickGIAdaptiveDynTest). 0 = camera-only gate (legacy)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIScreenTrace(
	TEXT("r.BrickGI.ScreenTrace"), 1,
	TEXT("Spec 007/008: 1=enable screen-space first-hit trace before HDDA (Desktop current SceneColor + Mobile TBDR PrevSceneColor)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIScreenTraceQuality(
	TEXT("r.BrickGI.ScreenTraceQuality"), 0,
	TEXT("Spec 011 (on-demand): 0=8-step 4.8m mobile fast ScreenTrace (default), 1=16-step 10.0m + 2-step binary refinement for long-range precision."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGISpecularGI(
	TEXT("r.BrickGI.SpecularGI"), 0,
	TEXT("Spec 011 (on-demand): 0=Off (0 ms, 0 VRAM), 1=Half-Res Dynamic Rough/Glossy Specular GI (GGX ScreenTrace + VoxelRT HDDA + EnvBRDF additive composite)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<float> CVarBrickGISpecularIntensity(
	TEXT("r.BrickGI.SpecularIntensity"), 1.0f,
	TEXT("Spec 011: Indirect glossy specular reflection intensity multiplier when r.BrickGI.SpecularGI=1."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<float> CVarBrickGISpecularMaxRoughness(
	TEXT("r.BrickGI.SpecularMaxRoughness"), 0.45f,
	TEXT("Spec 011: Roughness cutoff above which specular reflection tracing is skipped (0.45 matches Lumen glossy cutoff, skips matte/rough walls)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIQualityTier(
	TEXT("r.BrickGI.QualityTier"), -1,
	TEXT("Spec 011 one-switch scalability preset: -1=Manual CVars (default), 0=Mobile Low/Mid 60FPS, 1=Mobile High/Flagship, 2=PC/Ultra (+10m ScreenTrace + SpecularGI)."), ECVF_Default);

TAutoConsoleVariable<int32> CVarBrickGIPoolPreset(
	TEXT("r.BrickGI.PoolPreset"), 0,
	TEXT("Pack 5 scalable GPU pool VRAM preset: 0=Standard (4096 bricks, 1024x1024 VisFaces = 15.56 MB core), 1=Mobile Low (2048 bricks, 1024x512 VisFaces = 8.31 MB core, saves -7.25 MB VRAM)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGINeuralProbe(
	TEXT("r.BrickGI.NeuralProbe"), 0,
	TEXT("Spec 012: 0=Legacy Scalar/L1SH/Octa probes (default), 1=17D Neural Directional Latent Probe + Micro-KPCN Denoiser + SO(3)-Invariant Neural Diffuse/Specular Decoder."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIProbeRayCount(
	TEXT("r.BrickGI.ProbeRayCount"), 0,
	TEXT("Spec 012: Neural probe ray count per active probe (0=Auto [16], 32=1 probe/SIMD, 16=2 probes packed/SIMD, 8=4 probes packed/SIMD -> 100% 32-lane SIMD utilization)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGINeuralKPCN(
	TEXT("r.BrickGI.NeuralKPCN"), 1,
	TEXT("Spec 012 (when NeuralProbe=1): 1=Enable trained Probe-Space Micro-KPCN Spatial MLP (8->8->2) + Temporal Gate MLP (6->8->3), 0=Analytical bilateral/heuristic ablation fallback."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGINeuralSpecular(
	TEXT("r.BrickGI.NeuralSpecular"), 1,
	TEXT("Spec 012 (when NeuralProbe=1 & SpecularGI=1): 1=Decode zero-extra-raytrace Roughness-adaptive Glossy Specular GI directly from 3x3 LDS Neural Probes (skips TraceBrickGISpecularCS), 0=Legacy Specular raytrace."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<float> CVarBrickGINeuralMirrorMaxRoughness(
	TEXT("r.BrickGI.NeuralMirrorMaxRoughness"), 0.10f,
	TEXT("Spec 012.5 Hybrid Mirror Specular (when NeuralProbe=1 & NeuralSpecular=1): tiles containing pixels with Roughness <= this threshold run compact indirect-dispatched ScreenTrace + self-hit-free VoxelRT HDDA smoothly blended into Model C Neural Specular (default 0.10 = true mirrors/chrome/water only, -26% to -28% faster than Legacy RT on Sponza Case 4, 0.000 ms on matte scenes; 0=pure zero-RT Model C)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGINeuralGuidedSampling(
	TEXT("r.BrickGI.NeuralGuidedSampling"), 1,
	TEXT("Pack 6 P0-1: 1=Unbiased Folded-Hemisphere vMF + CosineMixed stratified defensive MIS guided by previous/neighbor 2x2 L1 direction (stabilizes 8-Ray spikes & slashes doorway variance), 0=legacy CosineMixed only."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIReclaimVisFacePages(
	TEXT("r.BrickGI.ReclaimVisFacePages"), 1,
	TEXT("Pack 6 P0-3: 1=Async non-blocking GPU readback of BrickPageCursor reclaims unused tail VisFace pages (3x-4x higher scene brick capacity at 0 extra VRAM & shrinks MaxLightingFaces!), 0=off."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<float> CVarBrickGISpecularSkyScale(
	TEXT("r.BrickGI.SpecularSkyScale"), 1.0f,
	TEXT("Pack 6 P0-5: Independent sky-reflection exposure multiplier for Specular/Mirror GI sky fallback (leaves Diffuse GI & Indoor Radiosity untouched)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIMaxSceneLights(
	TEXT("r.BrickGI.MaxSceneLights"), 16,
	TEXT("Spec 015 (Pack 8): Maximum active dynamic scene lights injected into BrickGI (1..64; default 16 for backward compatibility, raise to 64 with PerBrickLightCulling + StochasticDirectLights)."), ECVF_Default);

TAutoConsoleVariable<int32> CVarBrickGIPerBrickLightCulling(
	TEXT("r.BrickGI.PerBrickLightCulling"), 1,
	TEXT("Spec 015 (Pack 8): 1=Compute exact 64-bit Per-Brick Light Culling Mask (AABB vs Attenuation Sphere) so BrickDirectLighting skips non-overlapping lights via firstbitlow."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIStochasticDirectLights(
	TEXT("r.BrickGI.StochasticDirectLights"), 0,
	TEXT("Spec 015 (Pack 8, on-demand): 0=Exact shadow ray per active light in brick, 1=Unbiased 2-sample RIS (mini MegaLights for voxels) keeping shadow rays O(1) even with 64 overlapping local lights."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIShortRangeAO(
	TEXT("r.BrickGI.ShortRangeAO"), 0,
	TEXT("Spec 015 (Pack 8, on-demand): 0=Off (0.000 ms, compiled out), 1=Half-res 2-slice 16-bit Visibility Bitmask Short-Range AO + Bent Normal inside ScreenProbe Integrate."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<float> CVarBrickGIShortRangeAORadius(
	TEXT("r.BrickGI.ShortRangeAORadius"), 60.0f,
	TEXT("Spec 015 (Pack 8): World-space radius in cm for Visibility Bitmask Short-Range AO (targets <0.6m micro-contact shadows below the 16x16 probe grid)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<float> CVarBrickGIShortRangeAOIntensity(
	TEXT("r.BrickGI.ShortRangeAOIntensity"), 1.0f,
	TEXT("Spec 015 (Pack 8): Strength of Visibility Bitmask Short-Range AO modulation [0..2]."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIHwVoxDominantAxis(
	TEXT("r.BrickGI.HwVoxDominantAxis"), 1,
	TEXT("Spec 016 (Pack 9): 1=Dominant-axis early discard before material evaluation + CPU flat-AABB axis pruning in 3-Axis HW Voxelizer (-40% to -60% atomics/material cost), 0=legacy 3-axis full eval."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIFoliageTranslucency(
	TEXT("r.BrickGI.FoliageTranslucency"), 1,
	TEXT("Spec 016 (Pack 9): 1=Inject TwoSidedFoliage/Subsurface backlit transmission flag (0 B extra VRAM) for dynamic foliage & curtain translucency GI, 0=off."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIComputeComposite(
	TEXT("r.BrickGI.ComputeComposite"), 0,
	TEXT("Spec 016 (Pack 9, on-demand): 0=Pixel Shader composite (default), 1=2x2 Quad-Shared LDS Compute Composite (-75% half-res bilateral depth fetches + wave-uniform matte skip when SceneColor supports UAV)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGICompositeTileSplit(
	TEXT("r.BrickGI.CompositeTileSplit"), 0,
	TEXT("Spec 016 (Pack 9, on-demand): 0=Single full-screen PS (default), 1=Glossy-Tile Split PS routing matte 16x16 tiles to low-register DiffuseOnly PS (2x mobile occupancy) and glossy tiles to Specular PS."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIMiniHZB(
	TEXT("r.BrickGI.MiniHZB"), 0,
	TEXT("Spec 016 (Pack 9, on-demand): 0=Off (default), 1=Single-pass 3-mip Closest-Z Mini-HZB (~0.15 MB transient R16F) accelerating ScreenTrace in Mirror & Specular GI."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIMirrorTemporalReuse(
	TEXT("r.BrickGI.MirrorTemporalReuse"), 0,
	TEXT("Spec 016 (Pack 9, on-demand): 0=Full-rate per-frame Mirror trace (default), 1=Parallax-aware Virtual Reflection Motion Vectors + 50% Checkerboard alternating Mirror trace (-45% MirrorTrace cost)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIAsyncComputeLighting(
	TEXT("r.BrickGI.AsyncComputeLighting"), 0,
	TEXT("Spec 016 (Pack 9, on-demand): 0=Graphics queue (default), 1=Dispatch Stage 2 BrickGI.LightingInjection on AsyncCompute queue overlapping Graphics work."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGITranslucencyVolumeGI(
	TEXT("r.BrickGI.TranslucencyVolumeGI"), 0,
	TEXT("Spec 016 (Pack 9, on-demand): 0=Off (0 B VRAM), 1=64 KB (32x32x16 R11G11B10F) camera-centered 3D multi-bounce GI volume for Volumetric Fog & Translucent surfaces (DebugView=7 visualizes)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<float> CVarBrickGITranslucencyVolumeExtentCm(
	TEXT("r.BrickGI.TranslucencyVolumeExtentCm"), 1600.0f,
	TEXT("Spec 016 (Pack 9): Half-extent in cm of the 64 KB 3D Translucency/Fog GI volume (default 1600 cm = 32x32x16m coverage)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGICascadeNear(
	TEXT("r.BrickGI.CascadeNear"), 0,
	TEXT("Spec 019 (Pack 12, on-demand): 0=Single world BrickGrid (default), 1=2-Level Clipmap Cascaded BrickGrid adding a 32x32x16 0.5x-voxel near cascade (+34 KB VRAM, shared VisFaces atlas) for 2x indoor precision + 500m+ outdoor reach."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGILRUEviction(
	TEXT("r.BrickGI.LRUEviction"), 1,
	TEXT("Spec 021 (Pack 14): 0=Out-of-range recycle only, 1=Distance + backface-weighted (2.5x) LRU eviction with 30-frame hysteresis when physical pool approaches capacity."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGICascadeNearReserve(
	TEXT("r.BrickGI.CascadeNearReserve"), 768,
	TEXT("Spec 021 (Pack 14): Hard physical brick slot reserve for Cascade 0 Near when r.BrickGI.CascadeNear=1 (clamped to [256, Capacity/2]; Far cannot starve Near)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIHwVoxPerBrickFilter(
	TEXT("r.BrickGI.HwVoxPerBrickFilter"), 1,
	TEXT("Spec 021 (Pack 14): 0=Component AABB overlap only, 1=Per-brick 64-bit large-proxy bitmask filtering (HISM/ISM CSR + Landscape height band) in HwVoxelize3AxisRaster."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGICapsuleShadows(
	TEXT("r.BrickGI.CapsuleShadows"), 1,
	TEXT("Spec 021/022 (Pack 14/15): 0=Off, 1=Tile-culled analytical cone-capsule indirect soft shadowing for up to 64 nearby SkeletalMesh NPCs/characters (0 extra SRVs, 2 KB CBuf)."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<float> CVarBrickGICapsuleShadowStrength(
	TEXT("r.BrickGI.CapsuleShadowStrength"), 0.75f,
	TEXT("Spec 021 (Pack 14): Attenuation strength [0..1.5] for analytical NPC capsule indirect shadows."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIAdaptiveRelight(
	TEXT("r.BrickGI.AdaptiveRelight"), 1,
	TEXT("Spec 022 (Pack 15): 1=Alternate Far/Near cascade relighting on steady frames when lights and geometry are unchanged (-50% steady lighting passes, 0 latency on changes), 0=both every frame."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGICascadeDither(
	TEXT("r.BrickGI.CascadeDither"), 1,
	TEXT("Spec 022 (Pack 15): 1=12% outer border spatiotemporal IGN dither between Cascade 0 Near and Cascade 1 Far to eliminate hard cascade seams, 0=hard clipmap cutoff."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIStaticRescanInterval(
	TEXT("r.BrickGI.StaticRescanInterval"), 900,
	TEXT("Spec 023 + 026: Frame interval between full-world static actor rescans (default 900 frames; OnActorSpawned + per-frame movable/light tracking handle instant updates)."), ECVF_Default);

TAutoConsoleVariable<int32> CVarBrickGIBackgroundVoxInterval(
	TEXT("r.BrickGI.BackgroundVoxelizeInterval"), 2,
	TEXT("Spec 026 (P0-3B): Steady-state frame interval for distant (>24m) background Far brick voxelization when camera & scene are calm (1=every frame, 2=every 2nd frame)."), ECVF_Default);

TAutoConsoleVariable<int32> CVarBrickGIGpuTerrainVoxelize(
	TEXT("r.BrickGI.GpuTerrainVoxelize"), 1,
	TEXT("Spec 027 (Pack 20): 1=GPU-Driven 1-Dispatch Terrain Voxelizer via unified 2D height+albedo texture (0 LineTraces, 0 Landscape raster draws), 0=legacy per-component Landscape."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIRtSpatialGrid(
	TEXT("r.BrickGI.RtSpatialGrid"), 1,
	TEXT("Spec 027 (Pack 20-B): 1=Use GT 32x32 XY static spatial grid on RenderThread for O(local_cells) HwVox primScan, 0=linear Scene->Primitives scan."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIGpuHismCull(
	TEXT("r.BrickGI.GpuHismCull"), 1,
	TEXT("Spec 027 (Pack 20-C): 1=GPU-Driven Brick-Bounds CS Instance Culling + single DrawIndexedIndirect for HISM/ISM components, 0=legacy AddSimpleMeshPass HISM raster."), ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIGpuHismMinInstances(
	TEXT("r.BrickGI.GpuHismMinInstances"), 128,
	TEXT("Spec 027 (Pack 20-D): Minimum instance count for a HISM/ISM component to use GPU-Driven CS culling + batched DrawIndexedIndirect (smaller HISMs use normal AddSimpleMeshPass to avoid CS/Indirect pass overhead)."), ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarBrickGILightChangePriority(
	TEXT("r.BrickGI.LightChangePriority"), 0,
	TEXT("Pack 7: prioritize bricks affected by changed lights within the periodic lighting budget, reserving light slots for directional lights (0=off, 1=on)."), ECVF_Default);

static TAutoConsoleVariable<int32> CVarBrickGIPack7CpuStats(
	TEXT("r.BrickGI.Pack7CpuStats"), 0,
	TEXT("Log game-thread light gathering and scheduling time in microseconds (0=off, 1=on)."), ECVF_Default);

namespace
{
	constexpr uint64 MaxHitAge = 12;

	int32 GetBrickSlot(const FBrickRecord& Record)
	{
		return Record.AtlasBias.X + Record.AtlasBias.Y * BrickGIConstants::MappingAtlasBricksX;
	}

	float PackFalloff(const UPointLightComponent& Light)
	{
		// Keep the packed value below 2^23 so the shader's +0.5 preserves both type bits.
		constexpr float MaxFalloff = float((1u << 21) - 1u);
		return Light.bUseInverseSquaredFalloff ? 0.0f :
			4.0f * FMath::RoundToFloat(FMath::Clamp(Light.LightFalloffExponent, 1.0f, MaxFalloff));
	}
}

void UBrickGISubsystem::Initialize(FSubsystemCollectionBase& Collection)
{
	Super::Initialize(Collection);
	if (UWorld* World = GetWorld())
	{
		// Spec 027 (Pack 20-A): Event-driven incremental actor registration (eliminates full-world TActorIterator spikes on runtime spawns/destroys!)
		ActorSpawnedHandle = World->AddOnActorSpawnedHandler(
			FOnActorSpawned::FDelegate::CreateLambda([this](AActor* SpawnedActor)
			{
				if (SpawnedActor)
				{
					PendingSpawnedActors.Add(SpawnedActor);
				}
			}));
		ActorDestroyedHandle = World->AddOnActorDestroyedHandler(
			FOnActorDestroyed::FDelegate::CreateLambda([this](AActor* DestroyedActor)
			{
				if (DestroyedActor)
				{
					DestroyedActor->ForEachComponent<UStaticMeshComponent>(false, [this](UStaticMeshComponent* Comp)
					{
						if (Comp)
						{
							PendingDestroyedStaticComps.Add(Comp);
						}
					});
				}
			}));
	}
	ResetBrickScene();
	UE_LOG(LogMobileBrickGI, Log, TEXT("UBrickGISubsystem initialized for world %s"), *GetWorld()->GetName());
}

void UBrickGISubsystem::Deinitialize()
{
	if (UWorld* World = GetWorld())
	{
		if (ActorSpawnedHandle.IsValid())
		{
			World->RemoveOnActorSpawnedHandler(ActorSpawnedHandle);
			ActorSpawnedHandle.Reset();
		}
		if (ActorDestroyedHandle.IsValid())
		{
			World->RemoveOnActorDestroyedHandler(ActorDestroyedHandle);
			ActorDestroyedHandle.Reset();
		}
	}
	if (FMobileBrickGIModule::Get().GetViewExtension().IsValid())
	{
		FMobileBrickGIModule::Get().GetViewExtension()->UnregisterWorldUpload(GetWorld());
	}
	BricksTable.Empty();
	ActiveBrickKeys.Empty();
	ActiveFarSlots.Empty();
	FarSlotMeta.Empty();
	CandidateBricks.Empty();
	WaitForInjectBricks.Empty();
	BricksLitWhileVoxelizing.Empty();
	TrackedPrimitives.Empty();
	TrackedLandscapeComps.Empty();
	CachedTerrainHeightfield.Reset();
	CachedRtPrimGrid.Reset();
	CachedHismGpuEntries.Empty();
	PendingSpawnedActors.Empty();
	PendingDestroyedStaticComps.Empty();
	MovablePrimitives.Empty();
	TrackedSkeletalComps.Empty();
	TrackedLights.Empty();
	PendingEmissiveDirtyBounds.Empty();
	NearBricksTable.Empty();
	NearActiveBrickKeys.Empty();
	NearCandidateBricks.Empty();
	NearWaitForInjectBricks.Empty();
	MeshTriangleCache.Empty();
	TextureAvgColorCache.Empty();
	Super::Deinitialize();
}

bool UBrickGISubsystem::DoesSupportWorldType(const EWorldType::Type WorldType) const
{
	return WorldType == EWorldType::Game || WorldType == EWorldType::PIE || WorldType == EWorldType::Editor;
}

TStatId UBrickGISubsystem::GetStatId() const
{
	RETURN_QUICK_DECLARE_CYCLE_STAT(UBrickGISubsystem, STATGROUP_Tickables);
}

void UBrickGISubsystem::RegisterActiveFarSlot(const FIntVector3& Key, const FBrickRecord& Rec)
{
	const int32 Slot = GetBrickSlot(Rec);
	if (Slot < 0 || Slot >= FarSlotMeta.Num())
	{
		return;
	}
	FActiveFarSlotMeta& Meta = FarSlotMeta[Slot];
	if (Meta.ActiveListIdx == 0xFFFFu)
	{
		Meta.ActiveListIdx = uint16(ActiveFarSlots.Num());
		ActiveFarSlots.Add(uint16(Slot));
	}
	Meta.Key = Key;
	Meta.LastLitFrame = Rec.LastLitFrame;
	Meta.AllocationGen = Rec.AllocationGen;
	Meta.AtlasBiasPacked = uint32(Rec.AtlasBias.X) | (uint32(Rec.AtlasBias.Y) << 16);
	Meta.PageCount = uint16(Rec.PageList.Num());
	Meta.bVoxelized = Rec.bVoxelized ? 1u : 0u;
	Meta.bDirty = Rec.bDirty ? 1u : 0u;
}

void UBrickGISubsystem::UnregisterActiveFarSlot(const FBrickRecord& Rec)
{
	const int32 Slot = GetBrickSlot(Rec);
	if (Slot < 0 || Slot >= FarSlotMeta.Num())
	{
		return;
	}
	FActiveFarSlotMeta& Meta = FarSlotMeta[Slot];
	if (Meta.ActiveListIdx != 0xFFFFu)
	{
		const int32 RemoveIdx = int32(Meta.ActiveListIdx);
		const int32 LastIdx = ActiveFarSlots.Num() - 1;
		if (RemoveIdx >= 0 && RemoveIdx <= LastIdx)
		{
			if (RemoveIdx != LastIdx)
			{
				const uint16 SwappedSlot = ActiveFarSlots[LastIdx];
				ActiveFarSlots[RemoveIdx] = SwappedSlot;
				FarSlotMeta[SwappedSlot].ActiveListIdx = uint16(RemoveIdx);
			}
			ActiveFarSlots.Pop(EAllowShrinking::No);
		}
		Meta.ActiveListIdx = 0xFFFFu;
	}
	Meta.bVoxelized = 0u;
	Meta.bDirty = 0u;
}

void UBrickGISubsystem::SyncActiveFarSlotState(const FBrickRecord& Rec)
{
	const int32 Slot = GetBrickSlot(Rec);
	if (Slot < 0 || Slot >= FarSlotMeta.Num())
	{
		return;
	}
	FActiveFarSlotMeta& Meta = FarSlotMeta[Slot];
	if (Meta.ActiveListIdx != 0xFFFFu)
	{
		Meta.LastLitFrame = Rec.LastLitFrame;
		Meta.AllocationGen = Rec.AllocationGen;
		Meta.AtlasBiasPacked = uint32(Rec.AtlasBias.X) | (uint32(Rec.AtlasBias.Y) << 16);
		Meta.PageCount = uint16(Rec.PageList.Num());
		Meta.bVoxelized = Rec.bVoxelized ? 1u : 0u;
		Meta.bDirty = Rec.bDirty ? 1u : 0u;
	}
}

void UBrickGISubsystem::RebuildPrimitiveSpatialGrid()
{
	bPrimGridDirty = false;
	CachedPrimEntries.Reset();
	CachedLandscapeEntries.Reset();
	CachedLargeProxyPrimIds.Reset();
	PrimGridCellHeads.Reset();
	PrimGridCellIndices.Reset();

	CachedPrimEntries.Reserve(TrackedPrimitives.Num());
	CachedLargeProxyPrimIds.Reserve(BrickGIConstants::MaxLargeProxies);

	FBox2D AllXY(ForceInit);
	for (const auto& Pair : TrackedPrimitives)
	{
		UStaticMeshComponent* Comp = Pair.Key.Get();
		if (!Comp || !Comp->IsVisible() || !Pair.Value.WorldBounds.IsValid || Comp->Mobility != EComponentMobility::Static)
		{
			continue;
		}
		FCachedPrimEntry E;
		E.Comp = Pair.Key;
		E.State = &Pair.Value;
		E.WorldBounds = Pair.Value.WorldBounds;
		E.CachedMeshTris = Pair.Value.CachedMeshTris;
		E.bIsInstanced = Pair.Value.bIsInstanced ? 1u : 0u;
		if (Pair.Value.bIsInstanced && CachedLargeProxyPrimIds.Num() < BrickGIConstants::MaxLargeProxies)
		{
			const uint32 PrimIdVal = Comp->GetPrimitiveSceneId().PrimIDValue;
			if (PrimIdVal != 0u)
			{
				E.LargeProxyBit = int8(CachedLargeProxyPrimIds.Num());
				CachedLargeProxyPrimIds.Add(PrimIdVal);
			}
		}
		AllXY += FVector2D(E.WorldBounds.Min.X, E.WorldBounds.Min.Y);
		AllXY += FVector2D(E.WorldBounds.Max.X, E.WorldBounds.Max.Y);
		CachedPrimEntries.Add(E);
	}

	for (const auto& Pair : TrackedLandscapeComps)
	{
		UPrimitiveComponent* LandComp = Pair.Key.Get();
		if (!LandComp || !LandComp->IsVisible())
		{
			continue;
		}
		FCachedLandscapeEntry LE;
		LE.Comp = Pair.Key;
		LE.Cache = &Pair.Value;
		if (CachedLargeProxyPrimIds.Num() < BrickGIConstants::MaxLargeProxies)
		{
			const uint32 PrimIdVal = LandComp->GetPrimitiveSceneId().PrimIDValue;
			if (PrimIdVal != 0u)
			{
				LE.LargeProxyBit = int8(CachedLargeProxyPrimIds.Num());
				CachedLargeProxyPrimIds.Add(PrimIdVal);
			}
		}
		CachedLandscapeEntries.Add(LE);
	}

	PrimVisitGen.SetNumZeroed(CachedPrimEntries.Num());
	CurrentPrimQueryGen = 0u;

	const int32 NumCells = PrimGridDim * PrimGridDim;
	PrimGridCellHeads.SetNumZeroed(NumCells + 1);
	if (CachedPrimEntries.IsEmpty() || !AllXY.bIsValid)
	{
		return;
	}

	PrimGridMinXY = AllXY.Min;
	const FVector2D Span = (AllXY.Max - AllXY.Min).ComponentMax(FVector2D(100.0, 100.0));
	PrimGridInvCellXY = FVector2D(double(PrimGridDim) / Span.X, double(PrimGridDim) / Span.Y);

	auto ClampG = [](double V) -> int32 { return FMath::Clamp(FMath::FloorToInt(V), 0, PrimGridDim - 1); };
	for (const FCachedPrimEntry& E : CachedPrimEntries)
	{
		const int32 X0 = ClampG((E.WorldBounds.Min.X - PrimGridMinXY.X) * PrimGridInvCellXY.X);
		const int32 X1 = ClampG((E.WorldBounds.Max.X - PrimGridMinXY.X) * PrimGridInvCellXY.X);
		const int32 Y0 = ClampG((E.WorldBounds.Min.Y - PrimGridMinXY.Y) * PrimGridInvCellXY.Y);
		const int32 Y1 = ClampG((E.WorldBounds.Max.Y - PrimGridMinXY.Y) * PrimGridInvCellXY.Y);
		for (int32 y = Y0; y <= Y1; ++y)
		{
			const int32 Row = y * PrimGridDim;
			for (int32 x = X0; x <= X1; ++x)
			{
				++PrimGridCellHeads[Row + x + 1];
			}
		}
	}
	for (int32 c = 1; c <= NumCells; ++c)
	{
		PrimGridCellHeads[c] += PrimGridCellHeads[c - 1];
	}
	PrimGridCellIndices.SetNumUninitialized(PrimGridCellHeads[NumCells]);
	TArray<int32> WriteCursor = PrimGridCellHeads;
	for (int32 i = 0; i < CachedPrimEntries.Num(); ++i)
	{
		const FCachedPrimEntry& E = CachedPrimEntries[i];
		const int32 X0 = ClampG((E.WorldBounds.Min.X - PrimGridMinXY.X) * PrimGridInvCellXY.X);
		const int32 X1 = ClampG((E.WorldBounds.Max.X - PrimGridMinXY.X) * PrimGridInvCellXY.X);
		const int32 Y0 = ClampG((E.WorldBounds.Min.Y - PrimGridMinXY.Y) * PrimGridInvCellXY.Y);
		const int32 Y1 = ClampG((E.WorldBounds.Max.Y - PrimGridMinXY.Y) * PrimGridInvCellXY.Y);
		for (int32 y = Y0; y <= Y1; ++y)
		{
			const int32 Row = y * PrimGridDim;
			for (int32 x = X0; x <= X1; ++x)
			{
				PrimGridCellIndices[WriteCursor[Row + x]++] = i;
			}
		}
	}

	// Spec 027 (Pack 20-B + 20-C): Publish immutable RT 32x32 static spatial grid + GPU HISM list (0-copy steady state!)
	TSharedPtr<FBrickGIFrameUpload::FBrickGIStaticPrimGridData> RtGrid = MakeShared<FBrickGIFrameUpload::FBrickGIStaticPrimGridData>();
	RtGrid->Version = ++StaticPrimGridVersion;
	RtGrid->GridDim = PrimGridDim;
	RtGrid->MinXY = PrimGridMinXY;
	RtGrid->InvCellXY = PrimGridInvCellXY;
	RtGrid->PrimIds.SetNumUninitialized(CachedPrimEntries.Num());
	CachedHismGpuEntries.Reset();
	for (int32 i = 0; i < CachedPrimEntries.Num(); ++i)
	{
		const FCachedPrimEntry& E = CachedPrimEntries[i];
		UStaticMeshComponent* Comp = E.Comp.Get();
		RtGrid->PrimIds[i] = Comp ? Comp->GetPrimitiveSceneId().PrimIDValue : 0u;
		if (E.bIsInstanced && E.State && E.State->HismGpuData.IsValid() && E.State->HismGpuData->NumInstances > 0)
		{
			CachedHismGpuEntries.Add(E.State->HismGpuData);
		}
	}
	RtGrid->CellHeads = PrimGridCellHeads;
	RtGrid->CellIndices = PrimGridCellIndices;
	CachedRtPrimGrid = MoveTemp(RtGrid);
}

void UBrickGISubsystem::RebuildMovableEntries()
{
	CachedMovableEntries.Reset();
	CachedMovableEntries.Reserve(MovablePrimitives.Num());
	for (const TWeakObjectPtr<UStaticMeshComponent>& WeakComp : MovablePrimitives)
	{
		UStaticMeshComponent* Comp = WeakComp.Get();
		if (!Comp || !Comp->IsVisible())
		{
			continue;
		}
		const FBrickGIPrimitiveState* State = TrackedPrimitives.Find(WeakComp);
		if (!State || !State->WorldBounds.IsValid)
		{
			continue;
		}
		FCachedPrimEntry E;
		E.Comp = WeakComp;
		E.State = State;
		E.WorldBounds = State->WorldBounds;
		E.CachedMeshTris = State->CachedMeshTris;
		E.bIsInstanced = State->bIsInstanced ? 1u : 0u;
		CachedMovableEntries.Add(E);
	}
}

void UBrickGISubsystem::ForEachPrimitiveInBox(const FBox& QueryBox, TFunctionRef<void(const FCachedPrimEntry&)> Callback)
{
	if (!QueryBox.IsValid)
	{
		return;
	}
	if (!CachedPrimEntries.IsEmpty() && PrimGridCellHeads.Num() == PrimGridDim * PrimGridDim + 1)
	{
		if (++CurrentPrimQueryGen == 0u)
		{
			FMemory::Memzero(PrimVisitGen.GetData(), PrimVisitGen.Num() * sizeof(uint32));
			CurrentPrimQueryGen = 1u;
		}
		auto ClampG = [](double V) -> int32 { return FMath::Clamp(FMath::FloorToInt(V), 0, PrimGridDim - 1); };
		const int32 X0 = ClampG((QueryBox.Min.X - PrimGridMinXY.X) * PrimGridInvCellXY.X);
		const int32 X1 = ClampG((QueryBox.Max.X - PrimGridMinXY.X) * PrimGridInvCellXY.X);
		const int32 Y0 = ClampG((QueryBox.Min.Y - PrimGridMinXY.Y) * PrimGridInvCellXY.Y);
		const int32 Y1 = ClampG((QueryBox.Max.Y - PrimGridMinXY.Y) * PrimGridInvCellXY.Y);
		for (int32 y = Y0; y <= Y1; ++y)
		{
			const int32 Row = y * PrimGridDim;
			for (int32 x = X0; x <= X1; ++x)
			{
				const int32 Cell = Row + x;
				const int32 Start = PrimGridCellHeads[Cell];
				const int32 End = PrimGridCellHeads[Cell + 1];
				for (int32 k = Start; k < End; ++k)
				{
					const int32 Idx = PrimGridCellIndices[k];
					if (PrimVisitGen[Idx] == CurrentPrimQueryGen)
					{
						continue;
					}
					PrimVisitGen[Idx] = CurrentPrimQueryGen;
					const FCachedPrimEntry& E = CachedPrimEntries[Idx];
					if (E.WorldBounds.Intersect(QueryBox) && E.State && E.Comp.IsValid())
					{
						Callback(E);
					}
				}
			}
		}
	}
	for (const FCachedPrimEntry& E : CachedMovableEntries)
	{
		if (E.WorldBounds.Intersect(QueryBox) && E.State && E.Comp.IsValid())
		{
			Callback(E);
		}
	}
}

bool UBrickGISubsystem::QueryBrickGeometryAndBigMask(const FBox& QueryBox, float PadZCm, bool bNeedTriEstimate, int32& OutEstTris, uint64& OutBigMask)
{
	OutEstTris = 0;
	OutBigMask = CachedLargeProxyPrimIds.IsEmpty() ? ~0ull : 0ull;
	bool bHasGeom = false;

	if (!CachedPrimEntries.IsEmpty() && PrimGridCellHeads.Num() == PrimGridDim * PrimGridDim + 1)
	{
		if (++CurrentPrimQueryGen == 0u)
		{
			FMemory::Memzero(PrimVisitGen.GetData(), PrimVisitGen.Num() * sizeof(uint32));
			CurrentPrimQueryGen = 1u;
		}
		auto ClampG = [](double V) -> int32 { return FMath::Clamp(FMath::FloorToInt(V), 0, PrimGridDim - 1); };
		const int32 X0 = ClampG((QueryBox.Min.X - PrimGridMinXY.X) * PrimGridInvCellXY.X);
		const int32 X1 = ClampG((QueryBox.Max.X - PrimGridMinXY.X) * PrimGridInvCellXY.X);
		const int32 Y0 = ClampG((QueryBox.Min.Y - PrimGridMinXY.Y) * PrimGridInvCellXY.Y);
		const int32 Y1 = ClampG((QueryBox.Max.Y - PrimGridMinXY.Y) * PrimGridInvCellXY.Y);
		for (int32 y = Y0; y <= Y1; ++y)
		{
			const int32 Row = y * PrimGridDim;
			for (int32 x = X0; x <= X1; ++x)
			{
				const int32 Cell = Row + x;
				const int32 Start = PrimGridCellHeads[Cell];
				const int32 End = PrimGridCellHeads[Cell + 1];
				for (int32 k = Start; k < End; ++k)
				{
					const int32 Idx = PrimGridCellIndices[k];
					if (PrimVisitGen[Idx] == CurrentPrimQueryGen)
					{
						continue;
					}
					PrimVisitGen[Idx] = CurrentPrimQueryGen;
					const FCachedPrimEntry& E = CachedPrimEntries[Idx];
					if (!E.WorldBounds.Intersect(QueryBox))
					{
						continue;
					}
					if (!E.Comp.IsValid())
					{
						continue;
					}
					if (E.bIsInstanced)
					{
						int32 InstOverlaps = 0;
						if (!DoesInstancedStateIntersectBox(*E.State, QueryBox, InstOverlaps))
						{
							continue;
						}
						bHasGeom = true;
						if (E.LargeProxyBit >= 0)
						{
							OutBigMask |= (1ull << uint32(E.LargeProxyBit));
						}
						if (bNeedTriEstimate && OutEstTris < 4096)
						{
							OutEstTris += FMath::Max(16, InstOverlaps * FMath::Min(E.CachedMeshTris, 512));
						}
					}
					else
					{
						bHasGeom = true;
						if (bNeedTriEstimate && OutEstTris < 4096)
						{
							const FBox OverlapBox = E.WorldBounds.Overlap(QueryBox);
							const double MeshVol = FMath::Max(E.WorldBounds.GetVolume(), 1.0);
							const double OverlapRatio = FMath::Clamp(OverlapBox.GetVolume() / MeshVol, 0.05, 1.0);
							OutEstTris += FMath::Max(16, FMath::RoundToInt(double(E.CachedMeshTris) * OverlapRatio));
						}
					}
				}
			}
		}
	}
	for (const FCachedPrimEntry& E : CachedMovableEntries)
	{
		if (!E.WorldBounds.Intersect(QueryBox) || !E.Comp.IsValid())
		{
			continue;
		}
		bHasGeom = true;
		if (bNeedTriEstimate && OutEstTris < 4096)
		{
			const FBox OverlapBox = E.WorldBounds.Overlap(QueryBox);
			const double MeshVol = FMath::Max(E.WorldBounds.GetVolume(), 1.0);
			const double OverlapRatio = FMath::Clamp(OverlapBox.GetVolume() / MeshVol, 0.05, 1.0);
			OutEstTris += FMath::Max(16, FMath::RoundToInt(double(E.CachedMeshTris) * OverlapRatio));
		}
	}

	if (CVarBrickGIGpuTerrainVoxelize.GetValueOnGameThread() != 0 && CachedTerrainHeightfield.IsValid() && CachedTerrainHeightfield->Dim > 0)
	{
		if (DoesUnifiedTerrainIntersectBox(*CachedTerrainHeightfield, QueryBox, PadZCm))
		{
			bHasGeom = true;
			if (bNeedTriEstimate && OutEstTris < 192)
			{
				OutEstTris = 192;
			}
		}
	}
	else
	{
		for (const FCachedLandscapeEntry& LE : CachedLandscapeEntries)
		{
			if (LE.Comp.IsValid() && DoesLandscapeCacheIntersectBox(*LE.Cache, QueryBox, PadZCm))
			{
				bHasGeom = true;
				if (LE.LargeProxyBit >= 0)
				{
					OutBigMask |= (1ull << uint32(LE.LargeProxyBit));
				}
				if (bNeedTriEstimate && OutEstTris < 192)
				{
					OutEstTris = 192;
				}
			}
		}
	}
	return bHasGeom;
}

void UBrickGISubsystem::ResetBrickScene()
{
	const int32 PoolPreset = FMath::Clamp(CVarBrickGIPoolPreset.GetValueOnGameThread(), 0, 1);
	LastPoolPreset = PoolPreset;
	const int32 AtlasBricksY = (PoolPreset == 1) ? (BrickGIConstants::MappingAtlasBricksY / 2) : BrickGIConstants::MappingAtlasBricksY;
	const int32 VisPagesY    = (PoolPreset == 1) ? (BrickGIConstants::VisFacePagesPerAxis / 2) : BrickGIConstants::VisFacePagesPerAxis;
	BrickAllocator.Reset(AtlasBricksY);
	VisFacesAllocator.Reset(VisPagesY);
	BricksTable.Empty();
	ActiveBrickKeys.Empty();
	ActiveFarSlots.Reset();
	FarSlotMeta.SetNum(BrickGIConstants::MaxActiveBricks);
	for (FActiveFarSlotMeta& Meta : FarSlotMeta)
	{
		Meta = FActiveFarSlotMeta{};
	}
	CandidateBricks.Empty();
	WaitForInjectBricks.Empty();
	BricksLitWhileVoxelizing.Empty();
	// Spec 027 (Pack 20-A): Preserve TrackedPrimitives & 32x32 static spatial grid across ResetBrickScene (e.g. quality/preset switch)!
	// Eliminates 15-20ms full-world TActorIterator + 5.7K grid rebuild stalls on reset.
	const bool bHasTrackedScene = !TrackedPrimitives.IsEmpty();
	if (!bHasTrackedScene)
	{
		TrackedLandscapeComps.Empty();
		MovablePrimitives.Empty();
		bPrimGridDirty = true;
		CachedPrimEntries.Reset();
		CachedMovableEntries.Reset();
		CachedLandscapeEntries.Reset();
		CachedLargeProxyPrimIds.Reset();
		PrimGridCellHeads.Reset();
		PrimGridCellIndices.Reset();
		CachedRtPrimGrid.Reset();
		CachedHismGpuEntries.Reset();
		TrackedSkeletalComps.Empty();
		TrackedLights.Empty();
	}
	PendingEmissiveDirtyBounds.Empty();
	bNearInitializedOrigin = false;
	NearBricksTable.Empty();
	NearActiveBrickKeys.Empty();
	NearCandidateBricks.Empty();
	NearWaitForInjectBricks.Empty();
	NearLightingRoundRobinCursor = 0;
	bFarCandidatesDirtySort = true;
	FarTopKRemaining = 0;
	LastFarSortCamPos = FVector3f(FLT_MAX, FLT_MAX, FLT_MAX);
	LastFarSortCamFwd = FVector3f::ZeroVector;
	bNearCandidatesDirtySort = true;
	NearTopKRemaining = 0;
	LastNearSortCamPos = FVector3f(FLT_MAX, FLT_MAX, FLT_MAX);
	LastNearSortCamFwd = FVector3f::ZeroVector;
	bNeedsFullActorRescan = !bHasTrackedScene;
	bNeedsFullDirtyRequeue = bHasTrackedScene;
	StaticRescanCounter = 0;
	LightingRoundRobinCursor = 0;
	NearFrustumLightingCursor = 0;
	FrustumLightingCursor = 0;
	FramesSinceLightingSchedule = 0;
	RelightHints.Reset();
	bPendingLightChanges = false;
	bLastLightPriority = false;
	LastFeedbackMode = 0;
	LatestFeedbackFrame = 0;
	LatestHitFrame = 0;
	PriorityTick = 0;
	bHasLightsHash = false;
	ChangeHoldFrames = 0;
	LightChangeBurstFrames = 0;
	StepLightPriorityFrames = 0;
	LightChangeBurstSphere = FVector4f::Zero();
	NextAllocationGen = 1;
	++ResetGeneration;
	TotalReclaimedPages = 0;
	bInitializedOrigin = false;
	bPendingFullReset = true;
}

float UBrickGISubsystem::GetBrickCellSizeCm() const
{
	return FMath::Max(10.0f, CVarBrickGIVoxelSizeCm.GetValueOnGameThread()) * float(BrickGIConstants::BrickVoxelDim);
}

FVector3f UBrickGISubsystem::GetCameraWorldPos() const
{
	UWorld* World = GetWorld();
	if (!World)
	{
		return FVector3f::ZeroVector;
	}
	if (APlayerController* PC = World->GetFirstPlayerController())
	{
		if (PC->PlayerCameraManager)
		{
			return FVector3f(PC->PlayerCameraManager->GetCameraLocation());
		}
		FVector Loc;
		FRotator Rot;
		PC->GetPlayerViewPoint(Loc, Rot);
		return FVector3f(Loc);
	}
#if WITH_EDITOR
	if (GEditor && GCurrentLevelEditingViewportClient)
	{
		return FVector3f(GCurrentLevelEditingViewportClient->GetViewLocation());
	}
#endif
	return FVector3f::ZeroVector;
}

FVector3f UBrickGISubsystem::GetCameraForward() const
{
	UWorld* World = GetWorld();
	if (World)
	{
		if (APlayerController* PC = World->GetFirstPlayerController())
		{
			if (PC->PlayerCameraManager)
			{
				return FVector3f(PC->PlayerCameraManager->GetCameraRotation().Vector());
			}
		}
	}
#if WITH_EDITOR
	if (GEditor && GCurrentLevelEditingViewportClient)
	{
		return FVector3f(GCurrentLevelEditingViewportClient->GetViewRotation().Vector());
	}
#endif
	return FVector3f(1.0f, 0.0f, 0.0f);
}

FIntVector3 UBrickGISubsystem::WorldToGlobalBrick(const FVector3f& WorldPosCm) const
{
	const float BrickSize = GetBrickCellSizeCm();
	return FIntVector3(
		FMath::FloorToInt(WorldPosCm.X / BrickSize),
		FMath::FloorToInt(WorldPosCm.Y / BrickSize),
		FMath::FloorToInt(WorldPosCm.Z / BrickSize));
}

FBox UBrickGISubsystem::GetGlobalBrickBounds(const FIntVector3& GlobalBrick) const
{
	const double BrickSize = double(GetBrickCellSizeCm());
	const FVector MinPos(GlobalBrick.X * BrickSize, GlobalBrick.Y * BrickSize, GlobalBrick.Z * BrickSize);
	return FBox(MinPos, MinPos + FVector(BrickSize));
}

bool UBrickGISubsystem::IsGlobalBrickInMapBox(const FIntVector3& GlobalBrick) const
{
	const FIntVector3 Local = GlobalBrick - MapBoxMinGlobalBrick;
	return Local.X >= 0 && Local.X < BrickGIConstants::WorldBricksXY &&
		Local.Y >= 0 && Local.Y < BrickGIConstants::WorldBricksXY &&
		Local.Z >= 0 && Local.Z < BrickGIConstants::WorldBricksZ;
}

FIntVector3 UBrickGISubsystem::GlobalToLocalBrick(const FIntVector3& GlobalBrick) const
{
	return GlobalBrick - MapBoxMinGlobalBrick;
}

FLinearColor UBrickGISubsystem::SampleTextureAverageLinearColor(UTexture2D* Tex2D) const
{
	if (!Tex2D)
	{
		return FLinearColor::White;
	}
	if (const FLinearColor* Cached = TextureAvgColorCache.Find(Tex2D))
	{
		return *Cached;
	}

	FLinearColor AvgColor = FLinearColor(0.55f, 0.55f, 0.55f, 1.0f);
#if WITH_EDITOR
	if (Tex2D->Source.IsValid() && Tex2D->Source.GetNumMips() > 0)
	{
		const int32 W = Tex2D->Source.GetSizeX();
		const int32 H = Tex2D->Source.GetSizeY();
		const ETextureSourceFormat Fmt = Tex2D->Source.GetFormat(0);
		if (W > 0 && H > 0 && (Fmt == TSF_BGRA8 || Fmt == TSF_G8))
		{
			const uint8* Data = Tex2D->Source.LockMipReadOnly(0);
			if (Data)
			{
				const int32 StepX = FMath::Max(1, W / 32);
				const int32 StepY = FMath::Max(1, H / 32);
				const bool bIsSRGB = Tex2D->SRGB;
				double SumR = 0.0, SumG = 0.0, SumB = 0.0;
				double Count = 0.0;

				for (int32 y = 0; y < H; y += StepY)
				{
					for (int32 x = 0; x < W; x += StepX)
					{
						if (Fmt == TSF_BGRA8)
						{
							const int64 Offset = (int64(y) * int64(W) + int64(x)) * 4;
							const uint8 B = Data[Offset + 0];
							const uint8 G = Data[Offset + 1];
							const uint8 R = Data[Offset + 2];
							const uint8 A = Data[Offset + 3];
							if (A < 128)
							{
								continue; // Ignore alpha-masked cutouts (leaves/chains)
							}
							const FColor C(R, G, B, 255);
							const FLinearColor Lin = bIsSRGB ? FLinearColor::FromSRGBColor(C) : C.ReinterpretAsLinear();
							SumR += Lin.R;
							SumG += Lin.G;
							SumB += Lin.B;
							Count += 1.0;
						}
						else if (Fmt == TSF_G8)
						{
							const uint8 V = Data[int64(y) * int64(W) + int64(x)];
							const FColor C(V, V, V, 255);
							const FLinearColor Lin = bIsSRGB ? FLinearColor::FromSRGBColor(C) : C.ReinterpretAsLinear();
							SumR += Lin.R;
							SumG += Lin.G;
							SumB += Lin.B;
							Count += 1.0;
						}
					}
				}
				Tex2D->Source.UnlockMip(0);

				if (Count > 0.0)
				{
					AvgColor = FLinearColor(float(SumR / Count), float(SumG / Count), float(SumB / Count), 1.0f);
				}
			}
		}
	}
#endif
	TextureAvgColorCache.Add(Tex2D, AvgColor);
	return AvgColor;
}

void UBrickGISubsystem::ExtractMaterialColors(UStaticMeshComponent* Comp, int32 MaterialIndex, FLinearColor& OutAlbedo, FLinearColor& OutEmissive, bool& OutTwoSided) const
{
	OutAlbedo = FLinearColor(0.55f, 0.55f, 0.55f, 1.0f);
	OutEmissive = FLinearColor::Black;
	OutTwoSided = false;

	if (!Comp)
	{
		return;
	}

	UMaterialInterface* Mat = Comp->GetMaterial(MaterialIndex);
	if (!Mat)
	{
		Mat = Comp->GetMaterial(0);
	}
	if (!Mat)
	{
		return;
	}

	OutTwoSided = Mat->IsTwoSided();

	bool bHasFactor = false;
	FLinearColor FactorColor = FLinearColor::White;
	static const FName BaseColorNames[] = { TEXT("BaseColor"), TEXT("BaseColorFactor"), TEXT("Color"), TEXT("Albedo"), TEXT("Tint"), TEXT("DiffuseColor") };
	for (const FName& ParamName : BaseColorNames)
	{
		FLinearColor Val;
		if (Mat->GetVectorParameterValue(FMaterialParameterInfo(ParamName), Val))
		{
			FactorColor = Val;
			bHasFactor = true;
			break;
		}
	}

	bool bHasTex = false;
	FLinearColor TexColor = FLinearColor::White;
	static const FName BaseTexNames[] = { TEXT("BaseColorTexture"), TEXT("DiffuseTexture"), TEXT("AlbedoTexture"), TEXT("BaseColor"), TEXT("Diffuse"), TEXT("MainTex") };
	for (const FName& TexParam : BaseTexNames)
	{
		UTexture* Tex = nullptr;
		if (Mat->GetTextureParameterValue(FMaterialParameterInfo(TexParam), Tex) && Tex)
		{
			if (UTexture2D* Tex2D = Cast<UTexture2D>(Tex))
			{
				TexColor = SampleTextureAverageLinearColor(Tex2D);
				bHasTex = true;
				break;
			}
		}
	}

	if (bHasTex && bHasFactor)
	{
		OutAlbedo = FLinearColor(
			FMath::Clamp(TexColor.R * FactorColor.R, 0.01f, 0.98f),
			FMath::Clamp(TexColor.G * FactorColor.G, 0.01f, 0.98f),
			FMath::Clamp(TexColor.B * FactorColor.B, 0.01f, 0.98f),
			1.0f);
	}
	else if (bHasTex)
	{
		OutAlbedo = TexColor;
	}
	else if (bHasFactor)
	{
		OutAlbedo = FactorColor;
	}

	static const FName EmissiveNames[] = { TEXT("EmissiveColor"), TEXT("EmissiveFactor"), TEXT("Emissive") };
	for (const FName& ParamName : EmissiveNames)
	{
		FLinearColor Val;
		if (Mat->GetVectorParameterValue(FMaterialParameterInfo(ParamName), Val))
		{
			OutEmissive = Val;
			float EmissiveMult = 1.0f;
			if (Mat->GetScalarParameterValue(FMaterialParameterInfo(TEXT("EmissiveStrength")), EmissiveMult) ||
				Mat->GetScalarParameterValue(FMaterialParameterInfo(TEXT("EmissiveIntensity")), EmissiveMult))
			{
				OutEmissive *= EmissiveMult;
			}
			break;
		}
	}
}

const FBrickGICachedMeshTriangles* UBrickGISubsystem::GetOrCacheMeshTriangles(UStaticMesh* Mesh)
{
	if (!Mesh || !Mesh->GetRenderData() || Mesh->GetRenderData()->LODResources.IsEmpty())
	{
		return nullptr;
	}

	if (const FBrickGICachedMeshTriangles* Existing = MeshTriangleCache.Find(Mesh))
	{
		return Existing;
	}

	FBrickGICachedMeshTriangles Cached;
	const FStaticMeshLODResources& LOD0 = Mesh->GetRenderData()->LODResources[0];
	const FPositionVertexBuffer& PosVB = LOD0.VertexBuffers.PositionVertexBuffer;
	const FIndexArrayView Indices = LOD0.IndexBuffer.GetArrayView();
	const uint32 NumVerts = PosVB.GetNumVertices();

	if (NumVerts == 0 || Indices.Num() < 3)
	{
		// Fallback: 12-triangle local bounding box proxy so GPU-only cooked meshes still voxelize cleanly
		const FBox LocalBox = Mesh->GetBoundingBox();
		if (LocalBox.IsValid)
		{
			const FVector3f MinP(LocalBox.Min);
			const FVector3f MaxP(LocalBox.Max);
			const FVector3f C[8] = {
				FVector3f(MinP.X, MinP.Y, MinP.Z), FVector3f(MaxP.X, MinP.Y, MinP.Z),
				FVector3f(MaxP.X, MaxP.Y, MinP.Z), FVector3f(MinP.X, MaxP.Y, MinP.Z),
				FVector3f(MinP.X, MinP.Y, MaxP.Z), FVector3f(MaxP.X, MinP.Y, MaxP.Z),
				FVector3f(MaxP.X, MaxP.Y, MaxP.Z), FVector3f(MinP.X, MaxP.Y, MaxP.Z),
			};
			// UE left-handed CW winding so cross(V2 - V0, V1 - V0) in BrickVoxelize.usf points strictly outward on all 6 faces
			static const int32 BoxIdx[36] = {
				0,1,2, 0,2,3,  // -Z
				4,6,5, 4,7,6,  // +Z
				0,5,1, 0,4,5,  // -Y
				2,7,3, 2,6,7,  // +Y
				0,7,4, 0,3,7,  // -X
				1,6,2, 1,5,6,  // +X
			};
			Cached.Triangles.Reserve(12);
			for (int32 i = 0; i < 36; i += 3)
			{
				FBrickGICachedMeshTriangles::FLocalTri Tri;
				Tri.V0 = C[BoxIdx[i]];
				Tri.V1 = C[BoxIdx[i + 1]];
				Tri.V2 = C[BoxIdx[i + 2]];
				Tri.MinP = Tri.V0.ComponentMin(Tri.V1).ComponentMin(Tri.V2);
				Tri.MaxP = Tri.V0.ComponentMax(Tri.V1).ComponentMax(Tri.V2);
				Tri.MaterialIndex = 0;
				Cached.LocalBounds += Tri.MinP;
				Cached.LocalBounds += Tri.MaxP;
				Cached.Triangles.Add(Tri);
			}
			return &MeshTriangleCache.Add(Mesh, MoveTemp(Cached));
		}
		return nullptr;
	}

	// Build section-aware triangle list (supports full architectural meshes up to 300k tris via 16x16x16 spatial grid)
	const FStaticMeshVertexBuffer& StaticMeshVB = LOD0.VertexBuffers.StaticMeshVertexBuffer;
	const bool bHasVertexNormals = (StaticMeshVB.GetNumVertices() == NumVerts);
	const int32 TotalTris = Indices.Num() / 3;
	const int32 TriStride = FMath::Max(1, TotalTris / 300000);
	Cached.Triangles.Reserve(FMath::Min(TotalTris, 300000));

	for (const FStaticMeshSection& Section : LOD0.Sections)
	{
		for (uint32 t = 0; t < Section.NumTriangles; t += TriStride)
		{
			const uint32 BaseIdx = Section.FirstIndex + t * 3;
			if (BaseIdx + 2 >= uint32(Indices.Num()))
			{
				break;
			}
			const uint32 I0 = Indices[BaseIdx];
			const uint32 I1 = Indices[BaseIdx + 1];
			const uint32 I2 = Indices[BaseIdx + 2];
			if (I0 >= NumVerts || I1 >= NumVerts || I2 >= NumVerts)
			{
				continue;
			}
			FBrickGICachedMeshTriangles::FLocalTri Tri;
			Tri.V0 = PosVB.VertexPosition(I0);
			Tri.V1 = PosVB.VertexPosition(I1);
			Tri.V2 = PosVB.VertexPosition(I2);
			// Auto-align triangle winding with authored vertex normals so imported CCW OBJ/glTF meshes
			// (e.g. Stanford Dragon) always match BrickVoxelize.usf outward cross(V2 - V0, V1 - V0)!
			if (bHasVertexNormals)
			{
				const FVector3f AvgVertN = FVector3f(StaticMeshVB.VertexTangentZ(I0))
					+ FVector3f(StaticMeshVB.VertexTangentZ(I1))
					+ FVector3f(StaticMeshVB.VertexTangentZ(I2));
				const FVector3f GeoN = FVector3f::CrossProduct(Tri.V2 - Tri.V0, Tri.V1 - Tri.V0);
				if (AvgVertN.SizeSquared() > 1e-6f && FVector3f::DotProduct(GeoN, AvgVertN) < 0.0f)
				{
					Swap(Tri.V1, Tri.V2);
				}
			}
			Tri.MinP = Tri.V0.ComponentMin(Tri.V1).ComponentMin(Tri.V2);
			Tri.MaxP = Tri.V0.ComponentMax(Tri.V1).ComponentMax(Tri.V2);
			Tri.MaterialIndex = Section.MaterialIndex;
			Cached.LocalBounds += Tri.MinP;
			Cached.LocalBounds += Tri.MaxP;
			Cached.Triangles.Add(Tri);
		}
	}

	// Build 16x16x16 coarse local-space grid for large meshes (>1024 tris) for O(1) brick triangle gathering
	if (Cached.Triangles.Num() > 1024 && Cached.LocalBounds.IsValid)
	{
		constexpr int32 GD = FBrickGICachedMeshTriangles::GridDim;
		const FVector3f Extent = (Cached.LocalBounds.Max - Cached.LocalBounds.Min).ComponentMax(FVector3f(1.0f));
		const FVector3f InvCell = FVector3f(float(GD)) / Extent;
		Cached.SpatialCells.SetNum(GD * GD * GD);
		Cached.bHasSpatialGrid = true;

		for (int32 ti = 0; ti < Cached.Triangles.Num(); ++ti)
		{
			const auto& Tri = Cached.Triangles[ti];
			const FVector3f FMin = (Tri.MinP - Cached.LocalBounds.Min) * InvCell;
			const FVector3f FMax = (Tri.MaxP - Cached.LocalBounds.Min) * InvCell;
			const int32 MinX = FMath::Clamp(FMath::FloorToInt(FMin.X), 0, GD - 1);
			const int32 MinY = FMath::Clamp(FMath::FloorToInt(FMin.Y), 0, GD - 1);
			const int32 MinZ = FMath::Clamp(FMath::FloorToInt(FMin.Z), 0, GD - 1);
			const int32 MaxX = FMath::Clamp(FMath::FloorToInt(FMax.X), 0, GD - 1);
			const int32 MaxY = FMath::Clamp(FMath::FloorToInt(FMax.Y), 0, GD - 1);
			const int32 MaxZ = FMath::Clamp(FMath::FloorToInt(FMax.Z), 0, GD - 1);
			for (int32 z = MinZ; z <= MaxZ; ++z)
			{
				for (int32 y = MinY; y <= MaxY; ++y)
				{
					const int32 RowBase = (z * GD + y) * GD;
					for (int32 x = MinX; x <= MaxX; ++x)
					{
						Cached.SpatialCells[RowBase + x].Add(ti);
					}
				}
			}
		}
	}

	return &MeshTriangleCache.Add(Mesh, MoveTemp(Cached));
}

void UBrickGISubsystem::GatherWorldTrianglesForBrick(const FIntVector3& GlobalBrick, TArray<FBrickGITriangleGPU>& OutTriangles)
{
	const FBox BrickBox = GetGlobalBrickBounds(GlobalBrick).ExpandBy(5.0); // Slight conservative margin
	constexpr int32 MaxTrisPerBrick = 16384;
	constexpr int32 MaxTrisPerPrimitive = 4096;

	struct FMatInfo
	{
		FLinearColor Albedo;
		FLinearColor Emissive;
		bool bTwoSided = false;
	};

	for (const auto& Pair : TrackedPrimitives)
	{
		if (OutTriangles.Num() >= MaxTrisPerBrick)
		{
			break;
		}
		UStaticMeshComponent* Comp = Pair.Key.Get();
		if (!Comp || !Comp->IsVisible() || !Comp->GetStaticMesh())
		{
			continue;
		}
		if (!Pair.Value.WorldBounds.Intersect(BrickBox))
		{
			continue;
		}
		if (Pair.Value.bIsInstanced)
		{
			int32 InstOverlaps = 0;
			if (!DoesInstancedStateIntersectBox(Pair.Value, BrickBox, InstOverlaps))
			{
				continue;
			}
		}

		const FBrickGICachedMeshTriangles* MeshTris = GetOrCacheMeshTriangles(Comp->GetStaticMesh());
		if (!MeshTris || MeshTris->Triangles.IsEmpty())
		{
			continue;
		}

		TArray<FTransform, TInlineAllocator<8>> ActiveXforms;
		if (Pair.Value.bIsInstanced)
		{
			UInstancedStaticMeshComponent* ISM = Cast<UInstancedStaticMeshComponent>(Comp);
			const FBox3f BrickBox3f(FVector3f(BrickBox.Min), FVector3f(BrickBox.Max));
			if (ISM)
			{
				const int32 NumInst = FMath::Min(ISM->GetInstanceCount(), Pair.Value.InstanceWorldBoxes.Num());
				for (int32 InstIdx = 0; InstIdx < NumInst && ActiveXforms.Num() < 16; ++InstIdx)
				{
					if (Pair.Value.InstanceWorldBoxes[InstIdx].Intersect(BrickBox3f))
					{
						FTransform IX;
						if (ISM->GetInstanceTransform(InstIdx, IX, true))
						{
							ActiveXforms.Add(IX);
						}
					}
				}
			}
			if (ActiveXforms.IsEmpty())
			{
				continue;
			}
		}
		else
		{
			ActiveXforms.Add(Pair.Value.WorldTransform);
		}

		TMap<int32, FMatInfo> MatColorCache;
		int32 PrimTriCount = 0;

		for (const FTransform& Xform : ActiveXforms)
		{
		const bool bMirroredXform = (Xform.GetDeterminant() < 0.0);

		auto ProcessTriangle = [&](const FBrickGICachedMeshTriangles::FLocalTri& LocalTri) -> bool
		{
			if (OutTriangles.Num() >= MaxTrisPerBrick || PrimTriCount >= MaxTrisPerPrimitive)
			{
				return false;
			}
			const FVector W0 = Xform.TransformPosition(FVector(LocalTri.V0));
			FVector W1 = Xform.TransformPosition(FVector(LocalTri.V1));
			FVector W2 = Xform.TransformPosition(FVector(LocalTri.V2));
			if (bMirroredXform)
			{
				Swap(W1, W2);
			}

			FBox TriBox(ForceInit);
			TriBox += W0;
			TriBox += W1;
			TriBox += W2;
			if (!TriBox.Intersect(BrickBox))
			{
				return true;
			}

			FMatInfo* MatInfo = MatColorCache.Find(LocalTri.MaterialIndex);
			if (!MatInfo)
			{
				FMatInfo Info;
				ExtractMaterialColors(Comp, LocalTri.MaterialIndex, Info.Albedo, Info.Emissive, Info.bTwoSided);
				MatInfo = &MatColorCache.Add(LocalTri.MaterialIndex, Info);
			}

			FBrickGITriangleGPU GpuTri;
			GpuTri.V0_AlbedoR = FVector4f(float(W0.X), float(W0.Y), float(W0.Z), MatInfo->Albedo.R);
			GpuTri.V1_AlbedoG = FVector4f(float(W1.X), float(W1.Y), float(W1.Z), MatInfo->Albedo.G);
			GpuTri.V2_AlbedoB = FVector4f(float(W2.X), float(W2.Y), float(W2.Z), MatInfo->Albedo.B);
			GpuTri.Emissive_Opacity = FVector4f(MatInfo->Emissive.R, MatInfo->Emissive.G, MatInfo->Emissive.B, 1.0f);
			OutTriangles.Add(GpuTri);
			++PrimTriCount;

			if (MatInfo->bTwoSided && OutTriangles.Num() < MaxTrisPerBrick && PrimTriCount < MaxTrisPerPrimitive)
			{
				FBrickGITriangleGPU BackTri = GpuTri;
				BackTri.V1_AlbedoG = FVector4f(float(W2.X), float(W2.Y), float(W2.Z), MatInfo->Albedo.G);
				BackTri.V2_AlbedoB = FVector4f(float(W1.X), float(W1.Y), float(W1.Z), MatInfo->Albedo.B);
				OutTriangles.Add(BackTri);
				++PrimTriCount;
			}
			return true;
		};

		if (MeshTris->bHasSpatialGrid)
		{
			const FBox LocalBrickBoxD = BrickBox.TransformBy(Xform.Inverse());
			const FVector3f LocalMin(LocalBrickBoxD.Min);
			const FVector3f LocalMax(LocalBrickBoxD.Max);
			if (!MeshTris->LocalBounds.Intersect(FBox3f(LocalMin, LocalMax)))
			{
				continue;
			}
			constexpr int32 GD = FBrickGICachedMeshTriangles::GridDim;
			const FVector3f Extent = (MeshTris->LocalBounds.Max - MeshTris->LocalBounds.Min).ComponentMax(FVector3f(1.0f));
			const FVector3f InvCell = FVector3f(float(GD)) / Extent;
			const FVector3f FMin = (LocalMin - MeshTris->LocalBounds.Min) * InvCell;
			const FVector3f FMax = (LocalMax - MeshTris->LocalBounds.Min) * InvCell;
			const int32 MinX = FMath::Clamp(FMath::FloorToInt(FMin.X), 0, GD - 1);
			const int32 MinY = FMath::Clamp(FMath::FloorToInt(FMin.Y), 0, GD - 1);
			const int32 MinZ = FMath::Clamp(FMath::FloorToInt(FMin.Z), 0, GD - 1);
			const int32 MaxX = FMath::Clamp(FMath::FloorToInt(FMax.X), 0, GD - 1);
			const int32 MaxY = FMath::Clamp(FMath::FloorToInt(FMax.Y), 0, GD - 1);
			const int32 MaxZ = FMath::Clamp(FMath::FloorToInt(FMax.Z), 0, GD - 1);

			TSet<int32> VisitedTris;
			bool bPrimFull = false;
			for (int32 z = MinZ; z <= MaxZ && !bPrimFull; ++z)
			{
				for (int32 y = MinY; y <= MaxY && !bPrimFull; ++y)
				{
					const int32 RowBase = (z * GD + y) * GD;
					for (int32 x = MinX; x <= MaxX && !bPrimFull; ++x)
					{
						for (int32 TriIdx : MeshTris->SpatialCells[RowBase + x])
						{
							bool bAlready = false;
							VisitedTris.Add(TriIdx, &bAlready);
							if (bAlready)
							{
								continue;
							}
							const auto& LocalTri = MeshTris->Triangles[TriIdx];
							if (LocalTri.MaxP.X < LocalMin.X || LocalTri.MinP.X > LocalMax.X ||
								LocalTri.MaxP.Y < LocalMin.Y || LocalTri.MinP.Y > LocalMax.Y ||
								LocalTri.MaxP.Z < LocalMin.Z || LocalTri.MinP.Z > LocalMax.Z)
							{
								continue;
							}
							if (!ProcessTriangle(LocalTri))
							{
								bPrimFull = true;
								break;
							}
						}
					}
				}
			}
		}
		else
		{
			for (const auto& LocalTri : MeshTris->Triangles)
			{
				if (!ProcessTriangle(LocalTri))
				{
					break;
				}
			}
		}
		} // end for (const FTransform& Xform : ActiveXforms)
	}
}

void UBrickGISubsystem::GatherSceneLights(TArray<FBrickGILightGPU>& OutLights, FLinearColor& OutSkyColor, bool bPreferDirectional, FStressStats* Stats) const
{
	OutLights.Reset();
	OutSkyColor = FLinearColor::Black;

	const int32 MaxLights = FMath::Clamp(CVarBrickGIMaxSceneLights.GetValueOnGameThread(), 1, 64);

	// Spec 008/015: Iterate cached TrackedLights (up to 64 components) instead of per-frame full-world TActorIterator<AActor>!
	for (const TWeakObjectPtr<ULightComponentBase>& WeakLight : TrackedLights)
	{
		ULightComponentBase* BaseComp = WeakLight.Get();
		if (!BaseComp || !BaseComp->IsVisible() || !BaseComp->bAffectsWorld ||
			!BaseComp->bAffectGlobalIllumination || BaseComp->Intensity <= 0.0f ||
			BaseComp->IndirectLightingIntensity <= 0.0f)
		{
			continue;
		}
		if (const AActor* Owner = BaseComp->GetOwner(); Owner && Owner->IsHidden())
		{
			continue;
		}

		if (USkyLightComponent* Sky = Cast<USkyLightComponent>(BaseComp))
		{
			OutSkyColor = Sky->GetLightColor() * (Sky->Intensity * Sky->IndirectLightingIntensity);
			continue;
		}

		if (Stats && (BaseComp->IsA<UDirectionalLightComponent>() || BaseComp->IsA<UPointLightComponent>() || BaseComp->IsA<URectLightComponent>()))
		{
			++Stats->Tracked;
		}
		if (OutLights.Num() >= MaxLights)
		{
			// Preserve the existing ordering until a directional light would be dropped.
			if (!bPreferDirectional || !BaseComp->IsA<UDirectionalLightComponent>())
			{
				continue;
			}
			const int32 Local = OutLights.FindLastByPredicate([](const FBrickGILightGPU& L) { return L.Color_Type.W != 0.0f; });
			if (Local == INDEX_NONE)
			{
				continue;
			}
			OutLights.RemoveAt(Local, 1, EAllowShrinking::No);
			if (Stats)
			{
				++Stats->Promoted;
			}
		}

		if (UDirectionalLightComponent* Dir = Cast<UDirectionalLightComponent>(BaseComp))
		{
			const FVector3f Forward = FVector3f(Dir->GetComponentRotation().Vector()).GetSafeNormal();
			const FLinearColor Col = Dir->GetColoredLightBrightness() * Dir->IndirectLightingIntensity;
			FBrickGILightGPU L;
			L.Position_Radius = FVector4f(-Forward.X, -Forward.Y, -Forward.Z, 0.0f);
			L.Color_Type = FVector4f(Col.R, Col.G, Col.B, 0.0f);
			L.Direction_CosOuter = FVector4f(Forward.X, Forward.Y, Forward.Z, -1.0f);
			L.ExtraParams = FVector4f::Zero();
			OutLights.Add(L);
		}
		else if (USpotLightComponent* Spot = Cast<USpotLightComponent>(BaseComp))
		{
			const FVector3f Pos = FVector3f(Spot->GetComponentLocation());
			const FVector3f Forward = FVector3f(Spot->GetComponentRotation().Vector()).GetSafeNormal();
			// Match UE / Lumen direct lighting units including color temperature and IndirectLightingIntensity.
			const FLinearColor Col = Spot->GetColoredLightBrightness() * Spot->IndirectLightingIntensity;
			const float ClampedInner = FMath::Clamp(Spot->InnerConeAngle, 0.0f, 89.0f);
			const float ClampedOuter = FMath::Clamp(Spot->OuterConeAngle, ClampedInner + 0.01f, 89.5f);
			const float CosInner = FMath::Cos(FMath::DegreesToRadians(ClampedInner));
			const float CosOuter = FMath::Cos(FMath::DegreesToRadians(ClampedOuter));
			const float InvCosDiff = 1.0f / FMath::Max(CosInner - CosOuter, 0.0001f);
			FBrickGILightGPU L;
			L.Position_Radius = FVector4f(Pos.X, Pos.Y, Pos.Z, Spot->AttenuationRadius);
			// Low 2 bits = light type; upper bits = 4 * FalloffExponent when the light has no inverse-squared falloff.
			const float FalloffPack = PackFalloff(*Spot);
			L.Color_Type = FVector4f(Col.R, Col.G, Col.B, 2.0f + FalloffPack);
			L.Direction_CosOuter = FVector4f(Forward.X, Forward.Y, Forward.Z, CosOuter);
			L.ExtraParams = FVector4f(CosInner, InvCosDiff, 0.0f, 0.0f);
			OutLights.Add(L);
		}
		else if (URectLightComponent* Rect = Cast<URectLightComponent>(BaseComp))
		{
			const FVector3f Pos = FVector3f(Rect->GetComponentLocation());
			const FVector3f Forward = FVector3f(Rect->GetComponentRotation().Vector()).GetSafeNormal();
			const FVector3f Right = FVector3f(Rect->GetRightVector()).GetSafeNormal();
			const FLinearColor Col = Rect->GetColoredLightBrightness() * Rect->IndirectLightingIntensity;
			const float HalfW = FMath::Max(Rect->SourceWidth * 0.5f, 1.0f);
			const float HalfH = FMath::Max(Rect->SourceHeight * 0.5f, 1.0f);
			const float AreaOverTwoPi = FMath::Max((Rect->SourceWidth * Rect->SourceHeight) / (2.0f * PI), 1.0f);
			// Spec 019 (Pack 12): Pack BarnDoorAngle cosine in Direction_CosOuter.W and quad Right roll angle in ExtraParams.W (0 extra struct bytes!)
			const float BarnDoorCos = FMath::Cos(FMath::DegreesToRadians(FMath::Clamp(Rect->BarnDoorAngle, 1.0f, 89.5f)));
			const FVector3f RefAxis = (FMath::Abs(Forward.Z) < 0.99f) ? FVector3f(0.0f, 0.0f, 1.0f) : FVector3f(1.0f, 0.0f, 0.0f);
			const FVector3f T0 = FVector3f::CrossProduct(RefAxis, Forward).GetSafeNormal();
			const FVector3f B0 = FVector3f::CrossProduct(Forward, T0);
			const float RightRollRad = FMath::Atan2(FVector3f::DotProduct(Right, B0), FVector3f::DotProduct(Right, T0));
			FBrickGILightGPU L;
			L.Position_Radius = FVector4f(Pos.X, Pos.Y, Pos.Z, Rect->AttenuationRadius);
			// URectLightComponent is always physically inverse-squared (FalloffPack = 0)
			L.Color_Type = FVector4f(Col.R, Col.G, Col.B, 3.0f);
			L.Direction_CosOuter = FVector4f(Forward.X, Forward.Y, Forward.Z, BarnDoorCos);
			L.ExtraParams = FVector4f(HalfW, HalfH, AreaOverTwoPi, RightRollRad);
			OutLights.Add(L);
		}
		else if (UPointLightComponent* Point = Cast<UPointLightComponent>(BaseComp))
		{
			const FVector3f Pos = FVector3f(Point->GetComponentLocation());
			const FLinearColor Col = Point->GetColoredLightBrightness() * Point->IndirectLightingIntensity;
			FBrickGILightGPU L;
			L.Position_Radius = FVector4f(Pos.X, Pos.Y, Pos.Z, Point->AttenuationRadius);
			const float FalloffPack = PackFalloff(*Point);
			L.Color_Type = FVector4f(Col.R, Col.G, Col.B, 1.0f + FalloffPack);
			L.Direction_CosOuter = FVector4f(0.0f, 0.0f, -1.0f, -1.0f);
			L.ExtraParams = FVector4f::Zero();
			OutLights.Add(L);
		}
	}
}

int32 UBrickGISubsystem::MarkChangedLights(const FBrickGIFrameUpload& Current, bool& bGlobal)
{
	const TSharedPtr<FBrickGIFrameUpload> Previous = GetLatestFrameUpload();
	if (!Previous || Previous->ResetGen != ResetGeneration)
	{
		return 0; // Initial and reset uploads already queue all new geometry.
	}

	bGlobal = Previous->SkyAmbientColor != Current.SkyAmbientColor ||
		LastSkyIntensity != CVarBrickGISkyIntensity.GetValueOnGameThread();
	TArray<FVector4f, TInlineAllocator<32>> Spheres;
	auto AddInfluence = [&](const FBrickGILightGPU& Light)
	{
		if (Light.Color_Type.W == 0.0f)
		{
			bGlobal = true;
		}
		else
		{
			Spheres.AddUnique(Light.Position_Radius);
		}
	};

	// Compare multisets of up to 64 lights. Ignore reordering but
	// account for duplicate lights, removals, and both ends of a moving light.
	uint64 Matched = 0ull;
	for (const FBrickGILightGPU& Old : Previous->Lights)
	{
		bool bFound = false;
		for (int32 I = 0; I < Current.Lights.Num() && I < 64; ++I)
		{
			if (!(Matched & (1ull << I)) && FMemory::Memcmp(&Old, &Current.Lights[I], sizeof(Old)) == 0)
			{
				Matched |= 1ull << I;
				bFound = true;
				break;
			}
		}
		if (!bFound)
		{
			AddInfluence(Old);
		}
	}
	for (int32 I = 0; I < Current.Lights.Num() && I < 64; ++I)
	{
		if (!(Matched & (1ull << I)))
		{
			AddInfluence(Current.Lights[I]);
		}
	}
	if (!bGlobal && Spheres.IsEmpty())
	{
		return 0;
	}

	int32 Count = 0;
	const float BrickSize = Current.VoxelSizeCm * BrickGIConstants::BrickVoxelDim;
	// Local shadow rays start 0.62 voxels from the voxel center, up to 0.12 outside the brick.
	const FVector3f Extent(0.5f * BrickSize + 0.125f * Current.VoxelSizeCm);
	for (const auto& Pair : BricksTable)
	{
		const FBrickRecord& Rec = Pair.Value;
		if (!Rec.bAllocated || !Rec.bVoxelized)
		{
			continue;
		}
		if (!bGlobal)
		{
			const FVector3f Center = (FVector3f(Pair.Key) + FVector3f(0.5f)) * BrickSize;
			const FBox3f Box(Center - Extent, Center + Extent);
			if (!Spheres.ContainsByPredicate([&](const FVector4f& S)
				{ return Box.ComputeSquaredDistanceToPoint(FVector3f(S.X, S.Y, S.Z)) <= FMath::Square(FMath::Max(S.W, 1.0f)); }))
			{
				continue;
			}
		}
		FRelightHint& Hint = RelightHints[GetBrickSlot(Rec)];
		Hint.ChangedGen = Rec.AllocationGen;
		// Spec 016: 2-bounce priority pulse (Direct + 2nd bounce) focused on camera-frustum bricks first!
		Hint.ChangedBounces = 2;
		++Count;
	}
	bPendingLightChanges |= Count > 0;
	return Count;
}

bool UBrickGISubsystem::DetectLightStepChange(const FBrickGIFrameUpload& Current, FVector4f& OutBurstSphere) const
{
	OutBurstSphere = FVector4f::Zero();
	const TSharedPtr<FBrickGIFrameUpload> Previous = GetLatestFrameUpload();
	if (!Previous || Previous->ResetGen != ResetGeneration)
	{
		return false;
	}

	auto ColorLum = [](const FVector3f& C) -> float
	{
		return 0.2126f * C.X + 0.7152f * C.Y + 0.0722f * C.Z;
	};
	const float CurSkyInt = CVarBrickGISkyIntensity.GetValueOnGameThread();
	const float PrevSkyLum = ColorLum(FVector3f(Previous->SkyAmbientColor.R, Previous->SkyAmbientColor.G, Previous->SkyAmbientColor.B) * LastSkyIntensity);
	const float CurSkyLum  = ColorLum(FVector3f(Current.SkyAmbientColor.R,  Current.SkyAmbientColor.G,  Current.SkyAmbientColor.B)  * CurSkyInt);
	const bool bSkyStep = FMath::Abs(CurSkyLum - PrevSkyLum) > FMath::Max(0.03f, 0.12f * FMath::Max(PrevSkyLum, CurSkyLum));

	bool bGlobalStep = bSkyStep;
	FBox3f LocalBounds(ForceInit);
	bool bHasLocalStep = false;

	// Pair lights greedily by type + nearest position so smooth continuous sun/point drift (< 12% intensity/tick)
	// does NOT trigger a burst, while toggles, spawns/removals, big moves, or step brightness jumps DO!
	uint64 Matched = 0ull;
	auto IsDirectional = [](const FBrickGILightGPU& L) { return (uint32(L.Color_Type.W + 0.5f) & 3u) == 0u; };
	auto AccumLocal = [&](const FBrickGILightGPU& L)
	{
		const FVector3f P(L.Position_Radius.X, L.Position_Radius.Y, L.Position_Radius.Z);
		// Expand beyond direct attenuation radius so 1st/2nd indirect bounce walls around the toggled light get full N8 burst
		const float R = FMath::Max(L.Position_Radius.W * 1.6f, 350.0f) + 250.0f;
		LocalBounds += FBox3f(P - FVector3f(R), P + FVector3f(R));
		bHasLocalStep = true;
	};

	for (const FBrickGILightGPU& Old : Previous->Lights)
	{
		const bool bOldDir = IsDirectional(Old);
		int32 BestIdx = -1;
		float BestDistSq = FLT_MAX;
		for (int32 i = 0; i < Current.Lights.Num() && i < 64; ++i)
		{
			if (Matched & (1ull << i)) continue;
			const FBrickGILightGPU& Cur = Current.Lights[i];
			if (IsDirectional(Cur) != bOldDir) continue;
			if (bOldDir)
			{
				const FVector3f D0(Old.Position_Radius.X, Old.Position_Radius.Y, Old.Position_Radius.Z);
				const FVector3f D1(Cur.Position_Radius.X, Cur.Position_Radius.Y, Cur.Position_Radius.Z);
				const float Ang = 1.0f - FVector3f::DotProduct(D0.GetSafeNormal(), D1.GetSafeNormal());
				if (Ang < BestDistSq) { BestDistSq = Ang; BestIdx = i; }
			}
			else
			{
				const FVector3f P0(Old.Position_Radius.X, Old.Position_Radius.Y, Old.Position_Radius.Z);
				const FVector3f P1(Cur.Position_Radius.X, Cur.Position_Radius.Y, Cur.Position_Radius.Z);
				const float DSq = FVector3f::DistSquared(P0, P1);
				if (DSq < BestDistSq) { BestDistSq = DSq; BestIdx = i; }
			}
		}
		if (BestIdx < 0)
		{
			if (bOldDir) bGlobalStep = true;
			else AccumLocal(Old);
		}
		else
		{
			Matched |= (1ull << BestIdx);
			const FBrickGILightGPU& Cur = Current.Lights[BestIdx];
			const float OldLum = ColorLum(FVector3f(Old.Color_Type.X, Old.Color_Type.Y, Old.Color_Type.Z));
			const float CurLum = ColorLum(FVector3f(Cur.Color_Type.X, Cur.Color_Type.Y, Cur.Color_Type.Z));
			const float LumDiff = FMath::Abs(CurLum - OldLum);
			if (bOldDir)
			{
				if (BestDistSq > 0.01f || LumDiff > FMath::Max(0.15f, 0.12f * FMath::Max(OldLum, CurLum)))
				{
					bGlobalStep = true;
				}
			}
			else
			{
				if (BestDistSq > (25.0f * 25.0f) || LumDiff > FMath::Max(0.10f, 0.15f * FMath::Max(OldLum, CurLum)))
				{
					AccumLocal(Old);
					AccumLocal(Cur);
				}
			}
		}
	}
	for (int32 i = 0; i < Current.Lights.Num() && i < 64; ++i)
	{
		if (Matched & (1ull << i)) continue;
		if (IsDirectional(Current.Lights[i])) bGlobalStep = true;
		else AccumLocal(Current.Lights[i]);
	}

	if (bGlobalStep)
	{
		OutBurstSphere = FVector4f(0.0f, 0.0f, 0.0f, -1.0f); // w < 0 => global step burst
		return true;
	}
	if (bHasLocalStep && LocalBounds.IsValid)
	{
		const FVector3f Center = LocalBounds.GetCenter();
		const float Radius = LocalBounds.GetExtent().Size() + 400.0f;
		OutBurstSphere = FVector4f(Center.X, Center.Y, Center.Z, Radius);
		return true;
	}
	return false;
}

bool UBrickGISubsystem::UpdateHitFeedback(int32 Mode, bool& bStale, FStressStats& Stats)
{
	if (Mode != LastFeedbackMode)
	{
		FeedbackStartFrame = FrameCounter;
		LatestFeedbackFrame = 0;
		LatestHitFrame = 0;
		LastFeedbackMode = Mode;
	}
	if (Mode == 0)
	{
		return false;
	}
	const auto Extension = FMobileBrickGIModule::Get().GetViewExtension();
	FBrickGIHitFeedback Feedback;
	if (!Extension || !Extension->ConsumeHitFeedback(GetWorld(), Feedback))
	{
		return false;
	}
	if (Feedback.ResetGen != ResetGeneration || Feedback.FrameIndex < FeedbackStartFrame ||
		Feedback.FrameIndex <= LatestFeedbackFrame || Feedback.FrameIndex > FrameCounter ||
		FrameCounter - Feedback.FrameIndex > MaxHitAge)
	{
		bStale = true;
		return false;
	}
	LatestFeedbackFrame = Feedback.FrameIndex;
	for (uint32 Word = 0; Word < FBrickGIHitFeedback::NumWords; ++Word)
	{
		uint32 Bits = Feedback.Mirror[Word] | (Mode == 2 ? Feedback.Diffuse[Word] : 0u);
		if (Bits)
		{
			LatestHitFrame = Feedback.FrameIndex;
		}
		while (Bits)
		{
			const uint32 Bit = FMath::CountTrailingZeros(Bits);
			FRelightHint& Hint = RelightHints[Word * 32u + Bit];
			Bits &= Bits - 1u;
			if (Feedback.MaxAllocationGen < Hint.OccupantGen)
			{
				// The submitted hit refers to the previous owner of a recycled slot.
				++Stats.StaleSlots;
				continue;
			}
			Hint.HitFrame = Feedback.FrameIndex;
			Hint.HitMaxGen = Feedback.MaxAllocationGen;
			Hint.bMirror = (Feedback.Mirror[Word] & (1u << Bit)) != 0;
		}
	}
	return true;
}

void UBrickGISubsystem::BuildInstancedSpatialCache(UStaticMeshComponent* Comp, FBrickGIPrimitiveState& OutState)
{
	OutState.bIsInstanced = false;
	OutState.bIsHISM = false;
	OutState.CachedInstanceCount = 0;
	OutState.InstanceWorldBoxes.Reset();
	OutState.SpatialCellHeads.Reset();
	OutState.SpatialCellIndices.Reset();
	OutState.HismGpuData.Reset();

	UInstancedStaticMeshComponent* ISM = Cast<UInstancedStaticMeshComponent>(Comp);
	if (!ISM || !ISM->GetStaticMesh())
	{
		return;
	}
	const int32 NumInst = ISM->GetInstanceCount();
	OutState.bIsInstanced = true;
	OutState.bIsHISM = ISM->IsA<UHierarchicalInstancedStaticMeshComponent>();
	OutState.CachedInstanceCount = NumInst;
	if (NumInst <= 0)
	{
		return;
	}

	const FBox LocalBox = ISM->GetStaticMesh()->GetBoundingBox();
	if (!LocalBox.IsValid)
	{
		return;
	}

	// Spec 027 (Pack 20-C): Build persistent GPU instance data (3x4 world transform + AABB center/extent) in the same loop!
	TSharedPtr<FBrickGIFrameUpload::FBrickGIHismGpuData> GpuData = MakeShared<FBrickGIFrameUpload::FBrickGIHismGpuData>();
	GpuData->PrimId = Comp->GetPrimitiveSceneId().PrimIDValue;
	GpuData->Version = ++NextHismGpuVersion;
	GpuData->WorldBounds = Comp->Bounds.GetBox();
	GpuData->StaticMeshRenderData = ISM->GetStaticMesh()->GetRenderData();
	FLinearColor MatAlbedo(0.45f, 0.48f, 0.42f, 1.0f);
	FLinearColor MatEmissive = FLinearColor::Black;
	bool bMatTwoSided = false;
	ExtractMaterialColors(Comp, 0, MatAlbedo, MatEmissive, bMatTwoSided);
	GpuData->AlbedoAndFlags = FVector4f(MatAlbedo.R, MatAlbedo.G, MatAlbedo.B, bMatTwoSided ? 1.0f : 0.0f);
	GpuData->InstanceVec4s.Reserve(NumInst * 5);

	OutState.InstanceWorldBoxes.Reserve(NumInst);
	FVector2f MinXY(FLT_MAX, FLT_MAX);
	FVector2f MaxXY(-FLT_MAX, -FLT_MAX);
	for (int32 i = 0; i < NumInst; ++i)
	{
		FTransform InstWorldXform;
		if (!ISM->GetInstanceTransform(i, InstWorldXform, /*bWorldSpace=*/true))
		{
			continue;
		}
		const FBox InstWorldBox = LocalBox.TransformBy(InstWorldXform);
		if (!InstWorldBox.IsValid)
		{
			continue;
		}
		const FBox3f B3f(FVector3f(InstWorldBox.Min), FVector3f(InstWorldBox.Max));
		OutState.InstanceWorldBoxes.Add(B3f);
		MinXY.X = FMath::Min(MinXY.X, B3f.Min.X);
		MinXY.Y = FMath::Min(MinXY.Y, B3f.Min.Y);
		MaxXY.X = FMath::Max(MaxXY.X, B3f.Max.X);
		MaxXY.Y = FMath::Max(MaxXY.Y, B3f.Max.Y);

		const FMatrix44f M = FMatrix44f(InstWorldXform.ToMatrixWithScale());
		GpuData->InstanceVec4s.Add(FVector4f(M.M[0][0], M.M[1][0], M.M[2][0], M.M[3][0]));
		GpuData->InstanceVec4s.Add(FVector4f(M.M[0][1], M.M[1][1], M.M[2][1], M.M[3][1]));
		GpuData->InstanceVec4s.Add(FVector4f(M.M[0][2], M.M[1][2], M.M[2][2], M.M[3][2]));
		GpuData->InstanceVec4s.Add(FVector4f(B3f.GetCenter(), 0.0f));
		GpuData->InstanceVec4s.Add(FVector4f(B3f.GetExtent(), 0.0f));
	}

	const int32 ValidCount = OutState.InstanceWorldBoxes.Num();
	if (ValidCount <= 0)
	{
		return;
	}
	GpuData->NumInstances = ValidCount;
	OutState.HismGpuData = MoveTemp(GpuData);

	constexpr int32 GDim = FBrickGIPrimitiveState::SpatialGridDim;
	constexpr int32 NumCells = GDim * GDim;
	const FVector2f SpanXY(FMath::Max(MaxXY.X - MinXY.X, 1.0f), FMath::Max(MaxXY.Y - MinXY.Y, 1.0f));
	OutState.GridMinXY = MinXY;
	OutState.GridInvCellXY = FVector2f(float(GDim) / SpanXY.X, float(GDim) / SpanXY.Y);

	TArray<int32> Counts;
	Counts.SetNumZeroed(NumCells);
	auto ClampCell = [](float V) -> int32 { return FMath::Clamp(FMath::FloorToInt(V), 0, GDim - 1); };

	for (int32 i = 0; i < ValidCount; ++i)
	{
		const FBox3f& B = OutState.InstanceWorldBoxes[i];
		const int32 X0 = ClampCell((B.Min.X - MinXY.X) * OutState.GridInvCellXY.X);
		const int32 X1 = ClampCell((B.Max.X - MinXY.X) * OutState.GridInvCellXY.X);
		const int32 Y0 = ClampCell((B.Min.Y - MinXY.Y) * OutState.GridInvCellXY.Y);
		const int32 Y1 = ClampCell((B.Max.Y - MinXY.Y) * OutState.GridInvCellXY.Y);
		for (int32 y = Y0; y <= Y1; ++y)
		{
			for (int32 x = X0; x <= X1; ++x)
			{
				++Counts[y * GDim + x];
			}
		}
	}

	OutState.SpatialCellHeads.SetNumUninitialized(NumCells + 1);
	int32 TotalRefs = 0;
	for (int32 c = 0; c < NumCells; ++c)
	{
		OutState.SpatialCellHeads[c] = TotalRefs;
		TotalRefs += Counts[c];
	}
	OutState.SpatialCellHeads[NumCells] = TotalRefs;

	OutState.SpatialCellIndices.SetNumUninitialized(TotalRefs);
	TArray<int32> WriteCursor = OutState.SpatialCellHeads;
	for (int32 i = 0; i < ValidCount; ++i)
	{
		const FBox3f& B = OutState.InstanceWorldBoxes[i];
		const int32 X0 = ClampCell((B.Min.X - MinXY.X) * OutState.GridInvCellXY.X);
		const int32 X1 = ClampCell((B.Max.X - MinXY.X) * OutState.GridInvCellXY.X);
		const int32 Y0 = ClampCell((B.Min.Y - MinXY.Y) * OutState.GridInvCellXY.Y);
		const int32 Y1 = ClampCell((B.Max.Y - MinXY.Y) * OutState.GridInvCellXY.Y);
		for (int32 y = Y0; y <= Y1; ++y)
		{
			for (int32 x = X0; x <= X1; ++x)
			{
				const int32 Cell = y * GDim + x;
				OutState.SpatialCellIndices[WriteCursor[Cell]++] = i;
			}
		}
	}
}

bool UBrickGISubsystem::DoesInstancedStateIntersectBox(const FBrickGIPrimitiveState& State, const FBox& QueryBox, int32& OutOverlapCount)
{
	OutOverlapCount = 0;
	if (!State.bIsInstanced || State.InstanceWorldBoxes.IsEmpty() || !State.WorldBounds.Intersect(QueryBox))
	{
		return false;
	}
	const FBox3f Q3f(FVector3f(QueryBox.Min), FVector3f(QueryBox.Max));
	if (State.SpatialCellHeads.Num() != FBrickGIPrimitiveState::SpatialGridDim * FBrickGIPrimitiveState::SpatialGridDim + 1)
	{
		for (const FBox3f& B : State.InstanceWorldBoxes)
		{
			if (B.Intersect(Q3f))
			{
				++OutOverlapCount;
				if (OutOverlapCount >= 8) break;
			}
		}
		return OutOverlapCount > 0;
	}

	constexpr int32 GDim = FBrickGIPrimitiveState::SpatialGridDim;
	auto ClampCell = [](float V) -> int32 { return FMath::Clamp(FMath::FloorToInt(V), 0, GDim - 1); };
	const int32 X0 = ClampCell((Q3f.Min.X - State.GridMinXY.X) * State.GridInvCellXY.X);
	const int32 X1 = ClampCell((Q3f.Max.X - State.GridMinXY.X) * State.GridInvCellXY.X);
	const int32 Y0 = ClampCell((Q3f.Min.Y - State.GridMinXY.Y) * State.GridInvCellXY.Y);
	const int32 Y1 = ClampCell((Q3f.Max.Y - State.GridMinXY.Y) * State.GridInvCellXY.Y);

	for (int32 y = Y0; y <= Y1; ++y)
	{
		for (int32 x = X0; x <= X1; ++x)
		{
			const int32 Cell = y * GDim + x;
			const int32 Start = State.SpatialCellHeads[Cell];
			const int32 End = State.SpatialCellHeads[Cell + 1];
			for (int32 k = Start; k < End; ++k)
			{
				const int32 InstIdx = State.SpatialCellIndices[k];
				if (State.InstanceWorldBoxes[InstIdx].Intersect(Q3f))
				{
					++OutOverlapCount;
					if (OutOverlapCount >= 8)
					{
						return true;
					}
				}
			}
		}
	}
	return OutOverlapCount > 0;
}

void UBrickGISubsystem::RecycleOutOfRangeBricks(TArray<FBrickGIClearBrickGPU>& OutClears)
{
	TArray<FIntVector3> ToRemove;
	for (const auto& Pair : BricksTable)
	{
		if (!IsGlobalBrickInMapBox(Pair.Key) || Pair.Value.bRemove)
		{
			ToRemove.Add(Pair.Key);
		}
	}

	for (const FIntVector3& Key : ToRemove)
	{
		if (FBrickRecord* Rec = BricksTable.Find(Key))
		{
			if (Rec->bAllocated)
			{
				if (IsGlobalBrickInMapBox(Key))
				{
					FBrickGIClearBrickGPU ClearCmd;
					ClearCmd.BrickCoord = GlobalToLocalBrick(Key);
					ClearCmd.AtlasBiasPacked = uint32(Rec->AtlasBias.X) | (uint32(Rec->AtlasBias.Y) << 16);
					OutClears.Add(ClearCmd);
				}
				UnregisterActiveFarSlot(*Rec);
				BrickAllocator.Free(Rec->AtlasBias);
				VisFacesAllocator.FreePagesList(Rec->PageList);
			}
		}
		BricksTable.Remove(Key);
		ActiveBrickKeys.RemoveSingleSwap(Key);
		BricksLitWhileVoxelizing.Remove(Key);
	}
	if (!ToRemove.IsEmpty())
	{
		auto Removed = [this](const FIntVector3& Coord) { return !BricksTable.Contains(Coord); };
		CandidateBricks.RemoveAllSwap(Removed, EAllowShrinking::No);
		WaitForInjectBricks.RemoveAll(Removed);
		bFarCandidatesDirtySort = true;
	}
}

// Spec 021 (Pack 14): Sample 16x16 terrain heightfield ONCE per LandscapeComponent (zero runtime physics LineTrace during flight!)
void UBrickGISubsystem::BuildLandscapeHeightCache(UWorld* World, UPrimitiveComponent* LandComp, const FBox& LandBounds, FBrickGILandscapeHeightCache& OutCache)
{
	OutCache.WorldBounds = LandBounds;
	OutCache.bHasValidHits = false;
	constexpr int32 Dim = FBrickGILandscapeHeightCache::GridDim;
	OutCache.HeightsZ.Init(FLT_MAX, Dim * Dim);
	if (!World || !LandComp || !LandBounds.IsValid)
	{
		return;
	}
	const AActor* LandOwner = LandComp->GetOwner();
	if (!LandOwner)
	{
		return;
	}
	const double SpanX = FMath::Max(LandBounds.Max.X - LandBounds.Min.X, 1.0);
	const double SpanY = FMath::Max(LandBounds.Max.Y - LandBounds.Min.Y, 1.0);
	const double StepX = SpanX / double(Dim);
	const double StepY = SpanY / double(Dim);
	const double TraceTop = LandBounds.Max.Z + 500.0;
	const double TraceBot = LandBounds.Min.Z - 500.0;
	FCollisionQueryParams QParams(SCENE_QUERY_STAT(BrickGILandscapeCache), false);
	const FCollisionObjectQueryParams ObjParams(ECC_WorldStatic);
	TArray<FHitResult> Hits;
	for (int32 iy = 0; iy < Dim; ++iy)
	{
		const double Cy = LandBounds.Min.Y + (iy + 0.5) * StepY;
		for (int32 ix = 0; ix < Dim; ++ix)
		{
			const double Cx = LandBounds.Min.X + (ix + 0.5) * StepX;
			Hits.Reset();
			if (World->LineTraceMultiByObjectType(Hits, FVector(Cx, Cy, TraceTop), FVector(Cx, Cy, TraceBot), ObjParams, QParams))
			{
				for (const FHitResult& Hit : Hits)
				{
					if (Hit.GetActor() == LandOwner)
					{
						OutCache.HeightsZ[iy * Dim + ix] = float(Hit.ImpactPoint.Z);
						OutCache.bHasValidHits = true;
						break;
					}
				}
			}
		}
	}
}

// Spec 027 (Pack 20): Build world-persistent unified 2D terrain height+albedo texture ONCE per world via O(1) ALandscapeProxy::GetHeightAtLocation (ZERO physics LineTraces!)
void UBrickGISubsystem::BuildUnifiedTerrainHeightfield(UWorld* World, const TArray<ALandscapeProxy*>& LandscapeProxies)
{
	if (!World || LandscapeProxies.IsEmpty())
	{
		return;
	}
	FBox UnionBounds(ForceInit);
	for (ALandscapeProxy* Proxy : LandscapeProxies)
	{
		if (Proxy)
		{
			const FBox B = Proxy->GetComponentsBoundingBox(true);
			if (B.IsValid)
			{
				UnionBounds += B;
			}
		}
	}
	if (!UnionBounds.IsValid)
	{
		return;
	}
	const double SpanX = FMath::Max(UnionBounds.Max.X - UnionBounds.Min.X, 100.0);
	const double SpanY = FMath::Max(UnionBounds.Max.Y - UnionBounds.Min.Y, 100.0);
	const double MaxSpan = FMath::Max(SpanX, SpanY);
	const int32 Dim = (MaxSpan > 100000.0) ? 512 : 256;

	TSharedPtr<FBrickGIFrameUpload::FBrickGITerrainHeightfieldData> Data = MakeShared<FBrickGIFrameUpload::FBrickGITerrainHeightfieldData>();
	Data->WorldMinCm  = FVector2f(float(UnionBounds.Min.X), float(UnionBounds.Min.Y));
	Data->WorldSizeCm = FVector2f(float(SpanX), float(SpanY));
	Data->MinZCm      = float(UnionBounds.Min.Z);
	Data->MaxZCm      = float(UnionBounds.Max.Z);
	Data->Dim         = Dim;
	Data->Version     = ++TerrainHeightfieldVersion;
	Data->HeightsZ.Init(FLT_MAX, Dim * Dim);
	Data->AlbedoColors.SetNumUninitialized(Dim * Dim);

	const double StepX = SpanX / double(Dim);
	const double StepY = SpanY / double(Dim);
	float ObsMinZ = FLT_MAX;
	float ObsMaxZ = -FLT_MAX;
	for (int32 iy = 0; iy < Dim; ++iy)
	{
		const double Wy = UnionBounds.Min.Y + (double(iy) + 0.5) * StepY;
		const int32 Row = iy * Dim;
		for (int32 ix = 0; ix < Dim; ++ix)
		{
			const double Wx = UnionBounds.Min.X + (double(ix) + 0.5) * StepX;
			float BestH = FLT_MAX;
			for (ALandscapeProxy* Proxy : LandscapeProxies)
			{
				if (!Proxy) continue;
				TOptional<float> H = Proxy->GetHeightAtLocation(FVector(Wx, Wy, 0.0));
				if (H.IsSet())
				{
					BestH = H.GetValue();
					break;
				}
			}
			Data->HeightsZ[Row + ix] = BestH;
			if (BestH < FLT_MAX * 0.5f)
			{
				ObsMinZ = FMath::Min(ObsMinZ, BestH);
				ObsMaxZ = FMath::Max(ObsMaxZ, BestH);
			}
		}
	}
	if (ObsMinZ <= ObsMaxZ)
	{
		Data->MinZCm = ObsMinZ;
		Data->MaxZCm = ObsMaxZ;
	}

	// Synthesize natural valley/grass/rock terrain albedo from elevation & slope (linear RGB packed into FColor)
	const float ZSpan = FMath::Max(Data->MaxZCm - Data->MinZCm, 100.0f);
	const FLinearColor ValleyGrass(0.18f, 0.24f, 0.11f, 1.0f);
	const FLinearColor HillMeadow (0.24f, 0.27f, 0.14f, 1.0f);
	const FLinearColor RockSlope  (0.28f, 0.25f, 0.21f, 1.0f);
	for (int32 iy = 0; iy < Dim; ++iy)
	{
		const int32 yL = FMath::Max(iy - 1, 0);
		const int32 yR = FMath::Min(iy + 1, Dim - 1);
		for (int32 ix = 0; ix < Dim; ++ix)
		{
			const int32 xL = FMath::Max(ix - 1, 0);
			const int32 xR = FMath::Min(ix + 1, Dim - 1);
			const float H  = Data->HeightsZ[iy * Dim + ix];
			float HL = Data->HeightsZ[iy * Dim + xL]; if (HL > FLT_MAX * 0.5f) HL = H;
			float HR = Data->HeightsZ[iy * Dim + xR]; if (HR > FLT_MAX * 0.5f) HR = H;
			float HD = Data->HeightsZ[yL * Dim + ix]; if (HD > FLT_MAX * 0.5f) HD = H;
			float HU = Data->HeightsZ[yR * Dim + ix]; if (HU > FLT_MAX * 0.5f) HU = H;
			const float dX = (HR - HL) / float(FMath::Max(2.0 * StepX, 1.0));
			const float dY = (HU - HD) / float(FMath::Max(2.0 * StepY, 1.0));
			const float Slope = FMath::Clamp(FMath::Sqrt(dX * dX + dY * dY) * 1.4f, 0.0f, 1.0f);
			const float ElevT = (H < FLT_MAX * 0.5f) ? FMath::Clamp((H - Data->MinZCm) / ZSpan, 0.0f, 1.0f) : 0.0f;
			FLinearColor C = FMath::Lerp(ValleyGrass, HillMeadow, ElevT);
			C = FMath::Lerp(C, RockSlope, FMath::SmoothStep(0.25f, 0.75f, Slope));
			Data->AlbedoColors[iy * Dim + ix] = FColor(
				uint8(FMath::Clamp(C.R * 255.0f + 0.5f, 0.0f, 255.0f)),
				uint8(FMath::Clamp(C.G * 255.0f + 0.5f, 0.0f, 255.0f)),
				uint8(FMath::Clamp(C.B * 255.0f + 0.5f, 0.0f, 255.0f)),
				255);
		}
	}
	CachedTerrainHeightfield = Data;
}

bool UBrickGISubsystem::DoesUnifiedTerrainIntersectBox(const FBrickGIFrameUpload::FBrickGITerrainHeightfieldData& Data, const FBox& QueryBox, float PadZCm)
{
	if (Data.Dim <= 0 || Data.HeightsZ.Num() != Data.Dim * Data.Dim)
	{
		return false;
	}
	const double MinX = double(Data.WorldMinCm.X);
	const double MinY = double(Data.WorldMinCm.Y);
	const double MaxX = MinX + double(Data.WorldSizeCm.X);
	const double MaxY = MinY + double(Data.WorldSizeCm.Y);
	if (QueryBox.Max.X < MinX || QueryBox.Min.X > MaxX || QueryBox.Max.Y < MinY || QueryBox.Min.Y > MaxY)
	{
		return false;
	}
	if (QueryBox.Max.Z + double(PadZCm) < double(Data.MinZCm) || QueryBox.Min.Z - double(PadZCm) > double(Data.MaxZCm))
	{
		return false;
	}
	const int32 Dim = Data.Dim;
	const double InvSpanX = double(Dim) / FMath::Max(double(Data.WorldSizeCm.X), 1.0);
	const double InvSpanY = double(Dim) / FMath::Max(double(Data.WorldSizeCm.Y), 1.0);
	const int32 MinIx = FMath::Clamp(FMath::FloorToInt((QueryBox.Min.X - MinX) * InvSpanX), 0, Dim - 1);
	const int32 MaxIx = FMath::Clamp(FMath::FloorToInt((QueryBox.Max.X - MinX) * InvSpanX), 0, Dim - 1);
	const int32 MinIy = FMath::Clamp(FMath::FloorToInt((QueryBox.Min.Y - MinY) * InvSpanY), 0, Dim - 1);
	const int32 MaxIy = FMath::Clamp(FMath::FloorToInt((QueryBox.Max.Y - MinY) * InvSpanY), 0, Dim - 1);
	const double QMinZ = QueryBox.Min.Z - double(PadZCm);
	const double QMaxZ = QueryBox.Max.Z + double(PadZCm);
	const float* RESTRICT HData = Data.HeightsZ.GetData();
	for (int32 iy = MinIy; iy <= MaxIy; ++iy)
	{
		const int32 Row = iy * Dim;
		for (int32 ix = MinIx; ix <= MaxIx; ++ix)
		{
			const float Hz = HData[Row + ix];
			if (Hz < FLT_MAX * 0.5f && double(Hz) >= QMinZ && double(Hz) <= QMaxZ)
			{
				return true;
			}
		}
	}
	return false;
}

bool UBrickGISubsystem::DoesLandscapeCacheIntersectBox(const FBrickGILandscapeHeightCache& Cache, const FBox& QueryBox, float PadZCm)
{
	if (!Cache.WorldBounds.IsValid || !Cache.WorldBounds.Intersect(QueryBox))
	{
		return false;
	}
	if (!Cache.bHasValidHits)
	{
		return true;
	}
	constexpr int32 Dim = FBrickGILandscapeHeightCache::GridDim;
	const double InvSpanX = double(Dim) / FMath::Max(Cache.WorldBounds.Max.X - Cache.WorldBounds.Min.X, 1.0);
	const double InvSpanY = double(Dim) / FMath::Max(Cache.WorldBounds.Max.Y - Cache.WorldBounds.Min.Y, 1.0);
	const int32 MinIx = FMath::Clamp(FMath::FloorToInt((QueryBox.Min.X - Cache.WorldBounds.Min.X) * InvSpanX), 0, Dim - 1);
	const int32 MaxIx = FMath::Clamp(FMath::FloorToInt((QueryBox.Max.X - Cache.WorldBounds.Min.X) * InvSpanX), 0, Dim - 1);
	const int32 MinIy = FMath::Clamp(FMath::FloorToInt((QueryBox.Min.Y - Cache.WorldBounds.Min.Y) * InvSpanY), 0, Dim - 1);
	const int32 MaxIy = FMath::Clamp(FMath::FloorToInt((QueryBox.Max.Y - Cache.WorldBounds.Min.Y) * InvSpanY), 0, Dim - 1);
	const double QMinZ = QueryBox.Min.Z - double(PadZCm);
	const double QMaxZ = QueryBox.Max.Z + double(PadZCm);
	for (int32 iy = MinIy; iy <= MaxIy; ++iy)
	{
		const int32 Row = iy * Dim;
		for (int32 ix = MinIx; ix <= MaxIx; ++ix)
		{
			const float Hz = Cache.HeightsZ[Row + ix];
			if (Hz < FLT_MAX * 0.5f && double(Hz) >= QMinZ && double(Hz) <= QMaxZ)
			{
				return true;
			}
		}
	}
	return false;
}

// Spec 021 (Pack 14): O(1)-bounded single-pass strided distance + backface-weighted (2.5x) LRU eviction with stationary cooldown.
bool UBrickGISubsystem::EvictFurthestFarBricks(
	int32 NeededBrickSlots,
	int32 NeededPageSlots,
	float NewBrickScore,
	const FVector3f& CamPos,
	const FVector3f& CamForward,
	TArray<FBrickGIClearBrickGPU>& OutClears,
	bool bForceForNear)
{
	if (CVarBrickGILRUEviction.GetValueOnGameThread() == 0 || ActiveBrickKeys.IsEmpty())
	{
		return false;
	}

	if (!bForceForNear && FrameCounter > LastFailedFarEvictFrame && (FrameCounter - LastFailedFarEvictFrame) < 15ull)
	{
		if (FVector3f::DistSquared(CamPos, LastFailedFarEvictCamPos) < (200.0f * 200.0f))
		{
			return false;
		}
	}

	const float BrickSizeCm = GetBrickCellSizeCm();
	const uint64 MinAgeFrames = bForceForNear ? 8ull : 30ull;
	const float ScoreThreshold = bForceForNear ? 0.0f : (NewBrickScore * 1.25f);

	constexpr int32 MaxEvictsPerCall = 8;
	struct FEvictCandidate
	{
		float Score;
		FIntVector3 Key;
	};
	FEvictCandidate TopK[MaxEvictsPerCall];
	int32 TopKCount = 0;
	float MinTopScore = -1.0f;
	int32 MinTopIdx = 0;

	const int32 TotalActive = ActiveBrickKeys.Num();
	const int32 SampleBudget = FMath::Min(TotalActive, bForceForNear ? 512 : 256);
	const int32 Stride = FMath::Max(1, TotalActive / SampleBudget);
	if (EvictScanCursor >= TotalActive)
	{
		EvictScanCursor = 0;
	}

	for (int32 s = 0; s < SampleBudget; ++s)
	{
		const int32 Idx = (EvictScanCursor + s * Stride) % TotalActive;
		const FIntVector3& Key = ActiveBrickKeys[Idx];
		const FVector3f Center(
			(Key.X + 0.5f) * BrickSizeCm,
			(Key.Y + 0.5f) * BrickSizeCm,
			(Key.Z + 0.5f) * BrickSizeCm);
		const FVector3f Delta = Center - CamPos;
		const float DistSq = Delta.SizeSquared();
		const bool bBehind = FVector3f::DotProduct(Delta, CamForward) < 0.0f;
		const float EvictScore = DistSq * (bBehind ? 2.5f : 1.0f);
		if (EvictScore <= ScoreThreshold)
		{
			continue;
		}
		if (TopKCount == MaxEvictsPerCall && EvictScore <= MinTopScore)
		{
			continue;
		}
		const FBrickRecord* Rec = BricksTable.Find(Key);
		if (!Rec || !Rec->bAllocated)
		{
			continue;
		}
		if (FrameCounter > Rec->AllocatedFrame && (FrameCounter - Rec->AllocatedFrame) < MinAgeFrames)
		{
			continue;
		}
		if (TopKCount < MaxEvictsPerCall)
		{
			TopK[TopKCount++] = { EvictScore, Key };
			if (TopKCount == MaxEvictsPerCall)
			{
				MinTopScore = TopK[0].Score;
				MinTopIdx = 0;
				for (int32 k = 1; k < MaxEvictsPerCall; ++k)
				{
					if (TopK[k].Score < MinTopScore) { MinTopScore = TopK[k].Score; MinTopIdx = k; }
				}
			}
		}
		else
		{
			TopK[MinTopIdx] = { EvictScore, Key };
			MinTopScore = TopK[0].Score;
			MinTopIdx = 0;
			for (int32 k = 1; k < MaxEvictsPerCall; ++k)
			{
				if (TopK[k].Score < MinTopScore) { MinTopScore = TopK[k].Score; MinTopIdx = k; }
			}
		}
	}
	EvictScanCursor = (EvictScanCursor + 1) % FMath::Max(1, TotalActive);

	if (TopKCount == 0)
	{
		if (!bForceForNear)
		{
			LastFailedFarEvictFrame = FrameCounter;
			LastFailedFarEvictCamPos = CamPos;
		}
		return false;
	}

	// Sort small TopK descending so we evict the absolute worst first
	for (int32 a = 0; a < TopKCount; ++a)
	{
		for (int32 b = a + 1; b < TopKCount; ++b)
		{
			if (TopK[b].Score > TopK[a].Score)
			{
				Swap(TopK[a], TopK[b]);
			}
		}
	}

	int32 FreedBricks = 0;
	int32 FreedPages = 0;
	for (int32 k = 0; k < TopKCount && (FreedBricks < NeededBrickSlots || FreedPages < NeededPageSlots); ++k)
	{
		const FIntVector3 EvictKey = TopK[k].Key;
		ActiveBrickKeys.RemoveSingleSwap(EvictKey, EAllowShrinking::No);
		if (FBrickRecord* Rec = BricksTable.Find(EvictKey))
		{
			if (Rec->bAllocated)
			{
				if (IsGlobalBrickInMapBox(EvictKey))
				{
					FBrickGIClearBrickGPU ClearCmd;
					ClearCmd.BrickCoord = GlobalToLocalBrick(EvictKey);
					ClearCmd.AtlasBiasPacked = uint32(Rec->AtlasBias.X) | (uint32(Rec->AtlasBias.Y) << 16);
					OutClears.Add(ClearCmd);
				}
				UnregisterActiveFarSlot(*Rec);
				FreedPages += Rec->PageList.Num();
				BrickAllocator.Free(Rec->AtlasBias);
				VisFacesAllocator.FreePagesList(Rec->PageList);
				Rec->PageList.Reset();
				Rec->AtlasBias = FIntPoint(-1, -1);
				Rec->AllocationGen = ++NextAllocationGen;
				Rec->bAllocated = false;
				Rec->bVoxelized = false;
				Rec->bDirty = true;
				Rec->bQueuedForInject = false;
				++FreedBricks;
			}
		}
		BricksLitWhileVoxelizing.Remove(EvictKey);
	}

	return (FreedBricks >= NeededBrickSlots && FreedPages >= NeededPageSlots);
}

// Spec 021 (Pack 14): Gather up to 32 closest active SkeletalMesh NPC capsules in World Space (cm)
void UBrickGISubsystem::GatherNearbyShadowCapsules(const FVector3f& CamPos, TArray<FVector4f>& OutCapsules) const
{
	OutCapsules.Reset();
	if (CVarBrickGICapsuleShadows.GetValueOnGameThread() == 0 || TrackedSkeletalComps.IsEmpty())
	{
		return;
	}
	struct FCapsuleCandidate
	{
		float DistSq;
		FVector4f C0;
		FVector4f C1;
	};
	// Spec 025 (P0-2): Inline stack storage + O(N) nth_element (0 heap allocs & no full sort!)
	TArray<FCapsuleCandidate, TInlineAllocator<64>> Candidates;
	constexpr float MaxDistSq = 6000.0f * 6000.0f; // 60 m reach
	for (const TWeakObjectPtr<USkeletalMeshComponent>& WeakSkel : TrackedSkeletalComps)
	{
		USkeletalMeshComponent* Skel = WeakSkel.Get();
		if (!Skel || !Skel->IsVisible() || !Skel->IsRegistered())
		{
			continue;
		}
		const FBox Box = Skel->Bounds.GetBox();
		if (!Box.IsValid)
		{
			continue;
		}
		const FVector Center = Box.GetCenter();
		const FVector Extent = Box.GetExtent();
		if (Extent.Z < 20.0 || Extent.GetMax() > 1500.0)
		{
			continue;
		}
		const FVector3f CenterF(Center);
		const float DistSq = FVector3f::DistSquared(CenterF, CamPos);
		if (DistSq > MaxDistSq)
		{
			continue;
		}
		const float Radius = FMath::Clamp(float(FMath::Min(Extent.X, Extent.Y)) * 0.70f, 18.0f, 55.0f);
		const float MinZ = float(Box.Min.Z) + Radius * 0.85f;
		const float MaxZ = FMath::Max(MinZ + 5.0f, float(Box.Max.Z) - Radius * 0.85f);
		// Smooth distance fade out between 45m and 60m
		const float Dist = FMath::Sqrt(DistSq);
		const float Fade = FMath::Clamp((6000.0f - Dist) / 1500.0f, 0.0f, 1.0f);
		FCapsuleCandidate Cand;
		Cand.DistSq = DistSq;
		Cand.C0 = FVector4f(CenterF.X, CenterF.Y, MinZ, Radius);
		Cand.C1 = FVector4f(CenterF.X, CenterF.Y, MaxZ, Fade);
		Candidates.Add(Cand);
	}
	if (Candidates.Num() > BrickGIConstants::MaxShadowCapsules)
	{
		FCapsuleCandidate* Ptr = Candidates.GetData();
		std::nth_element(Ptr, Ptr + BrickGIConstants::MaxShadowCapsules, Ptr + Candidates.Num(),
			[](const FCapsuleCandidate& A, const FCapsuleCandidate& B) { return A.DistSq < B.DistSq; });
		Candidates.SetNum(BrickGIConstants::MaxShadowCapsules, EAllowShrinking::No);
	}
	OutCapsules.Reserve(Candidates.Num() * 2);
	for (const FCapsuleCandidate& Cand : Candidates)
	{
		OutCapsules.Add(Cand.C0);
		OutCapsules.Add(Cand.C1);
	}
}

static TAutoConsoleVariable<int32> CVarBrickGICpuProfile(
	TEXT("r.BrickGI.CpuProfile"),
	0,
	TEXT("Enable periodic GameThread/RenderThread/HwVoxelizer CPU breakdown logging (0=off, 1=on)."),
	ECVF_Default);

void UBrickGISubsystem::Tick(float DeltaTime)
{
	UWorld* World = GetWorld();
	if (!World || CVarBrickGIEnable.GetValueOnGameThread() == 0)
	{
		return;
	}
	const bool bCpuProf = (CVarBrickGICpuProfile.GetValueOnGameThread() != 0);
	const uint64 T_Start = bCpuProf ? FPlatformTime::Cycles64() : 0;

	const int32 RequestedTier = CVarBrickGIQualityTier.GetValueOnGameThread();
	if (RequestedTier != LastQualityTier)
	{
		LastQualityTier = RequestedTier;
		if (RequestedTier == 0)
		{
			// Mobile Low/Mid 60 FPS preset
			CVarBrickGIHalfProbeRays->Set(1, ECVF_SetByCode);
			CVarBrickGIRadiosityRays->Set(4, ECVF_SetByCode);
			CVarBrickGILightingUpdateInterval->Set(2, ECVF_SetByCode);
			CVarBrickGIScreenTrace->Set(1, ECVF_SetByCode);
			CVarBrickGIScreenTraceQuality->Set(0, ECVF_SetByCode);
			CVarBrickGISpecularGI->Set(0, ECVF_SetByCode);
			UE_LOG(LogMobileBrickGI, Display, TEXT("QualityTier=0 applied (Mobile Low/Mid: HalfProbeRays=1, RadRays=4, LightInterval=2, SpecularGI=0)"));
		}
		else if (RequestedTier == 1)
		{
			// Mobile High / Flagship preset
			CVarBrickGIHalfProbeRays->Set(0, ECVF_SetByCode);
			CVarBrickGIRadiosityRays->Set(8, ECVF_SetByCode);
			CVarBrickGILightingUpdateInterval->Set(1, ECVF_SetByCode);
			CVarBrickGIScreenTrace->Set(1, ECVF_SetByCode);
			CVarBrickGIScreenTraceQuality->Set(0, ECVF_SetByCode);
			CVarBrickGISpecularGI->Set(0, ECVF_SetByCode);
			UE_LOG(LogMobileBrickGI, Display, TEXT("QualityTier=1 applied (Mobile High: HalfProbeRays=0, RadRays=8, LightInterval=1, SpecularGI=0)"));
		}
		else if (RequestedTier >= 2)
		{
			// High-End / PC Ultra preset
			CVarBrickGIHalfProbeRays->Set(0, ECVF_SetByCode);
			CVarBrickGIRadiosityRays->Set(8, ECVF_SetByCode);
			CVarBrickGILightingUpdateInterval->Set(1, ECVF_SetByCode);
			CVarBrickGIScreenTrace->Set(1, ECVF_SetByCode);
			CVarBrickGIScreenTraceQuality->Set(1, ECVF_SetByCode);
			CVarBrickGISpecularGI->Set(1, ECVF_SetByCode);
			UE_LOG(LogMobileBrickGI, Display, TEXT("QualityTier=2 applied (PC/Ultra: 16-step 10m ScreenTrace + SpecularGI=1)"));
		}
	}

	const float CurrentVoxelSize = FMath::Max(10.0f, CVarBrickGIVoxelSizeCm.GetValueOnGameThread());
	const bool bUseHwVox = (CVarBrickGIHwVoxelize.GetValueOnGameThread() != 0);
	const bool bCascadeNear = bUseHwVox && (CVarBrickGICascadeNear.GetValueOnGameThread() != 0);
	const int32 CurrentPoolPreset = FMath::Clamp(CVarBrickGIPoolPreset.GetValueOnGameThread(), 0, 1);
	if (!FMath::IsNearlyEqual(CurrentVoxelSize, LastVoxelSizeCm) ||
		bUseHwVox != bLastHwVoxelize ||
		bCascadeNear != bLastCascadeNear ||
		CurrentPoolPreset != LastPoolPreset ||
		NextAllocationGen > TNumericLimits<uint32>::Max() - BrickGIConstants::MaxActiveBricks ||
		CVarBrickGIForceReset.GetValueOnGameThread() != 0)
	{
		LastVoxelSizeCm = CurrentVoxelSize;
		bLastHwVoxelize = bUseHwVox;
		bLastCascadeNear = bCascadeNear;
		LastPoolPreset = CurrentPoolPreset;
		CVarBrickGIForceReset->Set(0, ECVF_SetByCode);
		ResetBrickScene();
	}

	++FrameCounter;
	const bool bLightPriority = CVarBrickGILightChangePriority.GetValueOnGameThread() != 0;
	const int32 FeedbackMode = FMath::Clamp(CVarBrickGIHitFeedback.GetValueOnGameThread(), 0, 2);
	const bool bUseHints = bLightPriority || FeedbackMode != 0;
	const bool bPack7Stats = CVarBrickGIPack7Stats.GetValueOnGameThread() != 0;
	FStressStats Stress;
	if ((bUseHints || bPack7Stats) && RelightHints.IsEmpty())
	{
		RelightHints.SetNum(BrickGIConstants::MaxActiveBricks);
		for (const auto& Pair : BricksTable)
		{
			if (Pair.Value.bAllocated)
			{
				RelightHints[GetBrickSlot(Pair.Value)].OccupantGen = Pair.Value.AllocationGen;
			}
		}
	}
	else if (!bUseHints && !bPack7Stats && !RelightHints.IsEmpty())
	{
		RelightHints.Empty();
	}
	TSharedPtr<FBrickGIFrameUpload> Upload = MakeShared<FBrickGIFrameUpload>();
	Upload->FrameIndex = FrameCounter;
	Upload->VoxelSizeCm = CurrentVoxelSize;
	Upload->bResetAll = bPendingFullReset;
	Upload->bHwVoxelize = bUseHwVox;

	const FVector3f CamPos = GetCameraWorldPos();
	const FVector3f CamForward = GetCameraForward();

	// Static-camera detection for r.BrickGI.AdaptiveLightingInterval: a static view keeps accumulating radiosity
	// bounces that are already converged, so the 2.0 ms LightingInjection pass can run less often without any
	// visible change once the bounce energy has settled.
	{
		const bool bCamMoved = (CamPos - LastStaticCamPos).SizeSquared() > FMath::Square(1.0f)
			|| FVector3f::DotProduct(CamForward, LastStaticCamForward) < 0.9995f;
		if (bCamMoved)
		{
			LastStaticCamPos = CamPos;
			LastStaticCamForward = CamForward;
			StaticCameraFrames = 0;
		}
		else
		{
			StaticCameraFrames = FMath::Min(StaticCameraFrames + 1, 1 << 20);
		}
	}

	const FIntVector3 CamBrick = WorldToGlobalBrick(CamPos);
	const FIntVector3 DesiredMinBrick(
		CamBrick.X - BrickGIConstants::WorldBricksXY / 2,
		CamBrick.Y - BrickGIConstants::WorldBricksXY / 2,
		CamBrick.Z - BrickGIConstants::WorldBricksZ / 2);

	if (!bInitializedOrigin || bPendingFullReset)
	{
		MapBoxMinGlobalBrick = DesiredMinBrick;
		bInitializedOrigin = true;
		bPendingFullReset = false;
	}
	else
	{
		// Trigger Brick Reprojection (SIGGRAPH 2024 p.24) when camera moves by >= 1 BrickGroup (4 bricks)
		const FIntVector3 Delta = DesiredMinBrick - MapBoxMinGlobalBrick;
		if (FMath::Abs(Delta.X) >= BrickGIConstants::BrickGroupDim ||
			FMath::Abs(Delta.Y) >= BrickGIConstants::BrickGroupDim ||
			FMath::Abs(Delta.Z) >= BrickGIConstants::BrickGroupDim)
		{
			// Align shift to BrickGroup boundaries for clean BitMask shift
			const FIntVector3 AlignedShift(
				(Delta.X / BrickGIConstants::BrickGroupDim) * BrickGIConstants::BrickGroupDim,
				(Delta.Y / BrickGIConstants::BrickGroupDim) * BrickGIConstants::BrickGroupDim,
				(Delta.Z / BrickGIConstants::BrickGroupDim) * BrickGIConstants::BrickGroupDim);
			MapBoxMinGlobalBrick += AlignedShift;
			Upload->Reprojection.bNeedsReprojection = true;
			Upload->Reprojection.BrickShift = AlignedShift;
			RecycleOutOfRangeBricks(Upload->BricksToClear);
		}
	}

	const float BrickSizeCm = GetBrickCellSizeCm();
	Upload->WorldOriginCm = FVector3f(
		MapBoxMinGlobalBrick.X * BrickSizeCm,
		MapBoxMinGlobalBrick.Y * BrickSizeCm,
		MapBoxMinGlobalBrick.Z * BrickSizeCm);

	// 1. Scan StaticMeshComponents for added, moved, or removed geometry (Spec 008 + Spec 027 P0-2: skip Reset when already empty!)
	if (!ReusableDirtyBrickSet.IsEmpty())
	{
		ReusableDirtyBrickSet.Reset();
	}
	TSet<FIntVector3>& DirtyBrickSet = ReusableDirtyBrickSet;
	const FIntVector3 MapMax = MapBoxMinGlobalBrick + FIntVector3(
		BrickGIConstants::WorldBricksXY - 1, BrickGIConstants::WorldBricksXY - 1, BrickGIConstants::WorldBricksZ - 1);
	auto MarkRangeDirty = [&](const FIntVector3& BMin, const FIntVector3& BMax)
	{
		if ((BMax - BMin).GetMin() < 0)
		{
			return;
		}
		for (int32 z = BMin.Z; z <= BMax.Z; ++z)
		{
			for (int32 y = BMin.Y; y <= BMax.Y; ++y)
			{
				for (int32 x = BMin.X; x <= BMax.X; ++x)
				{
					DirtyBrickSet.Add(FIntVector3(x, y, z));
				}
			}
		}
	};
	auto MarkBoundsDirty = [&](const FBox& Box)
	{
		if (Box.IsValid)
		{
			MarkRangeDirty(WorldToGlobalBrick(FVector3f(Box.Min)).ComponentMax(MapBoxMinGlobalBrick),
				WorldToGlobalBrick(FVector3f(Box.Max)).ComponentMin(MapMax));
		}
	};
	const FBox FarWorldBox(
		FVector(Upload->WorldOriginCm),
		FVector(Upload->WorldOriginCm) + FVector(
			BrickGIConstants::WorldBricksXY * BrickSizeCm,
			BrickGIConstants::WorldBricksXY * BrickSizeCm,
			BrickGIConstants::WorldBricksZ * BrickSizeCm));

	// Spec 020 (Pack 13): Per-instance dirty marking for ISM & HISM (eliminates 95%+ empty-air bricks!)
	auto MarkPrimitiveStateDirty = [&](const FBrickGIPrimitiveState& PrimState)
	{
		if (!PrimState.WorldBounds.IsValid || !PrimState.WorldBounds.Intersect(FarWorldBox))
		{
			return;
		}
		if (!PrimState.bIsInstanced)
		{
			MarkBoundsDirty(PrimState.WorldBounds);
			return;
		}
		const FBox3f FarBox3f(FVector3f(FarWorldBox.Min), FVector3f(FarWorldBox.Max));
		for (const FBox3f& InstBox : PrimState.InstanceWorldBoxes)
		{
			if (InstBox.Intersect(FarBox3f))
			{
				MarkBoundsDirty(FBox(FVector(InstBox.Min), FVector(InstBox.Max)));
			}
		}
	};

	// Spec 020 + 021 (Pack 14): O(1) cached 16x16 terrain heightfield surface band marking (zero runtime physics LineTraces!)
	auto MarkLandscapeSurfaceDirty = [&](const FBrickGILandscapeHeightCache& Cache, const FBox& ClipBox, float CellBrickSizeCm, TFunctionRef<void(const FBox&)> EmitBoxFn)
	{
		if (!Cache.WorldBounds.IsValid || !Cache.WorldBounds.Intersect(ClipBox))
		{
			return;
		}
		const FBox Overlap = Cache.WorldBounds.Overlap(ClipBox);
		if (!Cache.bHasValidHits)
		{
			EmitBoxFn(Overlap);
			return;
		}
		constexpr int32 Dim = FBrickGILandscapeHeightCache::GridDim;
		const double FullSpanX = FMath::Max(Cache.WorldBounds.Max.X - Cache.WorldBounds.Min.X, 1.0);
		const double FullSpanY = FMath::Max(Cache.WorldBounds.Max.Y - Cache.WorldBounds.Min.Y, 1.0);
		const double CellX = FullSpanX / double(Dim);
		const double CellY = FullSpanY / double(Dim);
		const int32 MinIx = FMath::Clamp(FMath::FloorToInt((Overlap.Min.X - Cache.WorldBounds.Min.X) / CellX), 0, Dim - 1);
		const int32 MaxIx = FMath::Clamp(FMath::FloorToInt((Overlap.Max.X - Cache.WorldBounds.Min.X) / CellX), 0, Dim - 1);
		const int32 MinIy = FMath::Clamp(FMath::FloorToInt((Overlap.Min.Y - Cache.WorldBounds.Min.Y) / CellY), 0, Dim - 1);
		const int32 MaxIy = FMath::Clamp(FMath::FloorToInt((Overlap.Max.Y - Cache.WorldBounds.Min.Y) / CellY), 0, Dim - 1);
		const double PadZ = double(CellBrickSizeCm) * 0.65;
		int32 Emitted = 0;
		for (int32 iy = MinIy; iy <= MaxIy; ++iy)
		{
			const double Cy = Cache.WorldBounds.Min.Y + (iy + 0.5) * CellY;
			const int32 Row = iy * Dim;
			for (int32 ix = MinIx; ix <= MaxIx; ++ix)
			{
				const float Hz = Cache.HeightsZ[Row + ix];
				if (Hz < FLT_MAX * 0.5f)
				{
					const double Cx = Cache.WorldBounds.Min.X + (ix + 0.5) * CellX;
					EmitBoxFn(FBox(
						FVector(Cx - CellX * 0.55, Cy - CellY * 0.55, double(Hz) - PadZ),
						FVector(Cx + CellX * 0.55, Cy + CellY * 0.55, double(Hz) + PadZ)));
					++Emitted;
				}
			}
		}
		if (Emitted == 0)
		{
			EmitBoxFn(Overlap);
		}
	};

	// Spec 027 (Pack 20 + 20-D): Direct Brick XY-column unified terrain dirty marking + O(1) horizontal-scroll skip
	// Eliminates 16,900 per-texel FBox / 135,200 TSet hash insertions on teleport/scroll/reset.
	const bool bUseGpuTerrainVox = (CVarBrickGIGpuTerrainVoxelize.GetValueOnGameThread() != 0);
	auto MarkUnifiedTerrainDirty = [&](const FBox& ClipBox, const FIntVector3& MapMinBrick, const FIntVector3& MapMaxBrick, float CellBrickSizeCm,
		TFunctionRef<void(const FIntVector3&, const FIntVector3&)> EmitRangeFn,
		bool bSkipOld = false, const FIntVector3& SkipOldMin = FIntVector3::ZeroValue, const FIntVector3& SkipOldMax = FIntVector3::ZeroValue)
	{
		if (!CachedTerrainHeightfield.IsValid() || CachedTerrainHeightfield->Dim <= 0)
		{
			return;
		}
		const auto& TD = *CachedTerrainHeightfield;
		const FBox TBox(FVector(TD.WorldMinCm.X, TD.WorldMinCm.Y, TD.MinZCm), FVector(TD.WorldMinCm.X + TD.WorldSizeCm.X, TD.WorldMinCm.Y + TD.WorldSizeCm.Y, TD.MaxZCm));
		if (!TBox.Intersect(ClipBox))
		{
			return;
		}
		const FBox Overlap = TBox.Overlap(ClipBox);
		const int32 Dim = TD.Dim;
		const double InvBrick = 1.0 / FMath::Max(double(CellBrickSizeCm), 1.0);
		const double InvCellX = double(Dim) / FMath::Max(double(TD.WorldSizeCm.X), 1.0);
		const double InvCellY = double(Dim) / FMath::Max(double(TD.WorldSizeCm.Y), 1.0);
		const int32 MinBx = FMath::Max(MapMinBrick.X, FMath::FloorToInt(Overlap.Min.X * InvBrick));
		const int32 MaxBx = FMath::Min(MapMaxBrick.X, FMath::FloorToInt(Overlap.Max.X * InvBrick));
		const int32 MinBy = FMath::Max(MapMinBrick.Y, FMath::FloorToInt(Overlap.Min.Y * InvBrick));
		const int32 MaxBy = FMath::Min(MapMaxBrick.Y, FMath::FloorToInt(Overlap.Max.Y * InvBrick));
		const double PadZ = double(CellBrickSizeCm) * 0.65;
		const float* RESTRICT HData = TD.HeightsZ.GetData();
		const bool bOldCoversFullZ = bSkipOld && (SkipOldMin.Z <= MapMinBrick.Z) && (SkipOldMax.Z >= MapMaxBrick.Z);
		for (int32 by = MinBy; by <= MaxBy; ++by)
		{
			const double Wy0 = double(by) * double(CellBrickSizeCm);
			const double Wy1 = Wy0 + double(CellBrickSizeCm);
			const int32 Iy0 = FMath::Clamp(FMath::FloorToInt((Wy0 - double(TD.WorldMinCm.Y)) * InvCellY), 0, Dim - 1);
			const int32 Iy1 = FMath::Clamp(FMath::FloorToInt((Wy1 - double(TD.WorldMinCm.Y)) * InvCellY), 0, Dim - 1);
			const bool bInOldY = bSkipOld && (by >= SkipOldMin.Y) && (by <= SkipOldMax.Y);
			for (int32 bx = MinBx; bx <= MaxBx; ++bx)
			{
				const bool bInOldXY = bInOldY && (bx >= SkipOldMin.X) && (bx <= SkipOldMax.X);
				if (bInOldXY && bOldCoversFullZ)
				{
					continue;
				}
				const double Wx0 = double(bx) * double(CellBrickSizeCm);
				const double Wx1 = Wx0 + double(CellBrickSizeCm);
				const int32 Ix0 = FMath::Clamp(FMath::FloorToInt((Wx0 - double(TD.WorldMinCm.X)) * InvCellX), 0, Dim - 1);
				const int32 Ix1 = FMath::Clamp(FMath::FloorToInt((Wx1 - double(TD.WorldMinCm.X)) * InvCellX), 0, Dim - 1);
				float MinHz = FLT_MAX;
				float MaxHz = -FLT_MAX;
				for (int32 iy = Iy0; iy <= Iy1; ++iy)
				{
					const int32 Row = iy * Dim;
					for (int32 ix = Ix0; ix <= Ix1; ++ix)
					{
						const float Hz = HData[Row + ix];
						if (Hz < FLT_MAX * 0.5f)
						{
							MinHz = FMath::Min(MinHz, Hz);
							MaxHz = FMath::Max(MaxHz, Hz);
						}
					}
				}
				if (MinHz <= MaxHz)
				{
					const int32 BzMin = FMath::Max(MapMinBrick.Z, FMath::FloorToInt((double(MinHz) - PadZ) * InvBrick));
					const int32 BzMax = FMath::Min(MapMaxBrick.Z, FMath::FloorToInt((double(MaxHz) + PadZ) * InvBrick));
					if (BzMin <= BzMax)
					{
						if (!bInOldXY)
						{
							EmitRangeFn(FIntVector3(bx, by, BzMin), FIntVector3(bx, by, BzMax));
						}
						else
						{
							if (BzMin < SkipOldMin.Z)
							{
								EmitRangeFn(FIntVector3(bx, by, BzMin), FIntVector3(bx, by, FMath::Min(BzMax, SkipOldMin.Z - 1)));
							}
							if (BzMax > SkipOldMax.Z)
							{
								EmitRangeFn(FIntVector3(bx, by, FMath::Max(BzMin, SkipOldMax.Z + 1)), FIntVector3(bx, by, BzMax));
							}
						}
					}
				}
			}
		}
	};

	const int32 RescanInterval = FMath::Max(15, CVarBrickGIStaticRescanInterval.GetValueOnGameThread());
	const bool bDoFullRescan = bNeedsFullActorRescan || TrackedPrimitives.IsEmpty() || (++StaticRescanCounter >= RescanInterval);
	if (bDoFullRescan)
	{
		const bool bWasEmpty = TrackedPrimitives.IsEmpty();
		bool bAnyPrimOrLandChanged = bWasEmpty;
		bNeedsFullActorRescan = false;
		StaticRescanCounter = 0;
		MovablePrimitives.Reset();
		TrackedSkeletalComps.Reset();
		TrackedLights.Reset();
		TArray<ALandscapeProxy*> FoundLandscapes;

		for (auto& Pair : TrackedPrimitives)
		{
			Pair.Value.bSeenThisFrame = false;
		}

		// Spec 026 (P0-1): Single ForEachComponent<USceneComponent> pass per Actor replaces 3 separate GetComponents calls!
		static const FName NameLandscapeComp(TEXT("LandscapeComponent"));
		for (TActorIterator<AActor> It(World); It; ++It)
		{
			AActor* Actor = *It;
			if (!Actor)
			{
				continue;
			}
			if (bUseGpuTerrainVox)
			{
				if (ALandscapeProxy* LandProxy = Cast<ALandscapeProxy>(Actor))
				{
					FoundLandscapes.Add(LandProxy);
					continue; // Spec 027: Handled by unified 2D heightfield + 1-Dispatch GPU Terrain Voxelizer!
				}
			}
			const bool bActorHidden = Actor->IsHidden();
			Actor->ForEachComponent<USceneComponent>(false, [&](USceneComponent* SceneComp)
			{
				if (!SceneComp)
				{
					return;
				}
				if (ULightComponentBase* LightComp = Cast<ULightComponentBase>(SceneComp))
				{
					TrackedLights.Add(LightComp);
					return;
				}
				if (bActorHidden || !SceneComp->IsVisible())
				{
					return;
				}
				if (UStaticMeshComponent* Comp = Cast<UStaticMeshComponent>(SceneComp))
				{
					if (!Comp->GetStaticMesh())
					{
						return;
					}
					const bool bIsInstancedComp = Comp->IsA<UInstancedStaticMeshComponent>();
					const FBox WorldBounds = Comp->Bounds.GetBox();
					if (WorldBounds.GetExtent().GetMax() > (bIsInstancedComp ? 200000.0 : 20000.0))
					{
						return;
					}
					if (Comp->Mobility != EComponentMobility::Static)
					{
						MovablePrimitives.Add(Comp);
					}
					const FTransform CurXform = Comp->GetComponentTransform();
					const int32 CurInstCount = bIsInstancedComp ? CastChecked<UInstancedStaticMeshComponent>(Comp)->GetInstanceCount() : 0;
					FBrickGIPrimitiveState* State = TrackedPrimitives.Find(Comp);
					if (!State)
					{
						FBrickGIPrimitiveState NewState;
						NewState.WorldBounds = WorldBounds;
						NewState.WorldTransform = CurXform;
						UStaticMesh* StaticMesh = Comp->GetStaticMesh();
						NewState.CachedMeshTris = (StaticMesh && StaticMesh->GetRenderData() && !StaticMesh->GetRenderData()->LODResources.IsEmpty())
							? StaticMesh->GetRenderData()->LODResources[0].GetNumTriangles()
							: 128;
						NewState.bSeenThisFrame = true;
						if (bIsInstancedComp)
						{
							BuildInstancedSpatialCache(Comp, NewState);
						}
						FBrickGIPrimitiveState& Added = TrackedPrimitives.Add(Comp, MoveTemp(NewState));
						MarkPrimitiveStateDirty(Added);
						bAnyPrimOrLandChanged = true;
					}
					else
					{
						State->bSeenThisFrame = true;
						const bool bChanged = !State->WorldTransform.Equals(CurXform, 0.05f) ||
							(bIsInstancedComp && State->CachedInstanceCount != CurInstCount);
						if (bChanged)
						{
							MarkPrimitiveStateDirty(*State);
							State->WorldBounds = WorldBounds;
							State->WorldTransform = CurXform;
							if (bIsInstancedComp)
							{
								BuildInstancedSpatialCache(Comp, *State);
							}
							MarkPrimitiveStateDirty(*State);
							if (Comp->Mobility == EComponentMobility::Static)
							{
								bAnyPrimOrLandChanged = true;
							}
						}
					}
					return;
				}
				if (USkeletalMeshComponent* SkelComp = Cast<USkeletalMeshComponent>(SceneComp))
				{
					TrackedSkeletalComps.Add(SkelComp);
					return;
				}
				if (UPrimitiveComponent* PrimComp = Cast<UPrimitiveComponent>(SceneComp))
				{
					if (PrimComp->GetClass()->GetFName() == NameLandscapeComp)
					{
						const FBox LandBounds = PrimComp->Bounds.GetBox();
						if (LandBounds.IsValid && LandBounds.GetExtent().GetMax() <= 200000.0)
						{
							FBrickGILandscapeHeightCache* PrevLand = TrackedLandscapeComps.Find(PrimComp);
							if (!PrevLand)
							{
								FBrickGILandscapeHeightCache NewCache;
								BuildLandscapeHeightCache(World, PrimComp, LandBounds, NewCache);
								FBrickGILandscapeHeightCache& Added = TrackedLandscapeComps.Add(PrimComp, MoveTemp(NewCache));
								MarkLandscapeSurfaceDirty(Added, FarWorldBox, BrickSizeCm, MarkBoundsDirty);
								bAnyPrimOrLandChanged = true;
							}
							else if (!PrevLand->WorldBounds.Equals(LandBounds, 1.0))
							{
								MarkLandscapeSurfaceDirty(*PrevLand, FarWorldBox, BrickSizeCm, MarkBoundsDirty);
								BuildLandscapeHeightCache(World, PrimComp, LandBounds, *PrevLand);
								MarkLandscapeSurfaceDirty(*PrevLand, FarWorldBox, BrickSizeCm, MarkBoundsDirty);
								bAnyPrimOrLandChanged = true;
							}
						}
					}
				}
			});
		}

		// Spec 027 (Pack 20): Build unified 2D terrain heightfield ONCE per world (survives ResetBrickScene, 0 LineTraces!)
		if (bUseGpuTerrainVox && !FoundLandscapes.IsEmpty())
		{
			if (!CachedTerrainHeightfield.IsValid())
			{
				BuildUnifiedTerrainHeightfield(World, FoundLandscapes);
			}
			if (bWasEmpty && CachedTerrainHeightfield.IsValid())
			{
				MarkUnifiedTerrainDirty(FarWorldBox, MapBoxMinGlobalBrick, MapMax, BrickSizeCm, MarkRangeDirty);
				bAnyPrimOrLandChanged = true;
			}
		}

		// Prune destroyed Landscape components
		for (auto It = TrackedLandscapeComps.CreateIterator(); It; ++It)
		{
			if (!It.Key().IsValid())
			{
				MarkBoundsDirty(It.Value().WorldBounds);
				It.RemoveCurrent();
				bAnyPrimOrLandChanged = true;
			}
		}

		// Detect deleted/hidden primitives
		TArray<TWeakObjectPtr<UStaticMeshComponent>> RemovedComps;
		for (const auto& Pair : TrackedPrimitives)
		{
			if (!Pair.Key.IsValid() || !Pair.Value.bSeenThisFrame)
			{
				MarkPrimitiveStateDirty(Pair.Value);
				RemovedComps.Add(Pair.Key);
			}
		}
		if (!RemovedComps.IsEmpty())
		{
			for (const auto& Key : RemovedComps)
			{
				TrackedPrimitives.Remove(Key);
			}
			bAnyPrimOrLandChanged = true;
		}
		PendingSpawnedActors.Reset();
		PendingDestroyedStaticComps.Reset();
		if (bAnyPrimOrLandChanged)
		{
			bPrimGridDirty = true;
		}
		RebuildMovableEntries();
	}
	else
	{
		// Spec 027 (Pack 20-A): Drain event-driven spawned/destroyed actors incrementally — ZERO full-world TActorIterator scans!
		bool bMovableChanged = false;
		if (!PendingDestroyedStaticComps.IsEmpty())
		{
			for (const TWeakObjectPtr<UStaticMeshComponent>& WeakComp : PendingDestroyedStaticComps)
			{
				if (FBrickGIPrimitiveState* State = TrackedPrimitives.Find(WeakComp))
				{
					MarkPrimitiveStateDirty(*State);
					TrackedPrimitives.Remove(WeakComp);
					bPrimGridDirty = true;
				}
			}
			PendingDestroyedStaticComps.Reset();
		}
		if (!PendingSpawnedActors.IsEmpty())
		{
			for (const TWeakObjectPtr<AActor>& WeakActor : PendingSpawnedActors)
			{
				AActor* Actor = WeakActor.Get();
				if (!Actor || Actor->IsActorBeingDestroyed())
				{
					continue;
				}
				const bool bActorHidden = Actor->IsHidden();
				Actor->ForEachComponent<USceneComponent>(false, [&](USceneComponent* SceneComp)
				{
					if (!SceneComp)
					{
						return;
					}
					if (ULightComponentBase* LightComp = Cast<ULightComponentBase>(SceneComp))
					{
						TrackedLights.AddUnique(LightComp);
						return;
					}
					if (bActorHidden || !SceneComp->IsVisible())
					{
						return;
					}
					if (USkeletalMeshComponent* SkelComp = Cast<USkeletalMeshComponent>(SceneComp))
					{
						TrackedSkeletalComps.AddUnique(SkelComp);
						return;
					}
					if (UStaticMeshComponent* Comp = Cast<UStaticMeshComponent>(SceneComp))
					{
						if (!Comp->GetStaticMesh() || TrackedPrimitives.Contains(Comp))
						{
							return;
						}
						const bool bIsInstancedComp = Comp->IsA<UInstancedStaticMeshComponent>();
						const FBox WorldBounds = Comp->Bounds.GetBox();
						if (!WorldBounds.IsValid || WorldBounds.GetExtent().GetMax() > (bIsInstancedComp ? 200000.0 : 20000.0))
						{
							return;
						}
						if (Comp->Mobility != EComponentMobility::Static)
						{
							MovablePrimitives.AddUnique(Comp);
							bMovableChanged = true;
						}
						FBrickGIPrimitiveState NewState;
						NewState.WorldBounds = WorldBounds;
						NewState.WorldTransform = Comp->GetComponentTransform();
						UStaticMesh* StaticMesh = Comp->GetStaticMesh();
						NewState.CachedMeshTris = (StaticMesh && StaticMesh->GetRenderData() && !StaticMesh->GetRenderData()->LODResources.IsEmpty())
							? StaticMesh->GetRenderData()->LODResources[0].GetNumTriangles()
							: 128;
						NewState.bSeenThisFrame = true;
						if (bIsInstancedComp)
						{
							BuildInstancedSpatialCache(Comp, NewState);
						}
						FBrickGIPrimitiveState& Added = TrackedPrimitives.Add(Comp, MoveTemp(NewState));
						MarkPrimitiveStateDirty(Added);
						bPrimGridDirty = true;
					}
				});
			}
			PendingSpawnedActors.Reset();
		}

		// Fast steady-state path: O(NumMovable) only — ZERO TActorIterator<AActor> scans & ZERO static spatial grid rebuilds!
		for (int32 i = MovablePrimitives.Num() - 1; i >= 0; --i)
		{
			const TWeakObjectPtr<UStaticMeshComponent>& WeakComp = MovablePrimitives[i];
			UStaticMeshComponent* Comp = WeakComp.Get();
			FBrickGIPrimitiveState* State = TrackedPrimitives.Find(WeakComp);
			if (!Comp || !Comp->IsVisible() || !Comp->GetStaticMesh() || (Comp->GetOwner() && Comp->GetOwner()->IsHidden()))
			{
				if (State)
				{
					MarkBoundsDirty(State->WorldBounds);
					TrackedPrimitives.Remove(WeakComp);
				}
				MovablePrimitives.RemoveAtSwap(i);
				bMovableChanged = true;
				continue;
			}
			if (State)
			{
				const FTransform CurXform = Comp->GetComponentTransform();
				if (!State->WorldTransform.Equals(CurXform, 0.05f))
				{
					const FBox WorldBounds = Comp->Bounds.GetBox();
					MarkBoundsDirty(State->WorldBounds);
					MarkBoundsDirty(WorldBounds);
					State->WorldBounds = WorldBounds;
					State->WorldTransform = CurXform;
					bMovableChanged = true;
				}
			}
		}
		if (bMovableChanged)
		{
			RebuildMovableEntries();
		}
	}

	// Spec 024 + 025 (P1-2): Ensure 32x32 XY spatial grid is fresh BEFORE Far/Near reprojection slab queries!
	if (bPrimGridDirty)
	{
		RebuildPrimitiveSpatialGrid();
	}

	// Spec 027 (Pack 20-A): Fast O(local_cells) dirty requeue after ResetBrickScene (preserves TrackedPrimitives + spatial grid!)
	if (bNeedsFullDirtyRequeue)
	{
		bNeedsFullDirtyRequeue = false;
		ForEachPrimitiveInBox(FarWorldBox, [&](const FCachedPrimEntry& E)
		{
			if (E.State)
			{
				MarkPrimitiveStateDirty(*E.State);
			}
		});
		if (bUseGpuTerrainVox && CachedTerrainHeightfield.IsValid())
		{
			MarkUnifiedTerrainDirty(FarWorldBox, MapBoxMinGlobalBrick, MapMax, BrickSizeCm, MarkRangeDirty);
		}
		else
		{
			for (const auto& Pair : TrackedLandscapeComps)
			{
				if (Pair.Key.IsValid())
				{
					MarkLandscapeSurfaceDirty(Pair.Value, FarWorldBox, BrickSizeCm, MarkBoundsDirty);
				}
			}
		}
	}

	// Reprojection only reuses the overlap. Walk the cached bounds in the
	// newly exposed slabs via 32x32 XY spatial grid (eliminates full-world TrackedPrimitives scan!).
	int32 EnteredBricks = 0;
	if (Upload->Reprojection.bNeedsReprojection)
	{
		const int32 Before = DirtyBrickSet.Num();
		const FIntVector3 OldMin = MapBoxMinGlobalBrick - Upload->Reprojection.BrickShift;
		const FIntVector3 OldMax = MapMax - Upload->Reprojection.BrickShift;
		auto MarkExposedBox = [&](const FBox& Box)
		{
			if (!Box.IsValid) return;
			FIntVector3 Lo = WorldToGlobalBrick(FVector3f(Box.Min)).ComponentMax(MapBoxMinGlobalBrick);
			FIntVector3 Hi = WorldToGlobalBrick(FVector3f(Box.Max)).ComponentMin(MapMax);
			for (int32 Axis = 0; Axis < 3 && (Hi - Lo).GetMin() >= 0; ++Axis)
			{
				if (Lo[Axis] < OldMin[Axis])
				{
					FIntVector3 End = Hi;
					End[Axis] = FMath::Min(Hi[Axis], OldMin[Axis] - 1);
					MarkRangeDirty(Lo, End);
					Lo[Axis] = OldMin[Axis];
				}
				if (Hi[Axis] > OldMax[Axis])
				{
					FIntVector3 Start = Lo;
					Start[Axis] = FMath::Max(Lo[Axis], OldMax[Axis] + 1);
					MarkRangeDirty(Start, Hi);
					Hi[Axis] = OldMax[Axis];
				}
			}
		};
		const FBox3f FarBox3f(FVector3f(FarWorldBox.Min), FVector3f(FarWorldBox.Max));
		ForEachPrimitiveInBox(FarWorldBox, [&](const FCachedPrimEntry& E)
		{
			if (!E.bIsInstanced)
			{
				MarkExposedBox(E.WorldBounds);
			}
			else
			{
				for (const FBox3f& InstBox : E.State->InstanceWorldBoxes)
				{
					if (InstBox.Intersect(FarBox3f))
					{
						MarkExposedBox(FBox(FVector(InstBox.Min), FVector(InstBox.Max)));
					}
				}
			}
		});
		if (bUseGpuTerrainVox && CachedTerrainHeightfield.IsValid())
		{
			MarkUnifiedTerrainDirty(FarWorldBox, MapBoxMinGlobalBrick, MapMax, BrickSizeCm, MarkRangeDirty, true, OldMin, OldMax);
		}
		else
		{
			for (const auto& Pair : TrackedLandscapeComps)
			{
				if (Pair.Key.IsValid())
				{
					MarkLandscapeSurfaceDirty(Pair.Value, FarWorldBox, BrickSizeCm, MarkExposedBox);
				}
			}
		}
		EnteredBricks = DirtyBrickSet.Num() - Before;
	}
	if (bUseGpuTerrainVox && CachedTerrainHeightfield.IsValid())
	{
		Upload->TerrainHeightfield = CachedTerrainHeightfield;
	}
	Upload->StaticPrimGrid = CachedRtPrimGrid;
	Upload->HismGpuEntries = CachedHismGpuEntries;
	Upload->MovablePrimIds.Reserve(CachedMovableEntries.Num());
	for (const FCachedPrimEntry& ME : CachedMovableEntries)
	{
		if (UStaticMeshComponent* MComp = ME.Comp.Get())
		{
			const uint32 Id = MComp->GetPrimitiveSceneId().PrimIDValue;
			if (Id != 0u)
			{
				Upload->MovablePrimIds.Add(Id);
			}
		}
	}
	const uint64 T_AfterScan = bCpuProf ? FPlatformTime::Cycles64() : 0;

	// Re-queue any bricks whose HW voxelization fell back to WorldGridMaterial while on-demand shaders compiled
	if (FMobileBrickGIModule::Get().GetViewExtension().IsValid())
	{
		if (bUseHwVox)
		{
			TArray<FIntVector3> RetryCoords;
			FMobileBrickGIModule::Get().GetViewExtension()->ConsumeHwVoxRetryBricks(World, RetryCoords);
			for (const FIntVector3& RetryCoord : RetryCoords)
			{
				if (IsGlobalBrickInMapBox(RetryCoord))
				{
					DirtyBrickSet.Add(RetryCoord);
				}
			}
		}

		// Pack 6 P0-3: Drain completed async GPU PageCursor readbacks and return unused tail VisFace pages BEFORE allocating new bricks!
		if (CVarBrickGIReclaimVisFacePages.GetValueOnGameThread() != 0)
		{
			TArray<FBrickPageReclaimResult> Reclaims;
			FMobileBrickGIModule::Get().GetViewExtension()->ConsumeCompletedPageReclaims(World, Reclaims);
			int32 FrameReclaimed = 0;
			for (const FBrickPageReclaimResult& Item : Reclaims)
			{
				if (Item.ResetGen != ResetGeneration)
				{
					continue;
				}
				FBrickRecord* Rec = BricksTable.Find(Item.GlobalCoord);
				if (!Rec || !Rec->bAllocated || Rec->AllocationGen != Item.AllocationGen)
				{
					continue;
				}
				const int32 UsedPages = FMath::Clamp(int32(Item.UsedPages), 1, Rec->PageList.Num());
				if (UsedPages < Rec->PageList.Num())
				{
					const int32 ReclaimCount = Rec->PageList.Num() - UsedPages;
					TArray<uint32> TailPages;
					TailPages.Reserve(ReclaimCount);
					for (int32 p = UsedPages; p < Rec->PageList.Num(); ++p)
					{
						TailPages.Add(Rec->PageList[p]);
					}
					VisFacesAllocator.FreePagesList(TailPages);
					Rec->PageList.SetNum(UsedPages, EAllowShrinking::No);
					SyncActiveFarSlotState(*Rec);
					FrameReclaimed += ReclaimCount;
				}
			}
			TotalReclaimedPages += FrameReclaimed;
		}
	}

	// Spec 019 (Pack 12): Drain explicit MarkEmissiveBoundsDirty / MarkWorldSphereDirty requests into DirtyBrickSet
	TArray<FBox> DrainedEmissiveBounds;
	if (!PendingEmissiveDirtyBounds.IsEmpty())
	{
		DrainedEmissiveBounds = MoveTemp(PendingEmissiveDirtyBounds);
		PendingEmissiveDirtyBounds.Reset();
		for (const FBox& DirtyBox : DrainedEmissiveBounds)
		{
			MarkBoundsDirty(DirtyBox);
		}
	}

	// Enqueue dirty bricks into CandidateBricks in O(1) via Rec.bQueuedForVox (eliminates O(N^2) AddUnique!)
	for (const FIntVector3& DirtyCoord : DirtyBrickSet)
	{
		FBrickRecord* Existing = BricksTable.Find(DirtyCoord);
		if (!Existing)
		{
			FBrickRecord Rec;
			Rec.WorldBrickCoord = DirtyCoord;
			Rec.bDirty = true;
			Rec.bQueuedForVox = true;
			BricksTable.Add(DirtyCoord, MoveTemp(Rec));
			CandidateBricks.Add(DirtyCoord);
			bFarCandidatesDirtySort = true;
		}
		else
		{
			Existing->bDirty = true;
			if (Existing->bAllocated)
			{
				SyncActiveFarSlotState(*Existing);
			}
			if (!Existing->bQueuedForVox)
			{
				Existing->bQueuedForVox = true;
				CandidateBricks.Add(DirtyCoord);
				bFarCandidatesDirtySort = true;
			}
		}
	}
	// Spec 027 (P0-2): Shrink bloated ReusableDirtyBrickSet after large full-scan/teleport bursts
	if (ReusableDirtyBrickSet.GetAllocatedSize() > 32768)
	{
		ReusableDirtyBrickSet.Empty(256);
	}

	// 2. Spec 023 + 026 (P0-2): O(N) Partial Top-512 selection (8x fewer nth_element passes on 30K bricks!)
	//    plus pre-scaled CamBrickF predicate and tail-only resort for small dynamic dirty bursts.
	const bool bCamMovedFarSort = FVector3f::DistSquared(CamPos, LastFarSortCamPos) > (400.0f * 400.0f) ||
		FVector3f::DotProduct(CamForward, LastFarSortCamFwd) < 0.94f;
	if (CandidateBricks.Num() > 1 && (bFarCandidatesDirtySort || bCamMovedFarSort || FarTopKRemaining <= 0))
	{
		const FVector3f CamBrickF = CamPos * (1.0f / BrickSizeCm) - FVector3f(0.5f);
		auto FarDescPred = [&](const FIntVector3& A, const FIntVector3& B)
		{
			const FVector3f DirA = FVector3f(A) - CamBrickF;
			const FVector3f DirB = FVector3f(B) - CamBrickF;
			const bool bInFrontA = FVector3f::DotProduct(DirA, CamForward) > -1.0f;
			const bool bInFrontB = FVector3f::DotProduct(DirB, CamForward) > -1.0f;
			if (bInFrontA != bInFrontB)
			{
				return !bInFrontA;
			}
			return DirA.SizeSquared() > DirB.SizeSquared();
		};
		const int32 NumCand = CandidateBricks.Num();
		const int32 TopK = FMath::Min(512, NumCand);
		FIntVector3* DataPtr = CandidateBricks.GetData();
		const bool bSmallDirtyOnly = bFarCandidatesDirtySort && !bCamMovedFarSort && FarTopKRemaining > 0 && DirtyBrickSet.Num() <= 128;
		if (bSmallDirtyOnly)
		{
			const int32 TailSpan = FMath::Min(NumCand, FarTopKRemaining + DirtyBrickSet.Num());
			std::sort(DataPtr + (NumCand - TailSpan), DataPtr + NumCand, FarDescPred);
			FarTopKRemaining = TailSpan;
		}
		else
		{
			if (NumCand > TopK)
			{
				std::nth_element(DataPtr, DataPtr + (NumCand - TopK), DataPtr + NumCand, FarDescPred);
			}
			std::sort(DataPtr + (NumCand - TopK), DataPtr + NumCand, FarDescPred);
			FarTopKRemaining = TopK;
			LastFarSortCamPos = CamPos;
			LastFarSortCamFwd = CamForward;
		}
		bFarCandidatesDirtySort = false;
	}

	const bool bHwVoxPerBrickFilter = bUseHwVox && (CVarBrickGIHwVoxPerBrickFilter.GetValueOnGameThread() != 0);
	if (bHwVoxPerBrickFilter)
	{
		Upload->LargeProxyPrimIds = CachedLargeProxyPrimIds;
	}

	// Spec 021 (Pack 14): Dual-pool hard reserve for Cascade 0 Near so Far bricks can never starve Near!
	const int32 NearReserveBricks = bCascadeNear
		? FMath::Clamp(CVarBrickGICascadeNearReserve.GetValueOnGameThread(), 256, BrickAllocator.GetCapacity() / 2)
		: 0;
	const int32 NearReservePages = bCascadeNear
		? FMath::Clamp(NearReserveBricks * 6, 1024, VisFacesAllocator.GetCapacity() / 3)
		: 0;

	// Spec 026 (P0-3B): Steady-state distant (>24m) background Far streaming throttle (cuts RT voxSetup & GPU Voxelize by ~50% when calm!)
	const int32 BgVoxInterval = FMath::Max(1, CVarBrickGIBackgroundVoxInterval.GetValueOnGameThread());
	bool bSkipBgFarVoxThisFrame = false;
	if (BgVoxInterval > 1 && StaticCameraFrames >= 4 && !Upload->Reprojection.bNeedsReprojection && DirtyBrickSet.IsEmpty() && !CandidateBricks.IsEmpty())
	{
		const FIntVector3 TopCoord = CandidateBricks.Last();
		const FVector3f TopCenter = (FVector3f(TopCoord) + FVector3f(0.5f)) * BrickSizeCm;
		if (FVector3f::DistSquared(TopCenter, CamPos) > (2400.0f * 2400.0f))
		{
			bSkipBgFarVoxThisFrame = ((++BackgroundVoxCounter % uint32(BgVoxInterval)) != 0u);
		}
	}

	const int32 MaxBricksThisFrame = bSkipBgFarVoxThisFrame ? 0 : FMath::Max(1, CVarBrickGIBricksPerFrame.GetValueOnGameThread());
	const int32 MaxPopAttempts = MaxBricksThisFrame * 4;
	int32 ProcessedCount = 0;
	int32 PopAttempts = 0;
	bool bDidFarEvictThisFrame = false;

	while (!CandidateBricks.IsEmpty() && ProcessedCount < MaxBricksThisFrame && PopAttempts < MaxPopAttempts)
	{
		++PopAttempts;
		const FIntVector3 GlobalCoord = CandidateBricks.Pop(EAllowShrinking::No);
		if (FarTopKRemaining > 0) { --FarTopKRemaining; }

		if (!IsGlobalBrickInMapBox(GlobalCoord))
		{
			continue;
		}

		FBrickRecord* Rec = BricksTable.Find(GlobalCoord);
		if (!Rec)
		{
			continue;
		}
		Rec->bQueuedForVox = false;

		bool bHasGeometry = false;
		int32 EstimatedOverlapTris = 0;
		uint64 FarBigProxyMask = ~0ull;
		TArray<FBrickGITriangleGPU> BrickTris;
		if (bUseHwVox)
		{
			// Spec 024 (P0-2): Single O(1) spatial-grid query computes BOTH geometry presence/tris AND 64-bit BigProxyMask!
			const FBox BrickBox = GetGlobalBrickBounds(GlobalCoord).ExpandBy(5.0);
			bHasGeometry = QueryBrickGeometryAndBigMask(BrickBox, BrickSizeCm * 0.65f, true, EstimatedOverlapTris, FarBigProxyMask);
		}
		else
		{
			GatherWorldTrianglesForBrick(GlobalCoord, BrickTris);
			bHasGeometry = !BrickTris.IsEmpty();
			EstimatedOverlapTris = BrickTris.Num();
		}

		if (!bHasGeometry)
		{
			// Geometry moved out of this brick -> clear & recycle!
			if (Rec->bAllocated)
			{
				FBrickGIClearBrickGPU ClearCmd;
				ClearCmd.BrickCoord = GlobalToLocalBrick(GlobalCoord);
				ClearCmd.AtlasBiasPacked = uint32(Rec->AtlasBias.X) | (uint32(Rec->AtlasBias.Y) << 16);
				Upload->BricksToClear.Add(ClearCmd);
				UnregisterActiveFarSlot(*Rec);
				BrickAllocator.Free(Rec->AtlasBias);
				VisFacesAllocator.FreePagesList(Rec->PageList);
				// Spec 026 (P0-2): Only scan ActiveBrickKeys when actually allocated (eliminates O(3000) linear scan on empty air bricks!)
				ActiveBrickKeys.RemoveSingleSwap(GlobalCoord);
			}
			BricksTable.Remove(GlobalCoord);
			continue;
		}

		// Adaptive complexity-tiered page allocation (zero extra atlas VRAM!):
		// Sparse walls/corners get at least 10 pages (640 slots, 2-slot aligned) so 3-way room corners
		// built from low-poly cubes never overflow & zero out BrickMappingAtlas, while dense bricks still get up to 28 pages.
		int32 DesiredPages = 10;
		if (EstimatedOverlapTris > 1536)
		{
			DesiredPages = BrickGIConstants::MaxPagesPerBrick; // 28 pages = 1792 faces
		}
		else if (EstimatedOverlapTris > 512)
		{
			DesiredPages = 20; // 1280 faces
		}
		else if (EstimatedOverlapTris > 128)
		{
			DesiredPages = BrickGIConstants::PagesPerBrick; // 12 pages = 768 faces
		}

		const bool bNewAllocation = !Rec->bAllocated;
		if (bNewAllocation)
		{
			const FVector3f CandCenter((GlobalCoord.X + 0.5f) * BrickSizeCm, (GlobalCoord.Y + 0.5f) * BrickSizeCm, (GlobalCoord.Z + 0.5f) * BrickSizeCm);
			const FVector3f CandDelta = CandCenter - CamPos;
			const float CandScore = CandDelta.SizeSquared() * ((FVector3f::DotProduct(CandDelta, CamForward) < 0.0f) ? 2.5f : 1.0f);

			// Spec 021 (Pack 14): Respect Cascade 0 hard reserve & proactively evict furthest backface Far bricks (O(1) bounded, <= 1 pass/frame)
			const int32 DeficitBricks = FMath::Max(0, (NearReserveBricks + 1) - BrickAllocator.GetFreeCount());
			const int32 DeficitPages  = FMath::Max(0, (NearReservePages + DesiredPages) - VisFacesAllocator.GetFreeCount());
			if ((DeficitBricks > 0 || DeficitPages > 0) && !bDidFarEvictThisFrame)
			{
				bDidFarEvictThisFrame = true;
				EvictFurthestFarBricks(DeficitBricks, DeficitPages, CandScore, CamPos, CamForward, Upload->BricksToClear, false);
			}
			if (BrickAllocator.GetFreeCount() <= NearReserveBricks || !BrickAllocator.Allocate(Rec->AtlasBias))
			{
				Rec->bQueuedForVox = true;
				CandidateBricks.Add(GlobalCoord);
				break;
			}
			// Graceful fallback ladder if the 16384-page atlas approaches capacity
			bool bGotPages = (VisFacesAllocator.GetFreeCount() >= DesiredPages + NearReservePages) && VisFacesAllocator.AllocatePages(DesiredPages, Rec->PageList);
			static const int32 FallbackTiers[] = { 20, 16, 12, 8, 4 };
			for (int32 Tier : FallbackTiers)
			{
				if (bGotPages)
				{
					break;
				}
				if (Tier < DesiredPages && VisFacesAllocator.GetFreeCount() >= Tier + NearReservePages)
				{
					bGotPages = VisFacesAllocator.AllocatePages(Tier, Rec->PageList);
				}
			}
			if (!bGotPages)
			{
				BrickAllocator.Free(Rec->AtlasBias);
				Rec->bQueuedForVox = true;
				CandidateBricks.Add(GlobalCoord);
				break;
			}
			Rec->bAllocated = true;
			Rec->AllocatedFrame = FrameCounter;
			ActiveBrickKeys.Add(GlobalCoord);
			RegisterActiveFarSlot(GlobalCoord, *Rec);
		}
		else if (Rec->PageList.Num() < DesiredPages)
		{
			TArray<uint32> ExtraPages;
			if (VisFacesAllocator.AllocatePages(DesiredPages - Rec->PageList.Num(), ExtraPages))
			{
				Rec->PageList.Append(ExtraPages);
			}
		}

		Rec->AllocationGen = ++NextAllocationGen;
		if (!RelightHints.IsEmpty())
		{
			FRelightHint& Hint = RelightHints[GetBrickSlot(*Rec)];
			if (bNewAllocation)
			{
				if (Hint.OccupantGen != 0)
				{
					++Stress.Reused;
					// Invalidate an unexpired hint for the old owner before the priority queue sees it.
					if (FeedbackMode && FeedbackMode == LastFeedbackMode && Hint.HitFrame >= FeedbackStartFrame &&
						Hint.HitFrame != 0 && FrameCounter - Hint.HitFrame <= MaxHitAge &&
						Hint.HitMaxGen < Rec->AllocationGen)
					{
						++Stress.StaleSlots;
					}
				}
				Hint.OccupantGen = Rec->AllocationGen;
			}
			Hint.HitFrame = 0;
			Hint.ChangedGen = 0;
			Hint.ChangedBounces = 0;
		}

		FBrickGIDispatchBrickGPU Cmd;
		Cmd.BrickCoord = GlobalToLocalBrick(GlobalCoord);
		Cmd.AtlasBiasPacked = uint32(Rec->AtlasBias.X) | (uint32(Rec->AtlasBias.Y) << 16);
		Cmd.TriStart = bUseHwVox ? 0u : uint32(Upload->VoxelizerTriangles.Num());
		Cmd.TriCount = bUseHwVox ? 0u : uint32(BrickTris.Num());
		Cmd.PageTableStart = uint32(Upload->BrickPageTable.Num());
		Cmd.PageCount = uint32(Rec->PageList.Num());

		if (!bUseHwVox)
		{
			Upload->VoxelizerTriangles.Append(BrickTris);
		}
		Upload->BrickPageTable.Append(Rec->PageList);
		Upload->BricksToVoxelize.Add(Cmd);
		if (bUseHwVox)
		{
			Upload->FarBrickBigProxyMasks.Add(bHwVoxPerBrickFilter ? FarBigProxyMask : ~0ull);
		}
		FBrickPageReclaimMeta ReclaimMeta;
		ReclaimMeta.GlobalCoord    = GlobalCoord;
		ReclaimMeta.AllocationGen  = Rec->AllocationGen;
		ReclaimMeta.AllocatedPages = uint32(Rec->PageList.Num());
		ReclaimMeta.ResetGen       = ResetGeneration;
		Upload->BricksToVoxelizeMeta.Add(ReclaimMeta);

		Rec->bDirty = false;
		Rec->bVoxelized = true;
		SyncActiveFarSlotState(*Rec);
		if (!Rec->bQueuedForInject)
		{
			Rec->bQueuedForInject = true;
			WaitForInjectBricks.Add(GlobalCoord);
		}
		if (!CandidateBricks.IsEmpty())
		{
			BricksLitWhileVoxelizing.Add(GlobalCoord);
		}
		++ProcessedCount;
	}

	// Once streaming voxelization finishes (CandidateBricks empty), re-queue any bricks that were lit while
	// surrounding occluders (ceilings/walls) were still streaming in so they get a clean occluded relight pass.
	if (CandidateBricks.IsEmpty() && !BricksLitWhileVoxelizing.IsEmpty())
	{
		for (const FIntVector3& Coord : BricksLitWhileVoxelizing)
		{
			if (IsGlobalBrickInMapBox(Coord))
			{
				if (FBrickRecord* R = BricksTable.Find(Coord))
				{
					if (!R->bQueuedForInject)
					{
						R->bQueuedForInject = true;
						WaitForInjectBricks.Add(Coord);
					}
				}
			}
		}
		BricksLitWhileVoxelizing.Reset();
	}

	const uint64 T_AfterFarVox = bCpuProf ? FPlatformTime::Cycles64() : 0;

	// 3. Gather lights & sky + update scene-static gate BEFORE lighting scheduling so GameThread and RenderThread
	//    share the exact same EffectiveLightInterval (prevents discarding half of GT's cursor steps when Interval > 1).
	const bool bMeasureCpu = CVarBrickGIPack7CpuStats.GetValueOnGameThread() != 0;
	const uint64 StartCycles = bMeasureCpu ? FPlatformTime::Cycles64() : 0;
	const TCHAR* StaticLogReason = nullptr;
	if (!bUseHints)
	{
		PriorityTick = 0;
	}
	if (bLastLightPriority && !bLightPriority)
	{
		for (FRelightHint& Hint : RelightHints)
		{
			Hint.ChangedGen = 0;
			Hint.ChangedBounces = 0;
		}
		bPendingLightChanges = false;
	}
	bLastLightPriority = bLightPriority;
	bool bStaleFeedback = false;
	const bool bGotFeedback = UpdateHitFeedback(FeedbackMode, bStaleFeedback, Stress);
	int32 ChangedBricks = 0;
	bool bGlobalChange = false;
	GatherSceneLights(Upload->Lights, Upload->SkyAmbientColor, bLightPriority, bPack7Stats ? &Stress : nullptr);

	Upload->ResetGen = ResetGeneration;
	Upload->TotalActiveBricks = BrickAllocator.GetAllocatedCount();
	Upload->TotalAllocatedPages = VisFacesAllocator.GetAllocatedCount();
	Upload->PendingCandidateBricks = CandidateBricks.Num();

	// Scene-static gate for r.BrickGI.AdaptiveLightingInterval. Stretching the steady-state relight interval is only
	// invisible once the bounce energy has converged, so any change that perturbs it (geometry re-voxelized/cleared,
	// light added/removed/moved/recoloured, sky colour change) starts a hold period sized to let every active brick
	// receive HoldUpdates more round-robin updates at the normal interval (multi-bounce + probe temporal filtering need ~30 updates to match the baseline curve on device-class scenes, measured with -BrickGIAdaptiveDynTest).
	{
		uint32 LightsHash = FCrc::MemCrc32(Upload->Lights.GetData(), Upload->Lights.Num() * sizeof(FBrickGILightGPU));
		LightsHash = FCrc::MemCrc32(&Upload->SkyAmbientColor, sizeof(FLinearColor), LightsHash);
		const float SkyIntensity = CVarBrickGISkyIntensity.GetValueOnGameThread();
		const bool bLightsChanged = !bHasLightsHash || (LightsHash != LastLightsHash) ||
			(bLightPriority && SkyIntensity != LastSkyIntensity);
		if (bLightPriority && bLightsChanged)
		{
			ChangedBricks = MarkChangedLights(*Upload, bGlobalChange);
		}
		bool bTriggeredStepBurst = false;
		if (bHasLightsHash && bLightsChanged)
		{
			FVector4f StepSphere = FVector4f::Zero();
			if (DetectLightStepChange(*Upload, StepSphere))
			{
				LightChangeBurstFrames = 8;
				StepLightPriorityFrames = 64;
				LightChangeBurstSphere = StepSphere;
				bTriggeredStepBurst = true;
			}
		}
		if (!bTriggeredStepBurst)
		{
			if (LightChangeBurstFrames > 0)
			{
				--LightChangeBurstFrames;
				if (LightChangeBurstFrames == 0)
				{
					LightChangeBurstSphere = FVector4f::Zero();
				}
			}
			if (StepLightPriorityFrames > 0)
			{
				--StepLightPriorityFrames;
			}
		}
		Upload->LightChangeBurstFrames = uint32(LightChangeBurstFrames);
		Upload->LightChangeBurstSphere = LightChangeBurstSphere;
		LastSkyIntensity = SkyIntensity;
		LastLightsHash = LightsHash;
		bHasLightsHash = true;
		const bool bGeometryChanged = !Upload->BricksToVoxelize.IsEmpty() || !Upload->BricksToClear.IsEmpty() || Upload->bResetAll;

		const int32 HoldUpdates = FMath::Max(0, CVarBrickGIAdaptiveChangeHoldUpdates.GetValueOnGameThread());
		if (HoldUpdates > 0 && (bLightsChanged || bGeometryChanged))
		{
			const int32 BricksPerUpdate = FMath::Max(1, CVarBrickGILightingBricksPerFrame.GetValueOnGameThread());
			const int32 RoundRobinUpdates = FMath::DivideAndRoundUp(FMath::Max(1, Upload->TotalActiveBricks), BricksPerUpdate);
			const int32 BaseInterval = FMath::Max(1, CVarBrickGILightingUpdateInterval.GetValueOnGameThread());
			ChangeHoldFrames = HoldUpdates * RoundRobinUpdates * BaseInterval;
			LastChangeReason = bGeometryChanged ? TEXT("geometry") : TEXT("lights");
		}
		else if (ChangeHoldFrames > 0)
		{
			--ChangeHoldFrames;
		}

		const bool bCamStatic = (StaticCameraFrames >= FMath::Max(1, CVarBrickGIStaticCameraFrames.GetValueOnGameThread()));
		Upload->bSceneStatic = bCamStatic && (ChangeHoldFrames == 0);
		if (Upload->bSceneStatic != bLastSceneStatic && CVarBrickGIAdaptiveLightingInterval.GetValueOnGameThread() > 1)
		{
			StaticLogReason = Upload->bSceneStatic ? TEXT("camera+scene settled") : (!bCamStatic ? TEXT("camera moved") : LastChangeReason);
		}
		bLastSceneStatic = Upload->bSceneStatic;
	}

	// 4. Schedule active voxelized bricks for DirectLighting + Multi-Bounce Radiosity
	//    Priority: (a) newly voxelized / post-streaming occlusion relight bricks (always immediate),
	//    and on periodic lighting ticks (gated by EffectiveLightInterval so cursors never skip bricks):
	//    (b) 67% near-camera frustum (< 12m, fast multi-bounce convergence in the active room),
	//    (c) 17% mid-field frustum (12m-40m), (d) 16% global round-robin across all active bricks.
	const int32 MaxLightingBricks = FMath::Max(1, CVarBrickGILightingBricksPerFrame.GetValueOnGameThread());
	const int32 LightInterval = FMath::Max(1, CVarBrickGILightingUpdateInterval.GetValueOnGameThread());
	const int32 AdaptiveMul = Upload->bSceneStatic
		? FMath::Max(1, CVarBrickGIAdaptiveLightingInterval.GetValueOnGameThread())
		: 1;
	const int32 EffectiveLightInterval = LightInterval * AdaptiveMul;
	++FramesSinceLightingSchedule;
	const bool bPeriodicLightingDue = (EffectiveLightInterval <= 1) || (FramesSinceLightingSchedule >= EffectiveLightInterval);
	if (bPeriodicLightingDue)
	{
		FramesSinceLightingSchedule = 0;
	}

	// Spec 024 (P0-3): Zero TSet heap allocs & zero TSet::Contains/TMap::Find in Stage 4 — 100% stack bitset + flat ActiveFarSlots!
	uint64 ScheduledSlotBits[64] = {};
	TArray<FIntVector3, TInlineAllocator<32>> ScheduledKeysThisFrame;
	int32 MirrorCandidates = 0, DiffuseCandidates = 0, PriorityLit = 0;
	uint64 MaxAge = 0;
	auto IsSlotScheduled = [&](uint16 Slot) -> bool
	{
		return (ScheduledSlotBits[Slot >> 6] & (1ull << (Slot & 63))) != 0ull;
	};
	auto TryAddLightingSlot = [&](uint16 Slot)
	{
		if (Slot >= FarSlotMeta.Num() || IsSlotScheduled(Slot))
		{
			return;
		}
		FActiveFarSlotMeta& Meta = FarSlotMeta[Slot];
		if (!Meta.bVoxelized || !IsGlobalBrickInMapBox(Meta.Key))
		{
			return;
		}
		FBrickGIDispatchBrickGPU LitCmd{};
		LitCmd.BrickCoord = GlobalToLocalBrick(Meta.Key);
		LitCmd.AtlasBiasPacked = Meta.AtlasBiasPacked;
		LitCmd.PageCount = uint32(Meta.PageCount);
		Upload->BricksToLight.Add(LitCmd);
		ScheduledSlotBits[Slot >> 6] |= (1ull << (Slot & 63));
		if (!CandidateBricks.IsEmpty())
		{
			ScheduledKeysThisFrame.Add(Meta.Key);
		}
		Meta.LastLitFrame = FrameCounter;
		if (FBrickRecord* Rec = BricksTable.Find(Meta.Key))
		{
			Rec->LastLitFrame = FrameCounter;
		}
		if (bUseHints)
		{
			FRelightHint& Hint = RelightHints[Slot];
			if (Hint.ChangedGen == Meta.AllocationGen && Hint.ChangedBounces > 1)
			{
				--Hint.ChangedBounces;
			}
			else
			{
				Hint.ChangedGen = 0;
				Hint.ChangedBounces = 0;
			}
		}
	};
	auto TryAddLightingBrick = [&](const FIntVector3& Key)
	{
		FBrickRecord* Rec = BricksTable.Find(Key);
		if (!Rec || !Rec->bAllocated || !Rec->bVoxelized || !IsGlobalBrickInMapBox(Key))
		{
			return;
		}
		const int32 LitSlot = GetBrickSlot(*Rec);
		if (LitSlot >= 0 && LitSlot < FarSlotMeta.Num())
		{
			TryAddLightingSlot(uint16(LitSlot));
		}
	};

	// (a) Prioritize newly voxelized / occlusion-relight bricks first (O(N) single bulk erase instead of per-element shift)
	int32 DrainedInject = 0;
	while (DrainedInject < WaitForInjectBricks.Num() && Upload->BricksToLight.Num() < MaxLightingBricks)
	{
		const FIntVector3 InjectCoord = WaitForInjectBricks[DrainedInject++];
		if (FBrickRecord* R = BricksTable.Find(InjectCoord))
		{
			R->bQueuedForInject = false;
		}
		TryAddLightingBrick(InjectCoord);
	}
	if (DrainedInject > 0)
	{
		WaitForInjectBricks.RemoveAt(0, DrainedInject, EAllowShrinking::No);
		Upload->bHasPriorityLighting = true;
	}

	// (b) 3-tier distance-prioritized periodic scheduling (100% flat ActiveFarSlots + stack bitset!)
	const int32 NumActiveSlots = ActiveFarSlots.Num();
	if (bPeriodicLightingDue && Upload->BricksToLight.Num() < MaxLightingBricks && NumActiveSlots > 0)
	{
		const int32 Available = MaxLightingBricks - Upload->BricksToLight.Num();
		int32 GlobalReserve = 0;
		uint16 OldestGlobalSlots[4] = { 0, 0, 0, 0 };
		uint64 OldestGlobalAges[4] = { 0, 0, 0, 0 };
		int32 NumOldestGlobal = 0;
		if (bUseHints)
		{
			++PriorityTick;
			uint64 OldestActiveAge = 0;
			for (const uint16 Slot : ActiveFarSlots)
			{
				const FActiveFarSlotMeta& Meta = FarSlotMeta[Slot];
				if (!Meta.bVoxelized || Meta.bDirty || Meta.LastLitFrame == FrameCounter)
				{
					continue;
				}
				if (!IsSlotScheduled(Slot) && IsGlobalBrickInMapBox(Meta.Key))
				{
					const uint64 Age = FrameCounter - Meta.LastLitFrame;
					OldestActiveAge = FMath::Max(OldestActiveAge, Age);
					if (NumOldestGlobal < 4 || Age > OldestGlobalAges[NumOldestGlobal - 1])
					{
						int32 InsertIdx = (NumOldestGlobal < 4) ? NumOldestGlobal++ : 3;
						while (InsertIdx > 0 && Age > OldestGlobalAges[InsertIdx - 1])
						{
							OldestGlobalAges[InsertIdx] = OldestGlobalAges[InsertIdx - 1];
							OldestGlobalSlots[InsertIdx] = OldestGlobalSlots[InsertIdx - 1];
							--InsertIdx;
						}
						OldestGlobalAges[InsertIdx] = Age;
						OldestGlobalSlots[InsertIdx] = Slot;
					}
				}
			}
			if (Available == 1)
			{
				GlobalReserve = int32(PriorityTick % 3u == 0u);
			}
			else if (OldestActiveAge >= 380u)
			{
				GlobalReserve = FMath::Min(2, FMath::Max(1, Available / 4));
			}
			else if (StepLightPriorityFrames > 0)
			{
				GlobalReserve = 0;
			}
			else if (OldestActiveAge >= 200u)
			{
				GlobalReserve = FMath::Min(2, FMath::Max(1, Available / 4));
			}
			else if (OldestActiveAge >= 140u)
			{
				GlobalReserve = 1;
			}
			else
			{
				GlobalReserve = 0;
			}
			const int32 HintAvail = FMath::Max(0, Available - GlobalReserve);
			const int32 NearHintBudget = Available == 1
				? int32(PriorityTick % 3u == 1u)
				: (bPendingLightChanges ? FMath::Min(HintAvail, FMath::Max(1, (Available * 3) / 4)) : FMath::Min(HintAvail, FMath::Max(1, Available / 3)));
			const int32 FarHintBudget = Available == 1
				? int32(PriorityTick % 3u == 1u)
				: FMath::Min(HintAvail, FMath::Max(1, Available / 6));
			const bool bRecentFeedback = LatestHitFrame != 0 && FrameCounter - LatestHitFrame <= MaxHitAge;
			if (NearHintBudget && (bPendingLightChanges || bRecentFeedback))
			{
				const float BrickCellCmHint = GetBrickCellSizeCm();
				const float NearSphereSqHint = 450.0f * 450.0f;
				const float NearFrustumSqHint = 950.0f * 950.0f;
				const bool bHasCamFwdHint = CamForward.SizeSquared() > 0.25f;

				struct FCandidate
				{
					uint16 Slot;
					uint64 LastLit;
					int32 Rank;
				};
				auto Worse = [](const FCandidate& A, const FCandidate& B)
				{
					return A.Rank != B.Rank ? A.Rank < B.Rank : A.LastLit > B.LastLit;
				};
				TArray<FCandidate, TInlineAllocator<16>> BestNear;
				TArray<FCandidate, TInlineAllocator<8>> BestFar;
				bPendingLightChanges = false;
				for (const uint16 Slot : ActiveFarSlots)
				{
					const FActiveFarSlotMeta& Meta = FarSlotMeta[Slot];
					if (!Meta.bVoxelized || Meta.bDirty || Meta.LastLitFrame == FrameCounter)
					{
						continue;
					}
					const FRelightHint& Hint = RelightHints[Slot];
					const bool bChanged = bLightPriority && Hint.ChangedGen == Meta.AllocationGen && Hint.ChangedBounces > 0;
					const bool bHit = bRecentFeedback && Hint.HitFrame >= FeedbackStartFrame &&
						Hint.HitFrame > Meta.LastLitFrame && FrameCounter - Hint.HitFrame <= MaxHitAge &&
						Meta.AllocationGen <= Hint.HitMaxGen;
					if (!bChanged && !bHit)
					{
						continue;
					}
					bPendingLightChanges |= bChanged;
					MirrorCandidates += int32(bHit && Hint.bMirror);
					DiffuseCandidates += int32(bHit && !Hint.bMirror);
					MaxAge = FMath::Max(MaxAge, FrameCounter - Meta.LastLitFrame);

					bool bNearCam = false;
					if (bHasCamFwdHint)
					{
						const FVector3f Center(
							(float(Meta.Key.X) + 0.5f) * BrickCellCmHint,
							(float(Meta.Key.Y) + 0.5f) * BrickCellCmHint,
							(float(Meta.Key.Z) + 0.5f) * BrickCellCmHint);
						const FVector3f ToBrick = Center - CamPos;
						const float DistSq = ToBrick.SizeSquared();
						if (DistSq <= NearSphereSqHint)
						{
							bNearCam = true;
						}
						else if (DistSq <= NearFrustumSqHint)
						{
							bNearCam = FVector3f::DotProduct(ToBrick * FMath::InvSqrt(DistSq), CamForward) >= 0.25f;
						}
					}

					const bool bIsNearOrMirror = (bChanged && bNearCam) || (bHit && (Hint.bMirror || bNearCam));
					int32 Rank = 0;
					if (bChanged && bNearCam)
					{
						Rank = 16 + int32(Hint.ChangedBounces) * 4 + (bHit ? (Hint.bMirror ? 3 : 2) : 0);
					}
					else if (bHit && (Hint.bMirror || bNearCam))
					{
						Rank = (Hint.bMirror ? 10 : 8) + (bChanged ? 2 : 0);
					}
					else if (bChanged)
					{
						Rank = 4 + (bHit ? 1 : 0);
					}
					else
					{
						Rank = 1;
					}

					const FCandidate Candidate{Slot, Meta.LastLitFrame, Rank};
					if (bIsNearOrMirror)
					{
						if (BestNear.Num() == NearHintBudget)
						{
							if (!Worse(BestNear.HeapTop(), Candidate))
							{
								continue;
							}
							BestNear.HeapPopDiscard(Worse, EAllowShrinking::No);
						}
						BestNear.HeapPush(Candidate, Worse);
					}
					else
					{
						if (BestFar.Num() == FarHintBudget)
						{
							if (!Worse(BestFar.HeapTop(), Candidate))
							{
								continue;
							}
							BestFar.HeapPopDiscard(Worse, EAllowShrinking::No);
						}
						BestFar.HeapPush(Candidate, Worse);
					}
				}
				for (const FCandidate& Candidate : BestNear)
				{
					TryAddLightingSlot(Candidate.Slot);
				}
				const int32 FarAllow = FMath::Min(BestFar.Num(), FMath::Max(0, NearHintBudget - BestNear.Num()));
				for (int32 fi = 0; fi < FarAllow; ++fi)
				{
					TryAddLightingSlot(BestFar[fi].Slot);
				}
				PriorityLit = BestNear.Num() + FarAllow;
			}
		}

		const int32 RemainingBudget = MaxLightingBricks - Upload->BricksToLight.Num();
		const int32 FrustumLimit = MaxLightingBricks - GlobalReserve;
		const int32 NearFrustumTarget = FMath::Min(FrustumLimit, Upload->BricksToLight.Num() + FMath::Max(1, (RemainingBudget * 3) / 4));
		const int32 MidFrustumTarget = FMath::Min(FrustumLimit, NearFrustumTarget + FMath::Max(1, RemainingBudget / 6));
		const float BrickCellCm = GetBrickCellSizeCm();
		const float NearSphereDistSq = 450.0f * 450.0f;
		const float NearFrustumDistSq = 950.0f * 950.0f;
		const float MidFrustumDistSq = 4000.0f * 4000.0f;

		if (CamForward.SizeSquared() > 0.25f)
		{
			// Tier 1: Immediate near-camera room (< 4.5m sphere or < 12m forward cone) — 0 TSet/TMap lookups!
			int32 LastNearIdx = NearFrustumLightingCursor % NumActiveSlots;
			for (int32 Step = 0; Step < NumActiveSlots && Upload->BricksToLight.Num() < NearFrustumTarget; ++Step)
			{
				const int32 Idx = (NearFrustumLightingCursor + Step) % NumActiveSlots;
				LastNearIdx = (Idx + 1) % NumActiveSlots;
				const uint16 Slot = ActiveFarSlots[Idx];
				if (IsSlotScheduled(Slot))
				{
					continue;
				}
				const FActiveFarSlotMeta& Meta = FarSlotMeta[Slot];
				if (!Meta.bVoxelized || !IsGlobalBrickInMapBox(Meta.Key))
				{
					continue;
				}
				const FVector3f BrickCenter(
					(float(Meta.Key.X) + 0.5f) * BrickCellCm,
					(float(Meta.Key.Y) + 0.5f) * BrickCellCm,
					(float(Meta.Key.Z) + 0.5f) * BrickCellCm);
				const FVector3f ToBrick = BrickCenter - CamPos;
				const float DistSq = ToBrick.SizeSquared();
				if (DistSq > NearFrustumDistSq)
				{
					continue;
				}
				if (DistSq > NearSphereDistSq)
				{
					const float InvDist = FMath::InvSqrt(DistSq);
					if (FVector3f::DotProduct(ToBrick * InvDist, CamForward) < 0.25f)
					{
						continue;
					}
				}
				TryAddLightingSlot(Slot);
			}
			NearFrustumLightingCursor = LastNearIdx;

			// Tier 2: Mid-field forward frustum (12m - 40m); also absorbs unused Tier-1 budget — 0 TSet/TMap lookups!
			int32 LastMidIdx = FrustumLightingCursor % NumActiveSlots;
			for (int32 Step = 0; Step < NumActiveSlots && Upload->BricksToLight.Num() < MidFrustumTarget; ++Step)
			{
				const int32 Idx = (FrustumLightingCursor + Step) % NumActiveSlots;
				LastMidIdx = (Idx + 1) % NumActiveSlots;
				const uint16 Slot = ActiveFarSlots[Idx];
				if (IsSlotScheduled(Slot))
				{
					continue;
				}
				const FActiveFarSlotMeta& Meta = FarSlotMeta[Slot];
				if (!Meta.bVoxelized || !IsGlobalBrickInMapBox(Meta.Key))
				{
					continue;
				}
				const FVector3f BrickCenter(
					(float(Meta.Key.X) + 0.5f) * BrickCellCm,
					(float(Meta.Key.Y) + 0.5f) * BrickCellCm,
					(float(Meta.Key.Z) + 0.5f) * BrickCellCm);
				const FVector3f ToBrick = BrickCenter - CamPos;
				const float DistSq = ToBrick.SizeSquared();
				if (DistSq > MidFrustumDistSq)
				{
					continue;
				}
				if (DistSq > NearSphereDistSq)
				{
					const float InvDist = FMath::InvSqrt(DistSq);
					if (FVector3f::DotProduct(ToBrick * InvDist, CamForward) < 0.25f)
					{
						continue;
					}
				}
				TryAddLightingSlot(Slot);
			}
			FrustumLightingCursor = LastMidIdx;
		}

		// Tier 3: Oldest-first fairness reserve + global round-robin across all active slots
		int32 LastRoundRobinIdx = LightingRoundRobinCursor % NumActiveSlots;
		const int32 BeforeRR = Upload->BricksToLight.Num();
		for (int32 oi = 0; oi < NumOldestGlobal && (Upload->BricksToLight.Num() - BeforeRR) < GlobalReserve && Upload->BricksToLight.Num() < MaxLightingBricks; ++oi)
		{
			TryAddLightingSlot(OldestGlobalSlots[oi]);
		}
		for (int32 Step = 0; Step < NumActiveSlots && Upload->BricksToLight.Num() < MaxLightingBricks; ++Step)
		{
			const int32 Idx = (LightingRoundRobinCursor + Step) % NumActiveSlots;
			LastRoundRobinIdx = (Idx + 1) % NumActiveSlots;
			TryAddLightingSlot(ActiveFarSlots[Idx]);
		}
		LightingRoundRobinCursor = LastRoundRobinIdx;
		if (bPack7Stats)
		{
			int32 Eligible = 0;
			int32 Stale400 = 0;
			uint64 Oldest = 0;
			for (const uint16 Slot : ActiveFarSlots)
			{
				const FActiveFarSlotMeta& Meta = FarSlotMeta[Slot];
				if (!Meta.bVoxelized || Meta.bDirty || !IsGlobalBrickInMapBox(Meta.Key))
				{
					continue;
				}
				++Eligible;
				const uint64 Age = FrameCounter - Meta.LastLitFrame;
				Oldest = FMath::Max(Oldest, Age);
				Stale400 += int32(Age > 400u);
			}
			UE_LOG(LogMobileBrickGI, Display, TEXT("PACK10_FAIRNESS frame=%llu eligible=%d rr=%d reserve=%d priority=%d total=%d oldest=%llu stale400=%d burst=%u"),
				FrameCounter, Eligible, Upload->BricksToLight.Num() - BeforeRR, GlobalReserve, PriorityLit, Upload->BricksToLight.Num(), Oldest, Stale400, Upload->LightChangeBurstFrames);
		}
	}

	if (!CandidateBricks.IsEmpty())
	{
		for (const FIntVector3& Coord : ScheduledKeysThisFrame)
		{
			BricksLitWhileVoxelizing.Add(Coord);
		}
	}

	// Spec 019 (Pack 12): Optional Cascade 0 Near High-Res Clipmap (32x32x16 bricks at 0.5x VoxelSizeCm,
	// sharing physical BrickAllocator & VisFacesAllocator -> +34 KB permanent VRAM for 2x indoor precision + 500m+ reach!)
	if (bCascadeNear)
	{
		const float NearVoxelSize = CurrentVoxelSize * 0.5f;
		const float NearBrickSize = NearVoxelSize * float(BrickGIConstants::BrickVoxelDim);
		auto WorldToNearBrick = [NearBrickSize](const FVector3f& P) -> FIntVector3
		{
			return FIntVector3(
				FMath::FloorToInt(P.X / NearBrickSize),
				FMath::FloorToInt(P.Y / NearBrickSize),
				FMath::FloorToInt(P.Z / NearBrickSize));
		};
		auto IsInNearBox = [&](const FIntVector3& G) -> bool
		{
			const FIntVector3 L = G - NearMapBoxMinGlobalBrick;
			return L.X >= 0 && L.X < BrickGIConstants::NearBricksXY &&
				L.Y >= 0 && L.Y < BrickGIConstants::NearBricksXY &&
				L.Z >= 0 && L.Z < BrickGIConstants::NearBricksZ;
		};

		const FIntVector3 CamNearBrick = WorldToNearBrick(CamPos);
		const FIntVector3 DesiredNearMin(
			CamNearBrick.X - BrickGIConstants::NearBricksXY / 2,
			CamNearBrick.Y - BrickGIConstants::NearBricksXY / 2,
			CamNearBrick.Z - BrickGIConstants::NearBricksZ / 2);

		if (!bNearInitializedOrigin)
		{
			NearMapBoxMinGlobalBrick = DesiredNearMin;
			bNearInitializedOrigin = true;
		}
		else
		{
			const FIntVector3 NearDelta = DesiredNearMin - NearMapBoxMinGlobalBrick;
			if (FMath::Abs(NearDelta.X) >= BrickGIConstants::BrickGroupDim ||
				FMath::Abs(NearDelta.Y) >= BrickGIConstants::BrickGroupDim ||
				FMath::Abs(NearDelta.Z) >= BrickGIConstants::BrickGroupDim)
			{
				const FIntVector3 AlignedNearShift(
					(NearDelta.X / BrickGIConstants::BrickGroupDim) * BrickGIConstants::BrickGroupDim,
					(NearDelta.Y / BrickGIConstants::BrickGroupDim) * BrickGIConstants::BrickGroupDim,
					(NearDelta.Z / BrickGIConstants::BrickGroupDim) * BrickGIConstants::BrickGroupDim);
				NearMapBoxMinGlobalBrick += AlignedNearShift;
				Upload->NearReprojection.bNeedsReprojection = true;
				Upload->NearReprojection.BrickShift = AlignedNearShift;

				TArray<FIntVector3> NearOut;
				for (const auto& Pair : NearBricksTable)
				{
					if (!IsInNearBox(Pair.Key))
					{
						NearOut.Add(Pair.Key);
					}
				}
				for (const FIntVector3& Key : NearOut)
				{
					if (FBrickRecord* Rec = NearBricksTable.Find(Key))
					{
						if (Rec->bAllocated)
						{
							BrickAllocator.Free(Rec->AtlasBias);
							VisFacesAllocator.FreePagesList(Rec->PageList);
						}
					}
					NearBricksTable.Remove(Key);
					NearActiveBrickKeys.RemoveSingleSwap(Key);
				}
				if (!NearOut.IsEmpty())
				{
					auto NearRemoved = [this](const FIntVector3& C) { return !NearBricksTable.Contains(C); };
					NearCandidateBricks.RemoveAllSwap(NearRemoved, EAllowShrinking::No);
					NearWaitForInjectBricks.RemoveAll(NearRemoved);
					bNearCandidatesDirtySort = true;
				}
			}
		}

		Upload->bHasNearCascade = true;
		Upload->NearVoxelSizeCm = NearVoxelSize;
		Upload->NearWorldOriginCm = FVector3f(
			NearMapBoxMinGlobalBrick.X * NearBrickSize,
			NearMapBoxMinGlobalBrick.Y * NearBrickSize,
			NearMapBoxMinGlobalBrick.Z * NearBrickSize);

		const FIntVector3 NearMax = NearMapBoxMinGlobalBrick + FIntVector3(
			BrickGIConstants::NearBricksXY - 1, BrickGIConstants::NearBricksXY - 1, BrickGIConstants::NearBricksZ - 1);
		auto MarkNearRangeDirty = [&](const FIntVector3& BMin, const FIntVector3& BMax)
		{
			if ((BMax - BMin).GetMin() < 0) return;
			for (int32 z = BMin.Z; z <= BMax.Z; ++z)
			{
				for (int32 y = BMin.Y; y <= BMax.Y; ++y)
				{
					for (int32 x = BMin.X; x <= BMax.X; ++x)
					{
						const FIntVector3 Key(x, y, z);
						FBrickRecord* Ex = NearBricksTable.Find(Key);
						if (!Ex)
						{
							FBrickRecord NewRec;
							NewRec.WorldBrickCoord = Key;
							NewRec.bDirty = true;
							NewRec.bQueuedForVox = true;
							NearBricksTable.Add(Key, MoveTemp(NewRec));
							NearCandidateBricks.Add(Key);
							bNearCandidatesDirtySort = true;
						}
						else
						{
							Ex->bDirty = true;
							if (!Ex->bQueuedForVox)
							{
								Ex->bQueuedForVox = true;
								NearCandidateBricks.Add(Key);
								bNearCandidatesDirtySort = true;
							}
						}
					}
				}
			}
		};
		auto MarkNearBoxDirty = [&](const FBox& Box)
		{
			if (!Box.IsValid) return;
			MarkNearRangeDirty(
				WorldToNearBrick(FVector3f(Box.Min)).ComponentMax(NearMapBoxMinGlobalBrick),
				WorldToNearBrick(FVector3f(Box.Max)).ComponentMin(NearMax));
		};

		if (NearBricksTable.IsEmpty() || Upload->NearReprojection.bNeedsReprojection || bDoFullRescan)
		{
			const FBox NearWorldBox(
				FVector(Upload->NearWorldOriginCm),
				FVector(Upload->NearWorldOriginCm) + FVector(
					BrickGIConstants::NearBricksXY * NearBrickSize,
					BrickGIConstants::NearBricksXY * NearBrickSize,
					BrickGIConstants::NearBricksZ * NearBrickSize));
			const FBox3f NearBox3f(FVector3f(NearWorldBox.Min), FVector3f(NearWorldBox.Max));
			if (NearBricksTable.IsEmpty() || Upload->NearReprojection.bNeedsReprojection)
			{
				// Spec 025 (P1-2): Query 32x32 XY spatial grid for NearWorldBox instead of O(N) full-world TrackedPrimitives scan!
				ForEachPrimitiveInBox(NearWorldBox, [&](const FCachedPrimEntry& E)
				{
					if (!E.bIsInstanced)
					{
						MarkNearBoxDirty(E.WorldBounds);
					}
					else
					{
						for (const FBox3f& InstBox : E.State->InstanceWorldBoxes)
						{
							if (InstBox.Intersect(NearBox3f))
							{
								MarkNearBoxDirty(FBox(FVector(InstBox.Min), FVector(InstBox.Max)));
							}
						}
					}
				});
				if (bUseGpuTerrainVox && CachedTerrainHeightfield.IsValid())
				{
					const bool bNearSkipOld = !NearBricksTable.IsEmpty() && Upload->NearReprojection.bNeedsReprojection;
					const FIntVector3 NearOldMin = NearMapBoxMinGlobalBrick - Upload->NearReprojection.BrickShift;
					const FIntVector3 NearOldMax = NearMax - Upload->NearReprojection.BrickShift;
					MarkUnifiedTerrainDirty(NearWorldBox, NearMapBoxMinGlobalBrick, NearMax, NearBrickSize, MarkNearRangeDirty, bNearSkipOld, NearOldMin, NearOldMax);
				}
				else
				{
					for (const auto& Pair : TrackedLandscapeComps)
					{
						if (Pair.Key.IsValid())
						{
							MarkLandscapeSurfaceDirty(Pair.Value, NearWorldBox, NearBrickSize, MarkNearBoxDirty);
						}
					}
				}
			}
		}
		for (const FBox& DirtyBox : DrainedEmissiveBounds)
		{
			MarkNearBoxDirty(DirtyBox);
		}

		// Spec 023 (Pack 16): O(N) Partial Top-K selection (nth_element + sort last 32) for NearCandidateBricks
		const bool bCamMovedNearSort = FVector3f::DistSquared(CamPos, LastNearSortCamPos) > (250.0f * 250.0f) ||
			FVector3f::DotProduct(CamForward, LastNearSortCamFwd) < 0.94f;
		if (NearCandidateBricks.Num() > 1 && (bNearCandidatesDirtySort || bCamMovedNearSort || NearTopKRemaining <= 0))
		{
			auto NearDescPred = [&](const FIntVector3& A, const FIntVector3& B)
			{
				const FVector3f CA((A.X + 0.5f) * NearBrickSize, (A.Y + 0.5f) * NearBrickSize, (A.Z + 0.5f) * NearBrickSize);
				const FVector3f CB((B.X + 0.5f) * NearBrickSize, (B.Y + 0.5f) * NearBrickSize, (B.Z + 0.5f) * NearBrickSize);
				return FVector3f::DistSquared(CA, CamPos) > FVector3f::DistSquared(CB, CamPos);
			};
			const int32 NumNearCand = NearCandidateBricks.Num();
			const int32 NearTopK = FMath::Min(32, NumNearCand);
			FIntVector3* NearPtr = NearCandidateBricks.GetData();
			if (NumNearCand > NearTopK)
			{
				std::nth_element(NearPtr, NearPtr + (NumNearCand - NearTopK), NearPtr + NumNearCand, NearDescPred);
			}
			std::sort(NearPtr + (NumNearCand - NearTopK), NearPtr + NumNearCand, NearDescPred);
			NearTopKRemaining = NearTopK;
			bNearCandidatesDirtySort = false;
			LastNearSortCamPos = CamPos;
			LastNearSortCamFwd = CamForward;
		}

		const int32 MaxNearVoxPerFrame = FMath::Clamp(CVarBrickGIBricksPerFrame.GetValueOnGameThread() / 2, 2, 32);
		int32 NearVoxCount = 0;
		while (!NearCandidateBricks.IsEmpty() && NearVoxCount < MaxNearVoxPerFrame)
		{
			const FIntVector3 GlobalCoord = NearCandidateBricks.Pop(EAllowShrinking::No);
			if (NearTopKRemaining > 0) { --NearTopKRemaining; }
			if (!IsInNearBox(GlobalCoord)) continue;
			FBrickRecord* Rec = NearBricksTable.Find(GlobalCoord);
			if (!Rec) continue;
			Rec->bQueuedForVox = false;

			// Spec 024 (P0-2): Single O(1) spatial-grid query computes BOTH Near geometry overlap AND 64-bit BigProxyMask!
			const FBox NearBrickBox(
				FVector(GlobalCoord.X * NearBrickSize, GlobalCoord.Y * NearBrickSize, GlobalCoord.Z * NearBrickSize) - FVector(5.0),
				FVector((GlobalCoord.X + 1) * NearBrickSize, (GlobalCoord.Y + 1) * NearBrickSize, (GlobalCoord.Z + 1) * NearBrickSize) + FVector(5.0));
			int32 DummyNearTris = 0;
			uint64 NearBigProxyMask = ~0ull;
			const bool bHasNearGeom = QueryBrickGeometryAndBigMask(NearBrickBox, NearBrickSize * 0.65f, false, DummyNearTris, NearBigProxyMask);
			if (!bHasNearGeom)
			{
				if (Rec->bAllocated)
				{
					BrickAllocator.Free(Rec->AtlasBias);
					VisFacesAllocator.FreePagesList(Rec->PageList);
				}
				NearBricksTable.Remove(GlobalCoord);
				NearActiveBrickKeys.RemoveSingleSwap(GlobalCoord);
				continue;
			}

			const int32 DesiredPages = 8;
			if (!Rec->bAllocated)
			{
				if (BrickAllocator.GetFreeCount() == 0 || VisFacesAllocator.GetFreeCount() < DesiredPages)
				{
					// Spec 021 (Pack 14): Cascade 0 Near can always reclaim slots/pages from distant backface Far bricks!
					EvictFurthestFarBricks(
						BrickAllocator.GetFreeCount() == 0 ? 1 : 0,
						FMath::Max(0, DesiredPages - VisFacesAllocator.GetFreeCount()),
						0.0f, CamPos, CamForward, Upload->BricksToClear, true);
				}
				if (!BrickAllocator.Allocate(Rec->AtlasBias))
				{
					Rec->bQueuedForVox = true;
					NearCandidateBricks.Add(GlobalCoord);
					break;
				}
				if (!VisFacesAllocator.AllocatePages(DesiredPages, Rec->PageList))
				{
					BrickAllocator.Free(Rec->AtlasBias);
					Rec->bQueuedForVox = true;
					NearCandidateBricks.Add(GlobalCoord);
					break;
				}
				Rec->bAllocated = true;
				Rec->AllocatedFrame = FrameCounter;
				NearActiveBrickKeys.Add(GlobalCoord);
			}
			Rec->AllocationGen = ++NextAllocationGen;
			FBrickGIDispatchBrickGPU Cmd;
			Cmd.BrickCoord = GlobalCoord - NearMapBoxMinGlobalBrick;
			Cmd.AtlasBiasPacked = uint32(Rec->AtlasBias.X) | (uint32(Rec->AtlasBias.Y) << 16);
			Cmd.TriStart = 0u;
			Cmd.TriCount = 0u;
			Cmd.PageTableStart = uint32(Upload->NearBrickPageTable.Num());
			Cmd.PageCount = uint32(Rec->PageList.Num());
			Upload->NearBrickPageTable.Append(Rec->PageList);
			Upload->NearBricksToVoxelize.Add(Cmd);
			Upload->NearBrickBigProxyMasks.Add(bHwVoxPerBrickFilter ? NearBigProxyMask : ~0ull);
			Rec->bDirty = false;
			Rec->bVoxelized = true;
			if (!Rec->bQueuedForInject)
			{
				Rec->bQueuedForInject = true;
				NearWaitForInjectBricks.Add(GlobalCoord);
			}
			++NearVoxCount;
		}

		const int32 MaxNearLight = FMath::Clamp(MaxLightingBricks / 2, 4, 16);
		// Spec 025 (P0-2): Inline stack array (<=16 bricks) eliminates per-frame TSet heap alloc!
		TArray<FIntVector3, TInlineAllocator<16>> ScheduledNear;
		auto TryAddNearLight = [&](const FIntVector3& Key) -> bool
		{
			if (Upload->NearBricksToLight.Num() >= MaxNearLight || ScheduledNear.Contains(Key) || !IsInNearBox(Key)) return false;
			FBrickRecord* Rec = NearBricksTable.Find(Key);
			if (!Rec || !Rec->bAllocated || !Rec->bVoxelized) return false;
			FBrickGIDispatchBrickGPU Cmd;
			Cmd.BrickCoord = Key - NearMapBoxMinGlobalBrick;
			Cmd.AtlasBiasPacked = uint32(Rec->AtlasBias.X) | (uint32(Rec->AtlasBias.Y) << 16);
			Cmd.TriStart = 0u;
			Cmd.TriCount = 0u;
			Cmd.PageTableStart = 0u;
			Cmd.PageCount = uint32(Rec->PageList.Num());
			Upload->NearBricksToLight.Add(Cmd);
			Rec->LastLitFrame = FrameCounter;
			ScheduledNear.Add(Key);
			return true;
		};

		int32 DrainedNearInject = 0;
		while (DrainedNearInject < NearWaitForInjectBricks.Num() && Upload->NearBricksToLight.Num() < MaxNearLight)
		{
			const FIntVector3 NearKey = NearWaitForInjectBricks[DrainedNearInject++];
			if (FBrickRecord* NR = NearBricksTable.Find(NearKey))
			{
				NR->bQueuedForInject = false;
			}
			TryAddNearLight(NearKey);
		}
		if (DrainedNearInject > 0)
		{
			NearWaitForInjectBricks.RemoveAt(0, DrainedNearInject, EAllowShrinking::No);
		}
		const int32 NumNearKeys = NearActiveBrickKeys.Num();
		if (bPeriodicLightingDue && NumNearKeys > 0 && Upload->NearBricksToLight.Num() < MaxNearLight)
		{
			int32 Cursor = NearLightingRoundRobinCursor;
			for (int32 Step = 0; Step < NumNearKeys && Upload->NearBricksToLight.Num() < MaxNearLight; ++Step)
			{
				const int32 Idx = (NearLightingRoundRobinCursor + Step) % NumNearKeys;
				Cursor = (Idx + 1) % NumNearKeys;
				TryAddNearLight(NearActiveBrickKeys[Idx]);
			}
			NearLightingRoundRobinCursor = Cursor;
		}
		Upload->TotalActiveNearBricks = NearActiveBrickKeys.Num();
	}

	const uint64 T_BeforeCaps = bCpuProf ? FPlatformTime::Cycles64() : 0;
	// Spec 021 (Pack 14): Gather up to 32 nearby SkeletalMesh NPC capsules for analytical indirect soft shadowing
	GatherNearbyShadowCapsules(CamPos, Upload->ShadowCapsules);

	Upload->HitMaxAllocationGen = NextAllocationGen;
	if (bMeasureCpu)
	{
		const double ElapsedUs = FPlatformTime::ToSeconds64(FPlatformTime::Cycles64() - StartCycles) * 1.0e6;
		UE_LOG(LogMobileBrickGI, Display, TEXT("[Pack7.Cpu] frame=%llu us=%.3f"), FrameCounter, ElapsedUs);
	}
	if (StaticLogReason)
	{
		UE_LOG(LogMobileBrickGI, Display, TEXT("AdaptiveLighting: static=%d frame=%llu (%s)"),
			Upload->bSceneStatic ? 1 : 0, FrameCounter, StaticLogReason);
	}
	if (bPack7Stats)
	{
		int32 Directional = 0;
		for (const FBrickGILightGPU& Light : Upload->Lights)
		{
			Directional += int32(Light.Color_Type.W == 0.0f);
		}
		UE_LOG(LogMobileBrickGI, Display, TEXT("[Pack7.StressGT] frame=%llu tracked=%d uploaded=%d directional=%d promoted=%d reused=%d rejected=%d staleSlot=%d scroll=%d entered=%d active=%d pending=%d reset=%llu"),
			FrameCounter, Stress.Tracked, Upload->Lights.Num(), Directional, Stress.Promoted, Stress.Reused,
			Stress.StaleSlots + int32(bStaleFeedback), Stress.StaleSlots, int32(Upload->Reprojection.bNeedsReprojection),
			EnteredBricks, Upload->TotalActiveBricks, Upload->PendingCandidateBricks, ResetGeneration);
		UE_LOG(LogMobileBrickGI, Display, TEXT("[Pack7.Schedule] frame=%llu mode=%d priority=%d feedback=%d stale=%d mirror=%d diffuse=%d changed=%d global=%d priorityLit=%d total=%d budget=%d maxAge=%llu"),
			FrameCounter, FeedbackMode, int32(bLightPriority), int32(bGotFeedback), int32(bStaleFeedback), MirrorCandidates, DiffuseCandidates,
			ChangedBricks, int32(bGlobalChange), PriorityLit, Upload->BricksToLight.Num(), MaxLightingBricks, MaxAge);
	}
	{
		FScopeLock Lock(&UploadLock);
		LatestUpload = Upload;
	}

	if (FMobileBrickGIModule::Get().GetViewExtension().IsValid())
	{
		FMobileBrickGIModule::Get().GetViewExtension()->SubmitWorldUpload(World, Upload);
	}
	if (bCpuProf)
	{
		const uint64 T_End = FPlatformTime::Cycles64();
		static uint32 ProfN = 0;
		static double AccTotal = 0.0, AccScan = 0.0, AccFarVox = 0.0, AccLight = 0.0, AccTail = 0.0;
		static double MaxTotal = 0.0;
		const double TotMs = FPlatformTime::ToMilliseconds64(T_End - T_Start);
		AccTotal  += TotMs;
		AccScan   += FPlatformTime::ToMilliseconds64(T_AfterScan - T_Start);
		AccFarVox += FPlatformTime::ToMilliseconds64(T_AfterFarVox - T_AfterScan);
		AccLight  += FPlatformTime::ToMilliseconds64(T_BeforeCaps - T_AfterFarVox);
		AccTail   += FPlatformTime::ToMilliseconds64(T_End - T_BeforeCaps);
		MaxTotal   = FMath::Max(MaxTotal, TotMs);
		if (++ProfN >= 40)
		{
			const double Inv = 1.0 / double(ProfN);
			UE_LOG(LogMobileBrickGI, Display, TEXT("BRICKGI_GT_PROF n=%u total=%.3f (max=%.3f) scan=%.3f farVox=%.3f lightNear=%.3f capsSub=%.3f ms | mov=%d pend=%d"),
				ProfN, AccTotal * Inv, MaxTotal, AccScan * Inv, AccFarVox * Inv, AccLight * Inv, AccTail * Inv, MovablePrimitives.Num(), CandidateBricks.Num());
			ProfN = 0; AccTotal = AccScan = AccFarVox = AccLight = AccTail = MaxTotal = 0.0;
		}
	}
}

TSharedPtr<FBrickGIFrameUpload> UBrickGISubsystem::GetLatestFrameUpload() const
{
	FScopeLock Lock(&UploadLock);
	return LatestUpload;
}

void UBrickGISubsystem::ForceFullSyncUpdate(int32 MaxIterations)
{
	for (int32 i = 0; i < MaxIterations; ++i)
	{
		Tick(0.016f);
		if (CandidateBricks.IsEmpty() && WaitForInjectBricks.IsEmpty())
		{
			break;
		}
	}
}

void UBrickGISubsystem::MarkEmissiveBoundsDirty(const FBox& WorldBounds)
{
	if (WorldBounds.IsValid)
	{
		PendingEmissiveDirtyBounds.Add(WorldBounds);
	}
}

void UBrickGISubsystem::MarkWorldSphereDirty(const FVector& Center, float Radius)
{
	const double ClampedR = FMath::Max(double(Radius), 10.0);
	MarkEmissiveBoundsDirty(FBox(Center - FVector(ClampedR), Center + FVector(ClampedR)));
}
