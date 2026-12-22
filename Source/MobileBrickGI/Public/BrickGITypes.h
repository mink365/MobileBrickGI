#pragma once

#include "CoreMinimal.h"
#include "HAL/IConsoleManager.h"

namespace BrickGIConstants
{
	// SIGGRAPH 2024 SmartGI / BrickGI exact 4-level spatial hierarchy
	static constexpr int32 BrickVoxelDim = 8;        // 8x8x8 voxels per brick
	static constexpr int32 VoxelGroupDim = 2;        // 2x2x2 voxels per virtual VoxelGroup
	static constexpr int32 BrickGroupDim = 4;        // 4x4x4 bricks per BrickGroup (64 bits)
	static constexpr int32 WorldGroupsXY = 32;       // 32x32x8 BrickGroups = 512x512x128 m at 0.5m voxel
	static constexpr int32 WorldGroupsZ  = 8;
	static constexpr int32 WorldBricksXY = WorldGroupsXY * BrickGroupDim; // 128
	static constexpr int32 WorldBricksZ  = WorldGroupsZ  * BrickGroupDim; // 32

	// Spec 019 (Pack 12): Cascade 0 Near Clipmap Grid (0.5x voxel size = 25cm default -> 64x64x32m near volume,
	// shares physical VisFaces/Mapping atlas -> only +34 KB permanent VRAM: 32 KB NearBrickTex + 2 KB NearGroupMask!)
	static constexpr int32 NearGroupsXY  = 8;
	static constexpr int32 NearGroupsZ   = 4;
	static constexpr int32 NearBricksXY  = NearGroupsXY * BrickGroupDim;  // 32
	static constexpr int32 NearBricksZ   = NearGroupsZ  * BrickGroupDim;  // 16

	// 9-texture exact 28 MB GPU pool layout
	static constexpr int32 MappingAtlasBricksX = 64; // 64*8 = 512
	static constexpr int32 MappingAtlasBricksY = 64; // 64*8 = 512 -> 512x512x8 = 2MB R8 + 8MB R32_UINT
	static constexpr int32 MaxActiveBricks = MappingAtlasBricksX * MappingAtlasBricksY; // 4096 active bricks

	static constexpr int32 VisFacesAtlasSize = 1024; // 1024x1024 = 4MB per atlas (Albedo/Normal/Lighting/Emissive)
	static constexpr int32 VisFacePageDim = 8;       // 8x8 = 64 visible faces per page
	static constexpr int32 VisFacePagesPerAxis = VisFacesAtlasSize / VisFacePageDim; // 128
	static constexpr int32 MaxVisFacePages = VisFacePagesPerAxis * VisFacePagesPerAxis; // 16384 pages
	static constexpr int32 PagesPerBrick = 12;       // Baseline 12 pages (768 faces) for medium bricks
	static constexpr int32 MaxPagesPerBrick = 28;    // Up to 28 pages (1792 faces) for ultra-dense architectural bricks (zero extra atlas VRAM)

	static constexpr uint16 InvalidAtlasBias = 0xFFFF;
	static constexpr int32 ScreenProbeTileSize = 16; // 16x16 pixels per Screen Probe (shift >> 4)
	static constexpr int32 ScreenProbeTileShift = 4;
	static constexpr int32 ScreenProbeOctDim = 8;    // 8x8 = 64 directions per Screen Probe

	// Spec 021/022 (Pack 14/15): Per-brick HwVox large-proxy bitmask & tile-culled 64-NPC capsule indirect shadows
	static constexpr int32 MaxLargeProxies = 64;
	static constexpr int32 MaxShadowCapsules = 64;
}

// GPU-aligned structs (match BrickGICommon.ush byte-for-byte)
struct alignas(16) FBrickGITriangleGPU
{
	FVector4f V0_AlbedoR;       // xyz = V0 world pos (cm), w = Albedo.r
	FVector4f V1_AlbedoG;       // xyz = V1 world pos (cm), w = Albedo.g
	FVector4f V2_AlbedoB;       // xyz = V2 world pos (cm), w = Albedo.b
	FVector4f Emissive_Opacity; // xyz = Emissive.rgb, w = Opacity
};
static_assert(sizeof(FBrickGITriangleGPU) == 64, "FBrickGITriangleGPU must be 64 bytes");

struct alignas(16) FBrickGIDispatchBrickGPU
{
	FIntVector3 BrickCoord;     // [0..127, 0..127, 0..31] in current MapBox
	uint32 AtlasBiasPacked;     // BiasX | (BiasY << 16) in [0..63, 0..63]
	uint32 TriStart;
	uint32 TriCount;
	uint32 PageTableStart;      // Offset into PageTableBuffer (PagesPerBrick entries)
	uint32 PageCount;
};
static_assert(sizeof(FBrickGIDispatchBrickGPU) == 32, "FBrickGIDispatchBrickGPU must be 32 bytes");

struct alignas(16) FBrickGILightGPU
{
	FVector4f Position_Radius;    // xyz = world pos (or -dir for directional), w = radius (0 = directional)
	FVector4f Color_Type;         // xyz = linear color * intensity, w = (0:Dir, 1:Point, 2:Spot, 3:Rect) + 4*FalloffExp
	FVector4f Direction_CosOuter; // xyz = forward dir, w = cos(outerCone)
	FVector4f ExtraParams;        // Spot: (cosInner, invCosDiff, 0, 0) | Rect: (halfW, halfH, area/(2*PI), 0)
};
static_assert(sizeof(FBrickGILightGPU) == 64, "FBrickGILightGPU must be 64 bytes");

struct FBrickGIClearBrickGPU
{
	FIntVector3 BrickCoord;
	uint32 AtlasBiasPacked;
};

// Spec 012: Compact 48-byte packed 20xFP16 reprojected neural latent history for active traced probes
struct FBrickGIActiveTraceLatentGPU
{
	FUintVector4 w0;
	FUintVector4 w1;
	FUintVector4 w2;
};
static_assert(sizeof(FBrickGIActiveTraceLatentGPU) == 48, "FBrickGIActiveTraceLatentGPU must be 48 bytes");

struct FBrickGIReprojectParams
{
	bool bNeedsReprojection = false;
	FIntVector3 BrickShift = FIntVector3::ZeroValue;
};

struct FBrickGIMemoryStats
{
	uint64 BrickGroupBitMaskBytes = 0;
	uint64 BrickTextureBytes = 0;
	uint64 BrickBitMaskBytes = 0;
	uint64 BrickVoxelBitMaskBytes = 0;
	uint64 BrickOpacityAtlasBytes = 0;
	uint64 BrickMappingAtlasBytes = 0;
	uint64 BrickPageTableTexBytes = 0;
	uint64 VisFacesAlbedoBytes = 0;
	uint64 VisFacesNormalBytes = 0;
	uint64 VisFacesLightingBytes = 0;
	uint64 VisFacesEmissiveBytes = 0;
	uint64 ScreenProbeAtlasBytes = 0;

	uint64 GetCore9TexturesBytes() const
	{
		return BrickGroupBitMaskBytes + BrickTextureBytes + BrickBitMaskBytes +
			BrickOpacityAtlasBytes + BrickMappingAtlasBytes + BrickPageTableTexBytes +
			VisFacesAlbedoBytes + VisFacesNormalBytes + VisFacesLightingBytes + VisFacesEmissiveBytes;
	}

	uint64 GetVoxelRTOptCoreBytes() const
	{
		return BrickGroupBitMaskBytes + BrickTextureBytes + BrickVoxelBitMaskBytes +
			BrickMappingAtlasBytes + BrickPageTableTexBytes +
			VisFacesAlbedoBytes + VisFacesNormalBytes + VisFacesLightingBytes + VisFacesEmissiveBytes;
	}

	double GetCore9TexturesMB() const { return double(GetCore9TexturesBytes()) / (1024.0 * 1024.0); }
	double GetVoxelRTOptCoreMB() const { return double(GetVoxelRTOptCoreBytes()) / (1024.0 * 1024.0); }
	double GetScreenProbeMB() const { return double(ScreenProbeAtlasBytes) / (1024.0 * 1024.0); }
};

struct FBrickPageReclaimMeta
{
	FIntVector3 GlobalCoord = FIntVector3::ZeroValue;
	uint32 AllocationGen = 0u;
	uint32 AllocatedPages = 0u;
	uint64 ResetGen = 0u;
};

struct FBrickPageReclaimResult
{
	FIntVector3 GlobalCoord = FIntVector3::ZeroValue;
	uint32 AllocationGen = 0u;
	uint32 UsedPages = 0u;
	uint64 ResetGen = 0u;
};

// The HDDA atlas uses a 6+6 bit slot index. A readback is valid only for
// allocations already present when the corresponding scene upload was made.
struct FBrickGIHitFeedback
{
	static constexpr uint32 NumWords = BrickGIConstants::MaxActiveBricks / 32;
	uint64 ResetGen = 0;
	uint64 FrameIndex = 0;
	uint32 MaxAllocationGen = 0;
	uint32 Mirror[NumWords] = {};
	uint32 Diffuse[NumWords] = {};
};

struct FBrickGIFrameUpload
{
	uint64 FrameIndex = 0;
	uint64 ResetGen = 0;
	uint32 HitMaxAllocationGen = 0;
	bool bResetAll = false;
	bool bHwVoxelize = false;
	FVector3f WorldOriginCm = FVector3f::ZeroVector; // Min corner of the 512x512x128m MapBox
	float VoxelSizeCm = 50.0f;                       // 0.5m = 50cm default
	FLinearColor SkyAmbientColor = FLinearColor(0.14f, 0.19f, 0.28f, 1.0f);

	FBrickGIReprojectParams Reprojection;

	TArray<FBrickGIClearBrickGPU> BricksToClear;
	TArray<FBrickGIDispatchBrickGPU> BricksToVoxelize;
	TArray<FBrickPageReclaimMeta> BricksToVoxelizeMeta;
	TArray<FBrickGITriangleGPU> VoxelizerTriangles;
	TArray<uint32> BrickPageTable;                   // Packed page coords (PageX | (PageY << 16))
	TArray<FBrickGIDispatchBrickGPU> BricksToLight;  // Active bricks scheduled for lighting/radiosity
	TArray<FBrickGILightGPU> Lights;

	int32 TotalActiveBricks = 0;
	int32 TotalAllocatedPages = 0;
	int32 PendingCandidateBricks = 0;

	// True once camera, geometry and lights have all been stable long enough that steady-state radiosity has converged.
	bool bSceneStatic = false;
	// True when BricksToLight contains priority relight work (e.g. post-streaming occlusion relight) that must not be skipped by LightingUpdateInterval.
	bool bHasPriorityLighting = false;
	// Countdown frames (>0 right after a step light change) during which Neural Adaptive Budget prioritizes full N8 coverage over N16 upgrades.
	uint32 LightChangeBurstFrames = 0;
	// xyz = changed local lights center (cm), w > 0 = local burst radius (cm), w < 0 = global burst, w == 0 = inactive.
	FVector4f LightChangeBurstSphere = FVector4f::Zero();

	// Spec 019 (Pack 12): Optional Cascade 0 Near High-Res Clipmap (0.5x VoxelSizeCm, 32x32x16 bricks, shares VisFaces pool)
	bool bHasNearCascade = false;
	FVector3f NearWorldOriginCm = FVector3f::ZeroVector;
	float NearVoxelSizeCm = 25.0f;
	FBrickGIReprojectParams NearReprojection;
	TArray<FBrickGIClearBrickGPU> NearBricksToClear;
	TArray<FBrickGIDispatchBrickGPU> NearBricksToVoxelize;
	TArray<uint32> NearBrickPageTable;
	TArray<FBrickGIDispatchBrickGPU> NearBricksToLight;
	int32 TotalActiveNearBricks = 0;

	// Spec 021 (Pack 14): Per-brick 64-bit large-proxy mask (HISM/ISM + Landscape) for HwVoxelize3AxisRaster
	TArray<uint32> LargeProxyPrimIds;
	TArray<uint64> FarBrickBigProxyMasks;
	TArray<uint64> NearBrickBigProxyMasks;

	// Spec 021 (Pack 14): Up to 32 nearby NPC/character capsules (2 x FVector4f each: [P0.xyz, R], [P1.xyz, Opacity]) in World Space (cm)
	TArray<FVector4f> ShadowCapsules;

	// Spec 027 (Pack 20): Unified 2D Terrain Height+Albedo cache for 1-Dispatch GPU-Driven Terrain Voxelizer (refcounted, 0-copy per frame!)
	struct FBrickGITerrainHeightfieldData
	{
		FVector2f WorldMinCm = FVector2f::ZeroVector;
		FVector2f WorldSizeCm = FVector2f::ZeroVector;
		float MinZCm = 0.0f;
		float MaxZCm = 0.0f;
		int32 Dim = 0;
		uint32 Version = 0;
		TArray<float> HeightsZ;      // Dim * Dim world Z in cm (FLT_MAX = hole/no terrain)
		TArray<FColor> AlbedoColors; // Dim * Dim linear/sRGB terrain albedo
	};
	TSharedPtr<const FBrickGITerrainHeightfieldData> TerrainHeightfield;

	// Spec 027 (Pack 20-B): 32x32 XY static primitive spatial grid for O(local_cells) RT primScan (refcounted, 0-copy per frame!)
	struct FBrickGIStaticPrimGridData
	{
		uint32 Version = 0;
		int32 GridDim = 32;
		FVector2D MinXY = FVector2D::ZeroVector;
		FVector2D InvCellXY = FVector2D(1.0, 1.0);
		TArray<uint32> PrimIds;      // Static FPrimitiveComponentId::PrimIDValue list
		TArray<int32>  CellHeads;    // GridDim*GridDim + 1
		TArray<int32>  CellIndices;  // Indices into PrimIds
	};
	TSharedPtr<const FBrickGIStaticPrimGridData> StaticPrimGrid;
	TArray<uint32> MovablePrimIds;

	// Spec 027 (Pack 20-C): Persistent per-HISM/ISM instance data for GPU-Driven Brick-Bounds Culling + DrawIndexedIndirect (0-copy per frame!)
	struct FBrickGIHismGpuData
	{
		uint32 PrimId = 0;
		uint32 Version = 0;
		int32  NumInstances = 0;
		FBox   WorldBounds = FBox(ForceInit);
		FVector4f AlbedoAndFlags = FVector4f(0.45f, 0.48f, 0.42f, 0.0f); // rgb=linear albedo, w=subsurface flag
		const class FStaticMeshRenderData* StaticMeshRenderData = nullptr; // Owned by UStaticMesh, valid while PrimId is in FScene
		TArray<FVector4f> InstanceVec4s; // 5 float4 per instance: Row0, Row1, Row2, Center.xyz, Extent.xyz
	};
	TArray<TSharedPtr<const FBrickGIHismGpuData>> HismGpuEntries;
};

// Console variables exposed to runtime & benchmark commands
extern TAutoConsoleVariable<int32> CVarBrickGIEnable;
extern TAutoConsoleVariable<int32> CVarBrickGIRadiosity;
extern TAutoConsoleVariable<int32> CVarBrickGIQuarterRate;
extern TAutoConsoleVariable<int32> CVarBrickGIDebugView;
extern TAutoConsoleVariable<int32> CVarBrickGIBricksPerFrame;
extern TAutoConsoleVariable<int32> CVarBrickGILightingBricksPerFrame;
extern TAutoConsoleVariable<int32> CVarBrickGIRadiosityRays;
extern TAutoConsoleVariable<float> CVarBrickGIIndirectIntensity;
extern TAutoConsoleVariable<float> CVarBrickGISkyIntensity;
extern TAutoConsoleVariable<float> CVarBrickGIVoxelSizeCm;
extern TAutoConsoleVariable<float> CVarBrickGITemporalAlpha;
extern TAutoConsoleVariable<int32> CVarBrickGIForceReset;
extern TAutoConsoleVariable<int32> CVarBrickGIHDDAOpt;
extern TAutoConsoleVariable<int32> CVarBrickGIL1SH;
extern TAutoConsoleVariable<int32> CVarBrickGIHalfRes;
extern TAutoConsoleVariable<int32> CVarBrickGIOcta;
extern TAutoConsoleVariable<float> CVarBrickGIOctaTemporalAlpha;
extern TAutoConsoleVariable<int32> CVarBrickGIOctaSHConv;
extern TAutoConsoleVariable<int32> CVarBrickGIOctaStochastic;
extern TAutoConsoleVariable<int32> CVarBrickGIAdaptiveProbes;
extern TAutoConsoleVariable<int32> CVarBrickGIHwVoxelize;
extern TAutoConsoleVariable<int32> CVarBrickGIUniformSampling;
extern TAutoConsoleVariable<int32> CVarBrickGIHalfProbeRays;
extern TAutoConsoleVariable<int32> CVarBrickGILightingUpdateInterval;
extern TAutoConsoleVariable<int32> CVarBrickGITileComposite;
extern TAutoConsoleVariable<int32> CVarBrickGICompositeSkyCull;
extern TAutoConsoleVariable<int32> CVarBrickGICompositeFastPath;
extern TAutoConsoleVariable<int32> CVarBrickGIAdaptiveLightingInterval;
extern TAutoConsoleVariable<int32> CVarBrickGIStaticCameraFrames;
extern TAutoConsoleVariable<int32> CVarBrickGIAdaptiveChangeHoldUpdates;
extern TAutoConsoleVariable<int32> CVarBrickGIScreenTrace;
extern TAutoConsoleVariable<int32> CVarBrickGIScreenTraceQuality;
extern TAutoConsoleVariable<int32> CVarBrickGISpecularGI;
extern TAutoConsoleVariable<float> CVarBrickGISpecularIntensity;
extern TAutoConsoleVariable<float> CVarBrickGISpecularMaxRoughness;
extern TAutoConsoleVariable<int32> CVarBrickGIQualityTier;
extern TAutoConsoleVariable<int32> CVarBrickGIPoolPreset;
extern TAutoConsoleVariable<int32> CVarBrickGIGpuTerrainVoxelize;
extern TAutoConsoleVariable<int32> CVarBrickGIRtSpatialGrid;
extern TAutoConsoleVariable<int32> CVarBrickGIGpuHismCull;
extern TAutoConsoleVariable<int32> CVarBrickGIGpuHismMinInstances;
extern TAutoConsoleVariable<int32> CVarBrickGINeuralProbe;
extern TAutoConsoleVariable<int32> CVarBrickGIProbeRayCount;
extern TAutoConsoleVariable<int32> CVarBrickGINeuralKPCN;
extern TAutoConsoleVariable<int32> CVarBrickGINeuralSpecular;
extern TAutoConsoleVariable<float> CVarBrickGINeuralMirrorMaxRoughness;
extern TAutoConsoleVariable<int32> CVarBrickGINeuralGuidedSampling;
extern TAutoConsoleVariable<int32> CVarBrickGIReclaimVisFacePages;
extern TAutoConsoleVariable<float> CVarBrickGISpecularSkyScale;
extern TAutoConsoleVariable<int32> CVarBrickGIMaxSceneLights;
extern TAutoConsoleVariable<int32> CVarBrickGIPerBrickLightCulling;
extern TAutoConsoleVariable<int32> CVarBrickGIStochasticDirectLights;
extern TAutoConsoleVariable<int32> CVarBrickGIShortRangeAO;
extern TAutoConsoleVariable<float> CVarBrickGIShortRangeAORadius;
extern TAutoConsoleVariable<float> CVarBrickGIShortRangeAOIntensity;
extern TAutoConsoleVariable<int32> CVarBrickGIHwVoxDominantAxis;
extern TAutoConsoleVariable<int32> CVarBrickGIFoliageTranslucency;
extern TAutoConsoleVariable<int32> CVarBrickGIComputeComposite;
extern TAutoConsoleVariable<int32> CVarBrickGICompositeTileSplit;
extern TAutoConsoleVariable<int32> CVarBrickGIMiniHZB;
extern TAutoConsoleVariable<int32> CVarBrickGIMirrorTemporalReuse;
extern TAutoConsoleVariable<int32> CVarBrickGIAsyncComputeLighting;
extern TAutoConsoleVariable<int32> CVarBrickGITranslucencyVolumeGI;
extern TAutoConsoleVariable<float> CVarBrickGITranslucencyVolumeExtentCm;
extern TAutoConsoleVariable<int32> CVarBrickGICascadeNear;
extern TAutoConsoleVariable<int32> CVarBrickGILRUEviction;
extern TAutoConsoleVariable<int32> CVarBrickGICascadeNearReserve;
extern TAutoConsoleVariable<int32> CVarBrickGIHwVoxPerBrickFilter;
extern TAutoConsoleVariable<int32> CVarBrickGICapsuleShadows;
extern TAutoConsoleVariable<float> CVarBrickGICapsuleShadowStrength;
extern TAutoConsoleVariable<int32> CVarBrickGIAdaptiveRelight;
extern TAutoConsoleVariable<int32> CVarBrickGICascadeDither;
extern TAutoConsoleVariable<int32> CVarBrickGIStaticRescanInterval;
