#pragma once

#include "CoreMinimal.h"
#include "RenderGraphFwd.h"
#include "BrickGITypes.h"

class FScene;
class FViewInfo;

/**
 * Spec 006: Zero-Engine-Modification 3-Axis Hardware Rasterization Voxelizer.
 * Uses UE 5.8 public AddSimpleMeshPass + plugin FMeshMaterialShader + 1D RWBuffer<uint>
 * to evaluate full UE Material Graphs (BaseColor textures, NormalMap, Emissive, Masked
 * AlphaTest, WPO, TwoSided) across X/Y/Z orthographic axes without Geometry Shaders.
 */
/**
 * Spec 027 (Pack 20): Unified 2D Terrain Height+Albedo GPU parameters for 1-Dispatch Compute Voxelization.
 */
struct FBrickGIGpuTerrainParams
{
	FRDGTextureRef HeightTex = nullptr;
	FRDGTextureRef AlbedoTex = nullptr;
	FVector2f WorldMinCm = FVector2f::ZeroVector;
	FVector2f WorldSizeCm = FVector2f::ZeroVector;
	int32 Dim = 0;
};

/**
 * Spec 027 (Pack 20-B): RenderThread persistent cache for O(local_cells) primScan using GT 32x32 static spatial grid.
 */
struct FBrickGIRtSpatialGridCache
{
	uint32 BuiltVersion = 0u;
	int32  BuiltScenePrimCount = -1;
	TArray<int32> GridEntryToSceneIdx;
	TArray<int32> ExtraSceneIndices; // Non-static-mesh primitives (e.g., procedural/brush) not in GT StaticPrimGrid
	TArray<uint32> VisitGen;
	uint32 CurrentGen = 0u;
};

/**
 * Spec 027 (Pack 20-C): Per-HISM/ISM GPU-Driven Brick-Bounds Culling + DrawIndexedIndirect entry.
 */
struct FBrickGIGpuHismEntry
{
	uint32 PrimId = 0u;
	int32  NumInstances = 0;
	FBox   WorldBounds = FBox(ForceInit);
	FVector4f AlbedoAndFlags = FVector4f(0.45f, 0.48f, 0.42f, 0.0f);
	const class FStaticMeshRenderData* StaticMeshRenderData = nullptr;
	FRDGBufferRef InstanceBuffer = nullptr;
};

void AddBrickHwVoxelizationPass(
	FRDGBuilder& GraphBuilder,
	const FScene* Scene,
	const FViewInfo& ViewInfo,
	const TArray<FBrickGIDispatchBrickGPU>& DispatchBricks,
	const FVector3f& WorldOriginCm,
	float VoxelSizeCm,
	FRDGBufferRef TempBrickFacesBuf,
	FRDGBufferRef TempBrickSolidMaskBuf,
	bool bSkipEmptyWrites,
	TArray<FIntVector3>* OutFallbackGlobalBricks = nullptr,
	const TArray<uint32>* LargeProxyPrimIds = nullptr,
	const TArray<uint64>* BrickBigProxyMasks = nullptr,
	uint32 NearBrickStartIndex = UINT32_MAX,
	const FVector3f& NearWorldOriginCm = FVector3f::ZeroVector,
	float NearVoxelSizeCm = 0.0f,
	FRDGBufferRef PersistentHwVoxelAccumBuf = nullptr,
	const FBrickGIGpuTerrainParams* GpuTerrainParams = nullptr,
	const FBrickGIFrameUpload::FBrickGIStaticPrimGridData* RtStaticPrimGrid = nullptr,
	const TArray<uint32>* RtMovablePrimIds = nullptr,
	FBrickGIRtSpatialGridCache* RtSpatialGridCache = nullptr,
	const TArray<FBrickGIGpuHismEntry>* GpuHismEntries = nullptr);
