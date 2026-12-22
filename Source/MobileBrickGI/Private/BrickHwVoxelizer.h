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
	FRDGBufferRef PersistentHwVoxelAccumBuf = nullptr);
