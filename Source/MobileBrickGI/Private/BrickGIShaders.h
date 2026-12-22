#pragma once

#include "CoreMinimal.h"
#include "GlobalShader.h"
#include "ShaderParameterStruct.h"
#include "ShaderPermutation.h"
#include "RenderGraphUtils.h"
#include "ShaderCompilerCore.h"
#include "DataDrivenShaderPlatformInfo.h"
#include "BrickGITypes.h"
#include "SceneView.h"

inline void ConfigureBrickGIFP16Environment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
{
	if (IsMetalPlatform(Parameters.Platform) ||
		FDataDrivenShaderPlatformInfo::GetSupportsRealTypes(Parameters.Platform) == ERHIFeatureSupport::RuntimeGuaranteed)
	{
		OutEnvironment.CompilerFlags.Add(CFLAG_AllowRealTypes);
	}
	OutEnvironment.FullPrecisionInPS = false;
}

class FBrickVoxelizeTrianglesCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickVoxelizeTrianglesCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickVoxelizeTrianglesCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FBrickGIDispatchBrickGPU>, DispatchBricks)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FBrickGITriangleGPU>, VoxelizerTriangles)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<FTempVoxelFace>, RWTempBrickFaces)
		SHADER_PARAMETER(FVector3f, WorldOriginCm)
		SHADER_PARAMETER(float, VoxelSizeCm)
		SHADER_PARAMETER(uint32, NumDispatchBricks)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickVoxelResolveCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickVoxelResolveCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickVoxelResolveCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWTempVoxelAccum)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<FTempVoxelFace>, RWTempBrickFaces)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<FUintVector2>, RWTempBrickSolidMask)
		SHADER_PARAMETER(uint32, NumDispatchBricks)
		SHADER_PARAMETER(uint32, SkipEmptyWrites)
		SHADER_PARAMETER(uint32, HwVoxDominantAxis)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickFixHolesCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickFixHolesCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickFixHolesCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FBrickGIDispatchBrickGPU>, DispatchBricks)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FTempVoxelFace>, TempBrickFacesIn)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FUintVector2>, TempBrickSolidMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickTexture)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, BrickVoxelBitMask)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<FTempVoxelFace>, RWTempBrickFacesOut)
		SHADER_PARAMETER(uint32, NumDispatchBricks)
		SHADER_PARAMETER(uint32, HasTempSolidMask)
		SHADER_PARAMETER(FUintVector3, GridBricksDim)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickPrepareCompactCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickPrepareCompactCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickPrepareCompactCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FBrickGIDispatchBrickGPU>, DispatchBricks)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint32>, BrickPageTable)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint32>, RWBrickPageCursor)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture3D<uint32>, RWBrickTexture)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint32>, RWBrickPageTableTex)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint32>, RWBrickBitMask)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint2>, RWBrickVoxelBitMask)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWByteAddressBuffer, RWBrickGroupBitMask)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture3D<uint32>, RWNearBrickTexture)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWByteAddressBuffer, RWNearBrickGroupBitMask)
		SHADER_PARAMETER(uint32, NumDispatchBricks)
		SHADER_PARAMETER(uint32, WriteLegacyMasks)
		SHADER_PARAMETER(uint32, GroupShiftXY)
		SHADER_PARAMETER(uint32, NearBrickStartIndex)
		SHADER_PARAMETER(uint32, NearGroupShiftXY)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickVisFaceCompactCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickVisFaceCompactCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickVisFaceCompactCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FBrickGIDispatchBrickGPU>, DispatchBricks)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FTempVoxelFace>, TempBrickFaces)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FUintVector2>, TempBrickSolidMask)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint32>, BrickPageTable)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint32>, RWBrickPageCursor)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture3D<float>, RWBrickOpacityAtlas)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture3D<uint32>, RWBrickMappingAtlas)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint32>, RWBrickVisFacesAlbedo)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint32>, RWBrickVisFacesNormal)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWBrickVisFacesLighting)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint2>, RWBrickVoxelBitMask)
		SHADER_PARAMETER(uint32, NumDispatchBricks)
		SHADER_PARAMETER(uint32, WriteLegacyMasks)
		SHADER_PARAMETER(uint32, HasTempSolidMask)
		SHADER_PARAMETER(uint32, FuseFixHoles)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickBuildBitMasksCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickBuildBitMasksCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickBuildBitMasksCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FBrickGIDispatchBrickGPU>, DispatchBricks)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FTempVoxelFace>, TempBrickFaces)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint32>, RWBrickBitMask)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint2>, RWBrickVoxelBitMask)
		SHADER_PARAMETER(uint32, NumDispatchBricks)
		SHADER_PARAMETER(uint32, WriteLegacyMasks)
		SHADER_PARAMETER(uint32, GroupShiftXY)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickClearCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickClearCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickClearCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FBrickGIClearBrickGPU>, ClearBricks)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture3D<uint32>, RWBrickTexture)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint32>, RWBrickBitMask)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint2>, RWBrickVoxelBitMask)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWByteAddressBuffer, RWBrickGroupBitMask)
		SHADER_PARAMETER(uint32, NumClearBricks)
		SHADER_PARAMETER(uint32, WriteLegacyMasks)
		SHADER_PARAMETER(uint32, GroupShiftXY)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickReprojectTextureCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickReprojectTextureCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickReprojectTextureCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, SrcBrickTexture)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture3D<uint32>, DstBrickTexture)
		SHADER_PARAMETER(FIntVector3, BrickShift)
		SHADER_PARAMETER(FUintVector3, GridBricksDim)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickReprojectGroupMaskCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickReprojectGroupMaskCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickReprojectGroupMaskCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(ByteAddressBuffer, SrcBrickGroupBitMask)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWByteAddressBuffer, DstBrickGroupBitMask)
		SHADER_PARAMETER(FIntVector3, BrickShift)
		SHADER_PARAMETER(FUintVector3, GridGroupsDim)
		SHADER_PARAMETER(uint32, GroupShiftXY)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickCompactLightingFacesCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickCompactLightingFacesCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickCompactLightingFacesCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FBrickGIDispatchBrickGPU>, LightingBricks)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickMappingAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickPageTableTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, BrickVoxelBitMask)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<FLightingFaceItem>, RWLightingFaces)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWLightingFaceCounter)
		SHADER_PARAMETER(uint32, NumLightingBricks)
		SHADER_PARAMETER(uint32, MaxLightingFaces)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickBuildIndirectArgsCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickBuildIndirectArgsCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickBuildIndirectArgsCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWLightingFaceCounter)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWIndirectDispatchArgs)
		SHADER_PARAMETER(uint32, MaxLightingFaces)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickDirectLightingCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickDirectLightingCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickDirectLightingCS, FGlobalShader);

	class FUseVoxelRTHDDADim : SHADER_PERMUTATION_BOOL("BRICKGI_VOXELRT_HDDA");
	class FDirectWriteAtlasDim : SHADER_PERMUTATION_BOOL("BRICKGI_DIRECT_WRITE_ATLAS");
	using FPermutationDomain = TShaderPermutationDomain<FUseVoxelRTHDDADim, FDirectWriteAtlasDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		RDG_BUFFER_ACCESS(IndirectArgs, ERHIAccess::IndirectArgs)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FLightingFaceItem>, LightingFacesSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint32>, LightingFaceCounterSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FBrickGILightGPU>, SceneLights)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FUintVector2>, LightingBrickLightMasks)
		SHADER_PARAMETER_RDG_BUFFER_SRV(ByteAddressBuffer, BrickGroupBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickTexture)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, BrickVoxelBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<float>, BrickOpacityAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickMappingAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickPageTableTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickVisFacesAlbedo)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickVisFacesNormal)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, SceneColorTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferBTex)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<FUintVector2>, RWLightingDirectOut)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWBrickVisFacesLightingOut)
		SHADER_PARAMETER(FMatrix44f, WorldToClip)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(float, PreExposure)
		SHADER_PARAMETER(uint32, HasSceneColorDirect)
		SHADER_PARAMETER(uint32, HasGBufferB)
		SHADER_PARAMETER(FVector3f, WorldOriginCm)
		SHADER_PARAMETER(float, VoxelSizeCm)
		SHADER_PARAMETER(uint32, NumLightingBricks)
		SHADER_PARAMETER(uint32, MaxLightingFaces)
		SHADER_PARAMETER(uint32, NumLights)
		SHADER_PARAMETER(uint32, UsePerBrickLightMask)
		SHADER_PARAMETER(uint32, StochasticDirectLights)
		SHADER_PARAMETER(uint32, EnableFoliageTranslucency)
		SHADER_PARAMETER(uint32, FrameIndex)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

class FBrickRadiosityCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickRadiosityCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickRadiosityCS, FGlobalShader);

	class FUseVoxelRTHDDADim : SHADER_PERMUTATION_BOOL("BRICKGI_VOXELRT_HDDA");
	class FUse8RaysDim : SHADER_PERMUTATION_BOOL("BRICKGI_RADIOSITY_8_RAYS");
	using FPermutationDomain = TShaderPermutationDomain<FUseVoxelRTHDDADim, FUse8RaysDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		RDG_BUFFER_ACCESS(IndirectArgs, ERHIAccess::IndirectArgs)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FLightingFaceItem>, LightingFacesSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint32>, LightingFaceCounterSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(ByteAddressBuffer, BrickGroupBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickTexture)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, BrickVoxelBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<float>, BrickOpacityAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickMappingAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickPageTableTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickVisFacesAlbedo)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickVisFacesNormal)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FUintVector2>, LightingDirectSRV)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, BrickVisFacesLightingPrev)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<FUintVector2>, RWLightingStagingOut)
		SHADER_PARAMETER(FVector3f, WorldOriginCm)
		SHADER_PARAMETER(float, VoxelSizeCm)
		SHADER_PARAMETER(FVector3f, SkyAmbientColor)
		SHADER_PARAMETER(float, SkyIntensity)
		// Lumen-style sky lighting: the SkyLight cubemap sampled per ray direction x View.SkyLightColor (color x intensity).
		// The cubemap is bound directly because the Renderer module's reflection uniform buffer helpers are not exported.
		SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
		SHADER_PARAMETER_RDG_TEXTURE(TextureCube, SkyLightCubemap)
		SHADER_PARAMETER_SAMPLER(SamplerState, SkyLightCubemapSampler)
		SHADER_PARAMETER(float, SkyLightCubemapMip)
		SHADER_PARAMETER(uint32, SkyLightCubemapValid)
		SHADER_PARAMETER(uint32, MaxLightingFaces)
		SHADER_PARAMETER(uint32, NumRadiosityRays)
		SHADER_PARAMETER(uint32, EnableRadiosity)
		SHADER_PARAMETER(uint32, FrameIndex)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

class FBrickUnifiedLightingCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickUnifiedLightingCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickUnifiedLightingCS, FGlobalShader);

	class FUseVoxelRTHDDADim : SHADER_PERMUTATION_BOOL("BRICKGI_VOXELRT_HDDA");
	class FUse8RaysDim : SHADER_PERMUTATION_BOOL("BRICKGI_RADIOSITY_8_RAYS");
	using FPermutationDomain = TShaderPermutationDomain<FUseVoxelRTHDDADim, FUse8RaysDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		RDG_BUFFER_ACCESS(IndirectArgs, ERHIAccess::IndirectArgs)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FLightingFaceItem>, LightingFacesSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint32>, LightingFaceCounterSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FBrickGILightGPU>, SceneLights)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FUintVector2>, LightingBrickLightMasks)
		SHADER_PARAMETER_RDG_BUFFER_SRV(ByteAddressBuffer, BrickGroupBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickTexture)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, BrickVoxelBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<float>, BrickOpacityAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickMappingAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickPageTableTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickVisFacesAlbedo)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickVisFacesNormal)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, BrickVisFacesLightingPrev)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, SceneColorTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferBTex)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<FUintVector2>, RWLightingStagingOut)
		SHADER_PARAMETER(FMatrix44f, WorldToClip)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(float, PreExposure)
		SHADER_PARAMETER(uint32, HasSceneColorDirect)
		SHADER_PARAMETER(uint32, HasGBufferB)
		SHADER_PARAMETER(FVector3f, WorldOriginCm)
		SHADER_PARAMETER(float, VoxelSizeCm)
		SHADER_PARAMETER(FVector3f, FaceWorldOriginCm)
		SHADER_PARAMETER(float, FaceVoxelSizeCm)
		SHADER_PARAMETER(FVector3f, NearFaceWorldOriginCm)
		SHADER_PARAMETER(float, NearFaceVoxelSizeCm)
		SHADER_PARAMETER(uint32, NearBrickStartIndex)
		SHADER_PARAMETER(FVector3f, SkyAmbientColor)
		SHADER_PARAMETER(float, SkyIntensity)
		SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
		SHADER_PARAMETER_RDG_TEXTURE(TextureCube, SkyLightCubemap)
		SHADER_PARAMETER_SAMPLER(SamplerState, SkyLightCubemapSampler)
		SHADER_PARAMETER(float, SkyLightCubemapMip)
		SHADER_PARAMETER(uint32, SkyLightCubemapValid)
		SHADER_PARAMETER(uint32, NumLightingBricks)
		SHADER_PARAMETER(uint32, MaxLightingFaces)
		SHADER_PARAMETER(uint32, NumLights)
		SHADER_PARAMETER(uint32, UsePerBrickLightMask)
		SHADER_PARAMETER(uint32, StochasticDirectLights)
		SHADER_PARAMETER(uint32, EnableFoliageTranslucency)
		SHADER_PARAMETER(uint32, NumRadiosityRays)
		SHADER_PARAMETER(uint32, EnableRadiosity)
		SHADER_PARAMETER(uint32, FrameIndex)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

class FBrickRadiosityScatterCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickRadiosityScatterCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickRadiosityScatterCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		RDG_BUFFER_ACCESS(IndirectArgs, ERHIAccess::IndirectArgs)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FLightingFaceItem>, LightingFacesSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint32>, LightingFaceCounterSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FUintVector2>, LightingStagingSRV)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWBrickVisFacesLightingOut)
		SHADER_PARAMETER(uint32, MaxLightingFaces)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FGenerateScreenProbesCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FGenerateScreenProbesCS);
	SHADER_USE_PARAMETER_STRUCT(FGenerateScreenProbesCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferATex)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint2>, RWProbeGeo)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint32>, RWProbeState)
		SHADER_PARAMETER(FMatrix44f, ClipToWorld)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(uint32, NormalDecodeMode)
		SHADER_PARAMETER(uint32, FrameIndex)
		SHADER_PARAMETER(uint32, QuarterRate)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

// Spec 005: Lumen-inspired Mobile Adaptive Screen Probes (1D Buffer atomics -> 100% ES3_1 / Vulkan / SM6 safe)
class FAdaptiveProbeMarkCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FAdaptiveProbeMarkCS);
	SHADER_USE_PARAMETER_STRUCT(FAdaptiveProbeMarkCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferATex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoTex)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>, RWAdaptiveMarkMask)
		SHADER_PARAMETER(FMatrix44f, ClipToWorld)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(uint32, NormalDecodeMode)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FAdaptiveProbeSpawnCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FAdaptiveProbeSpawnCS);
	SHADER_USE_PARAMETER_STRUCT(FAdaptiveProbeSpawnCS, FGlobalShader);

	// 6 UAVs total (safely <= 8 ES3_1 UAV limit); 1 thread per uniform tile -> register dedup + single global atomic!
	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferATex)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>, AdaptiveMarkMaskSRV)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint2>, RWProbeGeo)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint32>, RWProbeState)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>, RWAdaptiveProbeCount)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>, RWAdaptiveProbeScreenPos)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>, RWTileAdaptiveHeader)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>, RWTileAdaptiveIndices)
		SHADER_PARAMETER(FMatrix44f, ClipToWorld)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(uint32, MaxAdaptiveProbes)
		SHADER_PARAMETER(uint32, NormalDecodeMode)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickGISetupAdaptiveProbeIndirectArgsCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickGISetupAdaptiveProbeIndirectArgsCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickGISetupAdaptiveProbeIndirectArgsCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>, AdaptiveProbeCountSRV)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>, RWProbeIndirectArgs)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(uint32, MaxAdaptiveProbes)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FGenerateAndReprojectScreenProbesCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FGenerateAndReprojectScreenProbesCS);
	SHADER_USE_PARAMETER_STRUCT(FGenerateAndReprojectScreenProbesCS, FGlobalShader);

	class FUseL1SHDim : SHADER_PERMUTATION_BOOL("BRICKGI_L1_SH");
	class FNormalDecodeModeDim : SHADER_PERMUTATION_INT("BRICKGI_NORMAL_DECODE_MODE", 3);
	using FPermutationDomain = TShaderPermutationDomain<FUseL1SHDim, FNormalDecodeModeDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferATex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, PrevProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, PrevProbeIrradianceTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, PrevProbeSH_YTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float2>, PrevProbeSH_ChromaTex)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint2>, RWProbeGeo)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWProbeIrradiance)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeSH_Y)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float2>, RWProbeSH_Chroma)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<FUintVector4>, RWActiveTraceItems)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWActiveTraceCounter)
		SHADER_PARAMETER(FMatrix44f, ClipToCamRelWorld)
		SHADER_PARAMETER(FMatrix44f, ClipToPrevClip)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, PixelToNDCScaleBias)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(FVector3f, PrevCameraWorldPosCm)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(uint32, NormalDecodeMode)
		SHADER_PARAMETER(uint32, FrameIndex)
		SHADER_PARAMETER(uint32, QuarterRate)
		SHADER_PARAMETER(uint32, MaxActiveTraceProbes)
		SHADER_PARAMETER(uint32, UseDirectTraceIndirect)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

class FReprojectScreenProbesCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FReprojectScreenProbesCS);
	SHADER_USE_PARAMETER_STRUCT(FReprojectScreenProbesCS, FGlobalShader);

	class FUseL1SHDim : SHADER_PERMUTATION_BOOL("BRICKGI_L1_SH");
	using FPermutationDomain = TShaderPermutationDomain<FUseL1SHDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		RDG_BUFFER_ACCESS(IndirectArgs, ERHIAccess::IndirectArgs)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, ProbeStateTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, PrevProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, PrevProbeIrradianceTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, PrevProbeSH_YTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float2>, PrevProbeSH_ChromaTex)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>, AdaptiveProbeCountSRV)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint32>, RWProbeState)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWProbeIrradiance)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeSH_Y)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float2>, RWProbeSH_Chroma)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<FUintVector4>, RWActiveTraceItems)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWActiveTraceCounter)
		SHADER_PARAMETER(FMatrix44f, WorldToPrevClip)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(FVector3f, PrevCameraWorldPosCm)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(FIntPoint, ProbeAtlasGridSize)
		SHADER_PARAMETER(uint32, MaxAdaptiveProbes)
		SHADER_PARAMETER(uint32, UseCompactTraceList)
		SHADER_PARAMETER(uint32, MaxActiveTraceProbes)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

class FBrickGISetupTraceIndirectArgsCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickGISetupTraceIndirectArgsCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickGISetupTraceIndirectArgsCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint32>, ActiveTraceCounterSRV)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWTraceIndirectArgs)
		SHADER_PARAMETER(uint32, MaxActiveTraceProbes)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FTraceScreenProbesHDDACS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FTraceScreenProbesHDDACS);
	SHADER_USE_PARAMETER_STRUCT(FTraceScreenProbesHDDACS, FGlobalShader);

	class FUseVoxelRTHDDADim : SHADER_PERMUTATION_BOOL("BRICKGI_VOXELRT_HDDA");
	class FUseL1SHDim : SHADER_PERMUTATION_BOOL("BRICKGI_L1_SH");
	class FUseOctaDim : SHADER_PERMUTATION_BOOL("BRICKGI_OCTA");
	class FUseOctaSHConvDim : SHADER_PERMUTATION_BOOL("BRICKGI_OCTA_SH_CONV");
	class FUseUniformDim : SHADER_PERMUTATION_BOOL("BRICKGI_UNIFORM");
	class FUseHalfRaysDim : SHADER_PERMUTATION_BOOL("BRICKGI_HALF_RAYS");
	class FUseTraceFastPathDim : SHADER_PERMUTATION_BOOL("BRICKGI_TRACE_FAST_PATH");
	using FPermutationDomain = TShaderPermutationDomain<FUseVoxelRTHDDADim, FUseL1SHDim, FUseOctaDim, FUseOctaSHConvDim, FUseUniformDim, FUseHalfRaysDim, FUseTraceFastPathDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		RDG_BUFFER_ACCESS(IndirectArgs, ERHIAccess::IndirectArgs)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, ProbeStateTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, ProbeIrradianceReprojTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, OctaReprojTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ProbeSHReproj_YTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float2>, ProbeSHReproj_ChromaTex)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>, AdaptiveProbeCountSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FUintVector4>, ActiveTraceItemsSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint32>, ActiveTraceCounterSRV)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, SceneColorTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferCTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, PrevIndirectHistoryTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, PrevIndirectHistoryDepthTex)
		SHADER_PARAMETER_RDG_BUFFER_SRV(ByteAddressBuffer, BrickGroupBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickTexture)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, BrickVoxelBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<float>, BrickOpacityAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickMappingAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickPageTableTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, BrickVisFacesLighting)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWProbeRadianceAtlas)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWProbeIrradiance)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWOctaTemporal)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeSH_Y)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float2>, RWProbeSH_Chroma)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(FIntPoint, ProbeAtlasGridSize)
		SHADER_PARAMETER(uint32, MaxAdaptiveProbes)
		SHADER_PARAMETER(FMatrix44f, WorldToClip)
		SHADER_PARAMETER(FMatrix44f, WorldToPrevClip)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(FIntPoint, GIMapSize)
		SHADER_PARAMETER(uint32, HalfResShift)
		SHADER_PARAMETER(uint32, HasGBufferC)
		SHADER_PARAMETER(uint32, HasScreenTrace)
		SHADER_PARAMETER(uint32, ScreenTraceQuality)
		SHADER_PARAMETER(uint32, UseCompactTraceList)
		SHADER_PARAMETER(uint32, MaxActiveTraceProbes)
		SHADER_PARAMETER(float, PreExposure)
		SHADER_PARAMETER(FVector3f, WorldOriginCm)
		SHADER_PARAMETER(float, VoxelSizeCm)
		SHADER_PARAMETER(FVector3f, SkyAmbientColor)
		SHADER_PARAMETER(float, SkyIntensity)
		// Lumen-style sky lighting: the SkyLight cubemap sampled per ray direction x View.SkyLightColor (color x intensity).
		// The cubemap is bound directly because the Renderer module's reflection uniform buffer helpers are not exported.
		SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
		SHADER_PARAMETER_RDG_TEXTURE(TextureCube, SkyLightCubemap)
		SHADER_PARAMETER_SAMPLER(SamplerState, SkyLightCubemapSampler)
		SHADER_PARAMETER(float, SkyLightCubemapMip)
		SHADER_PARAMETER(uint32, SkyLightCubemapValid)
		SHADER_PARAMETER(uint32, FrameIndex)
		SHADER_PARAMETER(uint32, DebugViewMode)
		SHADER_PARAMETER(float, OctaTemporalAlpha)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		FPermutationDomain Perm(Parameters.PermutationId);
		const bool bVoxelRT  = Perm.Get<FUseVoxelRTHDDADim>();
		const bool bL1SH     = Perm.Get<FUseL1SHDim>();
		const bool bOcta     = Perm.Get<FUseOctaDim>();
		const bool bOctaSHConv = Perm.Get<FUseOctaSHConvDim>();
		const bool bUniform  = Perm.Get<FUseUniformDim>();
		const bool bHalfRays = Perm.Get<FUseHalfRaysDim>();
		const bool bFastPath = Perm.Get<FUseTraceFastPathDim>();
		if (bL1SH && bOcta) return false;
		if (bOctaSHConv && !bOcta) return false;
		if (bUniform && (bL1SH || bOcta)) return false;
		if (bHalfRays && (bOcta || bUniform)) return false;
		if (bFastPath && (!bVoxelRT || bOcta || bUniform)) return false;
		return true;
	}
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
		// Only enable WaveOperations on shader platforms with RuntimeGuaranteed 32/64-wide SIMD wave ops.
		// On METAL_ES3_1_IOS (Metal < 2.3), SPIRV-Cross lowers Wave* to 4-lane quadgroup ops, so use 1-barrier LDS!
		if (FDataDrivenShaderPlatformInfo::GetSupportsWaveOperations(Parameters.Platform) == ERHIFeatureSupport::RuntimeGuaranteed)
		{
			OutEnvironment.CompilerFlags.Add(CFLAG_WaveOperations);
			OutEnvironment.SetDefine(TEXT("BRICKGI_USE_WAVE_REDUCE"), 1);
		}
	}
};

// Spec 004: world-space octahedral irradiance (6x6 + 1px border = 8x8 per probe) history reprojection.
class FOctaReprojectCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FOctaReprojectCS);
	SHADER_USE_PARAMETER_STRUCT(FOctaReprojectCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		RDG_BUFFER_ACCESS(IndirectArgs, ERHIAccess::IndirectArgs)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, PrevProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, PrevOctaTex)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>, AdaptiveProbeCountSRV)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWOctaReproj)
		SHADER_PARAMETER(FMatrix44f, WorldToPrevClip)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(FVector3f, PrevCameraWorldPosCm)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(FIntPoint, ProbeAtlasGridSize)
		SHADER_PARAMETER(uint32, MaxAdaptiveProbes)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

// Spec 004: pure spatial 3x3 bilateral filter on world-space Irradiance Octahedron (never fed back to history!).
class FOctaFilterCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FOctaFilterCS);
	SHADER_USE_PARAMETER_STRUCT(FOctaFilterCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		RDG_BUFFER_ACCESS(IndirectArgs, ERHIAccess::IndirectArgs)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, OctaTemporalTex)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>, AdaptiveProbeCountSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>, AdaptiveProbeScreenPosSRV)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWOctaFiltered)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(FIntPoint, ProbeAtlasGridSize)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(uint32, MaxAdaptiveProbes)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FFilterScreenProbesCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FFilterScreenProbesCS);
	SHADER_USE_PARAMETER_STRUCT(FFilterScreenProbesCS, FGlobalShader);

	class FUseL1SHDim : SHADER_PERMUTATION_BOOL("BRICKGI_L1_SH");
	using FPermutationDomain = TShaderPermutationDomain<FUseL1SHDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		RDG_BUFFER_ACCESS(IndirectArgs, ERHIAccess::IndirectArgs)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, ProbeIrradianceTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ProbeSH_YTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float2>, ProbeSH_ChromaTex)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>, AdaptiveProbeCountSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>, AdaptiveProbeScreenPosSRV)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWProbeIrradianceFiltered)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeSHFiltered_Y)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float2>, RWProbeSHFiltered_Chroma)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(FIntPoint, ProbeAtlasGridSize)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(uint32, MaxAdaptiveProbes)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

class FBuildScreenProbeMipmapCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBuildScreenProbeMipmapCS);
	SHADER_USE_PARAMETER_STRUCT(FBuildScreenProbeMipmapCS, FGlobalShader);

	class FUseL1SHDim : SHADER_PERMUTATION_BOOL("BRICKGI_L1_SH");
	using FPermutationDomain = TShaderPermutationDomain<FUseL1SHDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, ProbeIrradianceTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ProbeSH_YTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float2>, ProbeSH_ChromaTex)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWProbeIrradianceMip)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint2>, RWProbeGeoMip)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeSHMip_Y)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float2>, RWProbeSHMip_Chroma)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

class FFilterAndMipmapScreenProbesCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FFilterAndMipmapScreenProbesCS);
	SHADER_USE_PARAMETER_STRUCT(FFilterAndMipmapScreenProbesCS, FGlobalShader);

	class FUseL1SHDim : SHADER_PERMUTATION_BOOL("BRICKGI_L1_SH");
	using FPermutationDomain = TShaderPermutationDomain<FUseL1SHDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, ProbeIrradianceTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ProbeSH_YTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float2>, ProbeSH_ChromaTex)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWProbeIrradianceFiltered)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeSHFiltered_Y)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float2>, RWProbeSHFiltered_Chroma)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWProbeIrradianceMip)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint2>, RWProbeGeoMip)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeSHMip_Y)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float2>, RWProbeSHMip_Chroma)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWTraceIndirectArgs)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

class FIntegrateScreenProbesCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FIntegrateScreenProbesCS);
	SHADER_USE_PARAMETER_STRUCT(FIntegrateScreenProbesCS, FGlobalShader);

	class FUseL1SHDim : SHADER_PERMUTATION_BOOL("BRICKGI_L1_SH");
	class FUseOctaDim : SHADER_PERMUTATION_BOOL("BRICKGI_OCTA");
	class FUseOctaStochasticDim : SHADER_PERMUTATION_BOOL("BRICKGI_OCTA_STOCHASTIC");
	class FUseAdaptiveProbesDim : SHADER_PERMUTATION_BOOL("BRICKGI_ADAPTIVE_PROBES");
	class FUseDebugViewDim : SHADER_PERMUTATION_BOOL("BRICKGI_DEBUG_VIEW");
	class FNormalDecodeModeDim : SHADER_PERMUTATION_INT("BRICKGI_NORMAL_DECODE_MODE", 3);
	class FUseShortRangeAODim : SHADER_PERMUTATION_BOOL("BRICKGI_SHORT_RANGE_AO");
	using FPermutationDomain = TShaderPermutationDomain<FUseL1SHDim, FUseOctaDim, FUseOctaStochasticDim, FUseAdaptiveProbesDim, FUseDebugViewDim, FNormalDecodeModeDim, FUseShortRangeAODim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferATex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, ProbeIrradianceTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, OctaFilteredTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, ProbeIrradianceMipTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoMipTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ProbeSH_YTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float2>, ProbeSH_ChromaTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ProbeSHMip_YTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float2>, ProbeSHMip_ChromaTex)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>, TileAdaptiveHeaderSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>, TileAdaptiveIndicesSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint>, AdaptiveProbeScreenPosSRV)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickTexture)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickMappingAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickPageTableTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, BrickVisFacesLighting)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickVisFacesNormal)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, PrevIndirectHistoryTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, PrevIndirectHistoryDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferCTex)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWIndirectHistoryOut)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float>, RWIndirectHistoryDepthOut)
		SHADER_PARAMETER(FMatrix44f, ClipToCamRelWorld)
		SHADER_PARAMETER(FMatrix44f, ClipToPrevClip)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, PixelToNDCScaleBias)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(FIntPoint, ProbeAtlasGridSize)
		SHADER_PARAMETER(FIntPoint, GIMapSize)
		SHADER_PARAMETER(FVector2f, InvGIMapSize)
		SHADER_PARAMETER(uint32, HalfResShift)
		SHADER_PARAMETER(FVector3f, WorldOriginCm)
		SHADER_PARAMETER(float, VoxelSizeCm)
		SHADER_PARAMETER(FVector3f, SkyAmbientColor)
		SHADER_PARAMETER(float, SkyIntensity)
		// Lumen-style sky lighting: the SkyLight cubemap sampled per ray direction x View.SkyLightColor (color x intensity).
		// The cubemap is bound directly because the Renderer module's reflection uniform buffer helpers are not exported.
		SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
		SHADER_PARAMETER_RDG_TEXTURE(TextureCube, SkyLightCubemap)
		SHADER_PARAMETER_SAMPLER(SamplerState, SkyLightCubemapSampler)
		SHADER_PARAMETER(float, SkyLightCubemapMip)
		SHADER_PARAMETER(uint32, SkyLightCubemapValid)
		SHADER_PARAMETER(uint32, NormalDecodeMode)
		SHADER_PARAMETER(uint32, HasGBufferC)
		SHADER_PARAMETER(uint32, DebugViewMode)
		SHADER_PARAMETER(uint32, FrameIndex)
		SHADER_PARAMETER(float, IndirectIntensity)
		SHADER_PARAMETER(float, TemporalAlpha)
		SHADER_PARAMETER(float, ShortRangeAORadius)
		SHADER_PARAMETER(float, ShortRangeAOIntensity)
		SHADER_PARAMETER_SAMPLER(SamplerState, LinearClampSampler)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		FPermutationDomain Perm(Parameters.PermutationId);
		const bool bL1SH = Perm.Get<FUseL1SHDim>();
		const bool bOcta = Perm.Get<FUseOctaDim>();
		const bool bOctaStoch = Perm.Get<FUseOctaStochasticDim>();
		const bool bDebugView = Perm.Get<FUseDebugViewDim>();
		const int32 NormMode = Perm.Get<FNormalDecodeModeDim>();
		const bool bShortRangeAO = Perm.Get<FUseShortRangeAODim>();
		if (bL1SH && bOcta) return false;
		if (bOctaStoch && !bOcta) return false;
		if (bDebugView && NormMode != 0) return false;
		if (bShortRangeAO && (bDebugView || bOcta)) return false;
		return true;
	}
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

// Spec 011 (on-demand): Half-Res Dynamic Rough/Glossy Specular GI (GGX ScreenTrace + VoxelRT HDDA + Temporal Denoise)
class FTraceBrickGISpecularCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FTraceBrickGISpecularCS);
	SHADER_USE_PARAMETER_STRUCT(FTraceBrickGISpecularCS, FGlobalShader);

	class FUseVoxelRTHDDADim : SHADER_PERMUTATION_BOOL("BRICKGI_VOXELRT_HDDA");
	using FPermutationDomain = TShaderPermutationDomain<FUseVoxelRTHDDADim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, SceneColorTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferATex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferBTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferCTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, PrevIndirectHistoryTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, PrevSpecularHistoryTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, PrevIndirectHistoryDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, HalfResLinearDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, MiniHZBMip1Tex)
		SHADER_PARAMETER_RDG_BUFFER_SRV(ByteAddressBuffer, BrickGroupBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickTexture)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, BrickVoxelBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<float>, BrickOpacityAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickMappingAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickPageTableTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, BrickVisFacesLighting)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWSpecularHistoryOut)
		SHADER_PARAMETER_SAMPLER(SamplerState, LinearClampSampler)
		SHADER_PARAMETER(FMatrix44f, ClipToWorld)
		SHADER_PARAMETER(FMatrix44f, WorldToClip)
		SHADER_PARAMETER(FMatrix44f, WorldToPrevClip)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(FIntPoint, GIMapSize)
		SHADER_PARAMETER(FIntPoint, MiniHZBMip1Size)
		SHADER_PARAMETER(uint32, HalfResShift)
		SHADER_PARAMETER(uint32, NormalDecodeMode)
		SHADER_PARAMETER(uint32, HasGBufferB)
		SHADER_PARAMETER(uint32, HasGBufferC)
		SHADER_PARAMETER(uint32, HasScreenTrace)
		SHADER_PARAMETER(uint32, ScreenTraceQuality)
		SHADER_PARAMETER(uint32, HasMiniHZB)
		SHADER_PARAMETER(uint32, UseVirtualReprojection)
		SHADER_PARAMETER(uint32, FrameIndex)
		SHADER_PARAMETER(float, PreExposure)
		SHADER_PARAMETER(float, SpecularMaxRoughness)
		SHADER_PARAMETER(float, TemporalAlpha)
		SHADER_PARAMETER(FVector3f, WorldOriginCm)
		SHADER_PARAMETER(float, VoxelSizeCm)
		SHADER_PARAMETER(FVector3f, SkyAmbientColor)
		SHADER_PARAMETER(float, SkyIntensity)
		SHADER_PARAMETER(float, SpecularSkyScale)
		SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
		SHADER_PARAMETER_RDG_TEXTURE(TextureCube, SkyLightCubemap)
		SHADER_PARAMETER_SAMPLER(SamplerState, SkyLightCubemapSampler)
		SHADER_PARAMETER(float, SkyLightCubemapMip)
		SHADER_PARAMETER(uint32, SkyLightCubemapValid)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

class FBrickGICompositeVS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickGICompositeVS);
	SHADER_USE_PARAMETER_STRUCT(FBrickGICompositeVS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickGICompositePS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickGICompositePS);
	SHADER_USE_PARAMETER_STRUCT(FBrickGICompositePS, FGlobalShader);

	class FUseHalfResDim : SHADER_PERMUTATION_BOOL("BRICKGI_HALF_RES");
	class FUseFastPathDim : SHADER_PERMUTATION_BOOL("BRICKGI_COMPOSITE_FAST_PATH");
	class FUseSpecularGIDim : SHADER_PERMUTATION_BOOL("BRICKGI_SPECULAR_GI");
	class FUseDebugViewDim : SHADER_PERMUTATION_BOOL("BRICKGI_DEBUG_VIEW");
	using FPermutationDomain = TShaderPermutationDomain<FUseHalfResDim, FUseFastPathDim, FUseSpecularGIDim, FUseDebugViewDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, SceneColorTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferATex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferBTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferCTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, SpecularHistoryTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, ProbeRadianceAtlasTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, PrevIndirectHistoryTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, PrevIndirectHistoryDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<float3>, TranslucencyVolumeTex)
		SHADER_PARAMETER_SAMPLER(SamplerState, LinearClampSampler)
		SHADER_PARAMETER(FMatrix44f, ClipToWorld)
		SHADER_PARAMETER(FMatrix44f, ClipToCamRelWorld)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, PixelToNDCScaleBias)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(FVector3f, TranslucencyVolumeMinCm)
		SHADER_PARAMETER(FVector3f, TranslucencyVolumeInvSizeCm)
		SHADER_PARAMETER(uint32, HasTranslucencyVolume)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(FIntPoint, GIMapSize)
		SHADER_PARAMETER(FVector2f, InvGIMapSize)
		SHADER_PARAMETER(uint32, NormalDecodeMode)
		SHADER_PARAMETER(uint32, HasCompactMobileGBuffer)
		SHADER_PARAMETER(uint32, HasGBufferB)
		SHADER_PARAMETER(uint32, HasGBufferC)
		SHADER_PARAMETER(uint32, DebugViewMode)
		SHADER_PARAMETER(float, PreExposure)
		SHADER_PARAMETER(float, PreExposureOverPi)
		SHADER_PARAMETER(float, SpecularIntensity)
		SHADER_PARAMETER(float, SpecularMaxRoughness)
		RENDER_TARGET_BINDING_SLOTS()
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		FPermutationDomain Perm(Parameters.PermutationId);
		if (Perm.Get<FUseFastPathDim>() && !Perm.Get<FUseHalfResDim>()) return false;
		if (Perm.Get<FUseSpecularGIDim>() && Perm.Get<FUseDebugViewDim>()) return false;
		return true;
	}
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

// ============================================================================
// Spec 012: Probe-Space Micro-KPCN Denoiser & Neural Directional Latent Probes
// ============================================================================

class FGenerateAndReprojectNeuralProbesCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FGenerateAndReprojectNeuralProbesCS);
	SHADER_USE_PARAMETER_STRUCT(FGenerateAndReprojectNeuralProbesCS, FGlobalShader);

	class FNormalDecodeModeDim : SHADER_PERMUTATION_INT("BRICKGI_NORMAL_DECODE_MODE", 3);
	class FAdaptiveBudgetDim : SHADER_PERMUTATION_BOOL("BRICKGI_NEURAL_ADAPTIVE_BUDGET");
	using FPermutationDomain = TShaderPermutationDomain<FNormalDecodeModeDim, FAdaptiveBudgetDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferATex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, PrevProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, PrevProbeLatentTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, PrevProbeLatentAuxTex)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint2>, RWProbeGeo)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeLatent)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeLatentAux)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint32>, RWActiveTraceMeta)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<FBrickGIActiveTraceLatentGPU>, RWActiveTraceLatent)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWActiveTraceCounter)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWTraceIndirectArgs)
		SHADER_PARAMETER(FMatrix44f, ClipToCamRelWorld)
		SHADER_PARAMETER(FMatrix44f, ClipToPrevClip)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, PixelToNDCScaleBias)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(FVector3f, PrevCameraWorldPosCm)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(uint32, NormalDecodeMode)
		SHADER_PARAMETER(uint32, FrameIndex)
		SHADER_PARAMETER(uint32, QuarterRate)
		SHADER_PARAMETER(uint32, MaxActiveTraceProbes)
		SHADER_PARAMETER(uint32, ProbesPerGroupParam)
		SHADER_PARAMETER(uint32, NeuralAdaptiveMode)
		SHADER_PARAMETER(uint32, NeuralBudgetPercent)
		SHADER_PARAMETER(uint32, DepthBudgetTilt)
		SHADER_PARAMETER(FVector4f, LightChangeBurstSphere)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

class FSetupNeuralTraceIndirectArgsCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FSetupNeuralTraceIndirectArgsCS);
	SHADER_USE_PARAMETER_STRUCT(FSetupNeuralTraceIndirectArgsCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint32>, ActiveTraceCounterSRV)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWTraceIndirectArgs)
		SHADER_PARAMETER(uint32, MaxActiveTraceProbes)
		SHADER_PARAMETER(uint32, ProbesPerGroupParam)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FTraceNeuralScreenProbesCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FTraceNeuralScreenProbesCS);
	SHADER_USE_PARAMETER_STRUCT(FTraceNeuralScreenProbesCS, FGlobalShader);

	class FRayModeDim : SHADER_PERMUTATION_INT("BRICKGI_NEURAL_RAY_MODE", 4); // 0=32, 1=16, 2=8, 3=fused 8/16
	class FHitFeedbackDim : SHADER_PERMUTATION_BOOL("BRICKGI_HIT_FEEDBACK");
	using FPermutationDomain = TShaderPermutationDomain<FRayModeDim, FHitFeedbackDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		RDG_BUFFER_ACCESS(IndirectArgs, ERHIAccess::IndirectArgs)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoTex)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint32>, ActiveTraceMetaSRV)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FBrickGIActiveTraceLatentGPU>, ActiveTraceLatentSRV)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWBrickHitFeedback)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint32>, ActiveTraceCounterSRV)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, SceneColorTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferCTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, PrevIndirectHistoryTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, PrevIndirectHistoryDepthTex)
		SHADER_PARAMETER_RDG_BUFFER_SRV(ByteAddressBuffer, BrickGroupBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickTexture)
		SHADER_PARAMETER_RDG_BUFFER_SRV(ByteAddressBuffer, NearBrickGroupBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, NearBrickTexture)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, BrickVoxelBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<float>, BrickOpacityAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickMappingAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickPageTableTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, BrickVisFacesLighting)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeLatent)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeLatentAux)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(FMatrix44f, WorldToClip)
		SHADER_PARAMETER(FMatrix44f, WorldToPrevClip)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(FIntPoint, GIMapSize)
		SHADER_PARAMETER(uint32, HalfResShift)
		SHADER_PARAMETER(uint32, HasGBufferC)
		SHADER_PARAMETER(uint32, HasScreenTrace)
		SHADER_PARAMETER(uint32, UseNeuralKPCN)
		SHADER_PARAMETER(uint32, UseGuidedSampling)
		SHADER_PARAMETER(uint32, TraceQueueIndex)
		SHADER_PARAMETER(uint32, MaxActiveTraceProbes)
		SHADER_PARAMETER(float, PreExposure)
		SHADER_PARAMETER(FVector3f, WorldOriginCm)
		SHADER_PARAMETER(float, VoxelSizeCm)
		SHADER_PARAMETER(FVector3f, NearWorldOriginCm)
		SHADER_PARAMETER(float, NearVoxelSizeCm)
		SHADER_PARAMETER(uint32, HasNearCascade)
		SHADER_PARAMETER(FVector3f, SkyAmbientColor)
		SHADER_PARAMETER(float, SkyIntensity)
		SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
		SHADER_PARAMETER_RDG_TEXTURE(TextureCube, SkyLightCubemap)
		SHADER_PARAMETER_SAMPLER(SamplerState, SkyLightCubemapSampler)
		SHADER_PARAMETER(float, SkyLightCubemapMip)
		SHADER_PARAMETER(uint32, SkyLightCubemapValid)
		SHADER_PARAMETER(uint32, FrameIndex)
		SHADER_PARAMETER(uint32, QuarterRate)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
		OutEnvironment.SetDefine(TEXT("BRICKGI_VOXELRT_HDDA"), 1);
		// Spec 015 (Pack 8): Native Wave/SIMDGroup butterfly reduction (0 LDS, 0 Barrier) on Wave32/64-guaranteed platforms
		if (FDataDrivenShaderPlatformInfo::GetSupportsWaveOperations(Parameters.Platform) == ERHIFeatureSupport::RuntimeGuaranteed)
		{
			OutEnvironment.CompilerFlags.Add(CFLAG_WaveOperations);
			OutEnvironment.SetDefine(TEXT("BRICKGI_USE_WAVE_REDUCE"), 1);
		}
	}
};

class FNeuralKPCNFilterAndMipmapCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FNeuralKPCNFilterAndMipmapCS);
	SHADER_USE_PARAMETER_STRUCT(FNeuralKPCNFilterAndMipmapCS, FGlobalShader);

	class FUseKPCNDim : SHADER_PERMUTATION_BOOL("BRICKGI_NEURAL_KPCN");
	class FUseSpecularGIDim : SHADER_PERMUTATION_BOOL("BRICKGI_SPECULAR_GI");
	using FPermutationDomain = TShaderPermutationDomain<FUseKPCNDim, FUseSpecularGIDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ProbeLatentTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ProbeLatentAuxTex)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeLatent)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeLatentAux)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWProbeNeuralDiffuse)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<uint2>, RWProbeGeoMip)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWProbeIrradianceMip)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWTraceIndirectArgs)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWActiveTraceCounter)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(float, InvProbeRayCount)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

class FIntegrateNeuralScreenProbesCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FIntegrateNeuralScreenProbesCS);
	SHADER_USE_PARAMETER_STRUCT(FIntegrateNeuralScreenProbesCS, FGlobalShader);

	class FNormalDecodeModeDim : SHADER_PERMUTATION_INT("BRICKGI_NORMAL_DECODE_MODE", 3);
	class FUseSpecularGIDim : SHADER_PERMUTATION_BOOL("BRICKGI_SPECULAR_GI");
	class FUseShortRangeAODim : SHADER_PERMUTATION_BOOL("BRICKGI_SHORT_RANGE_AO");
	using FPermutationDomain = TShaderPermutationDomain<FNormalDecodeModeDim, FUseSpecularGIDim, FUseShortRangeAODim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferATex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferBTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferCTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ProbeNeuralDiffuseTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ProbeLatentTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ProbeLatentAuxTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoMipTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, ProbeIrradianceMipTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, PrevIndirectHistoryTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, PrevIndirectHistoryDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWIndirectHistoryOut)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float>, RWIndirectHistoryDepthOut)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWSpecularHistoryOut)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWTraceIndirectArgs)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWMirrorTileList)
		SHADER_PARAMETER_SAMPLER(SamplerState, LinearClampSampler)
		SHADER_PARAMETER(FMatrix44f, ClipToCamRelWorld)
		SHADER_PARAMETER(FMatrix44f, ClipToPrevClip)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, PixelToNDCScaleBias)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(FIntPoint, GIMapSize)
		SHADER_PARAMETER(FVector2f, InvGIMapSize)
		SHADER_PARAMETER(uint32, HalfResShift)
		SHADER_PARAMETER(uint32, NormalDecodeMode)
		SHADER_PARAMETER(uint32, HasGBufferB)
		SHADER_PARAMETER(uint32, HasGBufferC)
		SHADER_PARAMETER(FVector3f, SkyAmbientColor)
		SHADER_PARAMETER(float, SkyIntensity)
		SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
		SHADER_PARAMETER_RDG_TEXTURE(TextureCube, SkyLightCubemap)
		SHADER_PARAMETER_SAMPLER(SamplerState, SkyLightCubemapSampler)
		SHADER_PARAMETER(float, SkyLightCubemapMip)
		SHADER_PARAMETER(uint32, SkyLightCubemapValid)
		SHADER_PARAMETER(float, IndirectIntensity)
		SHADER_PARAMETER(float, TemporalAlpha)
		SHADER_PARAMETER(float, SpecularMaxRoughness)
		SHADER_PARAMETER(float, NeuralMirrorMaxRoughness)
		SHADER_PARAMETER(uint32, MaxMirrorTiles)
		SHADER_PARAMETER(uint32, FrameIndex)
		SHADER_PARAMETER(float, ShortRangeAORadius)
		SHADER_PARAMETER(float, ShortRangeAOIntensity)
		// Spec 021 (Pack 14): Analytical NPC/character capsule indirect shadows (0 extra SRVs! 64 x float4 = 1 KB CBuf)
		SHADER_PARAMETER(uint32, NumShadowCapsules)
		SHADER_PARAMETER(float, CapsuleShadowStrength)
		SHADER_PARAMETER_ARRAY(FVector4f, CapsuleShadowData, [128])
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};

// Spec 012.5: Tile-compacted indirect Hybrid Mirror Specular (ScreenTrace + VoxelRT HDDA + Model C Neural blend)
class FTraceNeuralMirrorSpecCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FTraceNeuralMirrorSpecCS);
	SHADER_USE_PARAMETER_STRUCT(FTraceNeuralMirrorSpecCS, FGlobalShader);

	class FNormalDecodeModeDim : SHADER_PERMUTATION_INT("BRICKGI_NORMAL_DECODE_MODE", 3);
	class FHitFeedbackDim : SHADER_PERMUTATION_BOOL("BRICKGI_HIT_FEEDBACK");
	using FPermutationDomain = TShaderPermutationDomain<FNormalDecodeModeDim, FHitFeedbackDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		RDG_BUFFER_ACCESS(IndirectArgs, ERHIAccess::IndirectArgs)
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint32>, MirrorTileListSRV)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWBrickHitFeedback)
		SHADER_PARAMETER(uint32, HitFeedbackPhase)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, SceneColorTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferATex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferBTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferCTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, ProbeGeoTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ProbeLatentTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, ProbeLatentAuxTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, PrevIndirectHistoryTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, PrevIndirectHistoryDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, HalfResLinearDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, MiniHZBMip1Tex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, PrevSpecularHistoryTex)
		SHADER_PARAMETER_RDG_BUFFER_SRV(ByteAddressBuffer, BrickGroupBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickTexture)
		SHADER_PARAMETER_RDG_BUFFER_SRV(ByteAddressBuffer, NearBrickGroupBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, NearBrickTexture)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, BrickVoxelBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<float>, BrickOpacityAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickMappingAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickPageTableTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, BrickVisFacesLighting)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float3>, RWSpecularHistoryOut)
		SHADER_PARAMETER_SAMPLER(SamplerState, LinearClampSampler)
		SHADER_PARAMETER(FMatrix44f, ClipToCamRelWorld)
		SHADER_PARAMETER(FMatrix44f, WorldToClip)
		SHADER_PARAMETER(FMatrix44f, WorldToPrevClip)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, PixelToNDCScaleBias)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FVector3f, CameraWorldPosCm)
		SHADER_PARAMETER(FIntPoint, ProbeGridSize)
		SHADER_PARAMETER(FIntPoint, GIMapSize)
		SHADER_PARAMETER(FIntPoint, MiniHZBMip1Size)
		SHADER_PARAMETER(uint32, HalfResShift)
		SHADER_PARAMETER(uint32, NormalDecodeMode)
		SHADER_PARAMETER(uint32, HasGBufferB)
		SHADER_PARAMETER(uint32, HasGBufferC)
		SHADER_PARAMETER(uint32, HasScreenTrace)
		SHADER_PARAMETER(uint32, HasMiniHZB)
		SHADER_PARAMETER(uint32, UseMirrorTemporalReuse)
		SHADER_PARAMETER(uint32, HasPrevSpecularHistory)
		SHADER_PARAMETER(uint32, FrameIndex)
		SHADER_PARAMETER(float, PreExposure)
		SHADER_PARAMETER(FVector3f, WorldOriginCm)
		SHADER_PARAMETER(float, VoxelSizeCm)
		SHADER_PARAMETER(FVector3f, NearWorldOriginCm)
		SHADER_PARAMETER(float, NearVoxelSizeCm)
		SHADER_PARAMETER(uint32, HasNearCascade)
		SHADER_PARAMETER(FVector3f, SkyAmbientColor)
		SHADER_PARAMETER(float, SkyIntensity)
		SHADER_PARAMETER(float, NeuralMirrorMaxRoughness)
		SHADER_PARAMETER(float, SpecularSkyScale)
		SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
		SHADER_PARAMETER_RDG_TEXTURE(TextureCube, SkyLightCubemap)
		SHADER_PARAMETER_SAMPLER(SamplerState, SkyLightCubemapSampler)
		SHADER_PARAMETER(float, SkyLightCubemapMip)
		SHADER_PARAMETER(uint32, SkyLightCubemapValid)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
		OutEnvironment.SetDefine(TEXT("BRICKGI_VOXELRT_HDDA"), 1);
	}
};

// ============================================================================
// Spec 016 (Pack 9): Mini-HZB, 2x2 Quad-Shared Compute Composite, Tile-Split PS,
// and 64 KB Volumetric Fog / Translucency GI Volume
// ============================================================================

class FBuildBrickGIMiniHZBCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBuildBrickGIMiniHZBCS);
	SHADER_USE_PARAMETER_STRUCT(FBuildBrickGIMiniHZBCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, HalfResLinearDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float>, RWMiniHZBMip1)
		SHADER_PARAMETER(FIntPoint, GIMapSize)
		SHADER_PARAMETER(FIntPoint, Mip1Size)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickGIComposite2x2CS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickGIComposite2x2CS);
	SHADER_USE_PARAMETER_STRUCT(FBrickGIComposite2x2CS, FGlobalShader);

	class FUseHalfResDim : SHADER_PERMUTATION_BOOL("BRICKGI_HALF_RES");
	class FUseSpecularGIDim : SHADER_PERMUTATION_BOOL("BRICKGI_SPECULAR_GI");
	using FPermutationDomain = TShaderPermutationDomain<FUseHalfResDim, FUseSpecularGIDim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferATex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferBTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferCTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, SpecularHistoryTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, PrevIndirectHistoryTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, PrevIndirectHistoryDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture2D<float4>, RWSceneColorOut)
		SHADER_PARAMETER(FMatrix44f, ClipToCamRelWorld)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FVector4f, PixelToNDCScaleBias)
		SHADER_PARAMETER(FVector4f, InvDeviceZToWorldZTransform)
		SHADER_PARAMETER(FIntPoint, GIMapSize)
		SHADER_PARAMETER(uint32, NormalDecodeMode)
		SHADER_PARAMETER(uint32, HasCompactMobileGBuffer)
		SHADER_PARAMETER(uint32, HasGBufferB)
		SHADER_PARAMETER(uint32, HasGBufferC)
		SHADER_PARAMETER(float, PreExposure)
		SHADER_PARAMETER(float, PreExposureOverPi)
		SHADER_PARAMETER(float, SpecularIntensity)
		SHADER_PARAMETER(float, SpecularMaxRoughness)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
		OutEnvironment.CompilerFlags.Add(CFLAG_AllowTypedUAVLoads);
	}
};

class FBrickGIClassifyCompositeTilesCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickGIClassifyCompositeTilesCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickGIClassifyCompositeTilesCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, SceneDepthTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, GBufferBTex)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWMatteTileList)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWGlossyTileList)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWCompositeDrawArgs)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
		SHADER_PARAMETER(FIntPoint, TileGridSize)
		SHADER_PARAMETER(uint32, HasGBufferB)
		SHADER_PARAMETER(float, SpecularMaxRoughness)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBrickGICompositeTileVS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickGICompositeTileVS);
	SHADER_USE_PARAMETER_STRUCT(FBrickGICompositeTileVS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint32>, CompositeTileListSRV)
		SHADER_PARAMETER(FVector4f, ViewRectMinSize)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
};

class FBuildBrickGITranslucencyVolumeCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBuildBrickGITranslucencyVolumeCS);
	SHADER_USE_PARAMETER_STRUCT(FBuildBrickGITranslucencyVolumeCS, FGlobalShader);

	class FUseVoxelRTHDDADim : SHADER_PERMUTATION_BOOL("BRICKGI_VOXELRT_HDDA");
	using FPermutationDomain = TShaderPermutationDomain<FUseVoxelRTHDDADim>;

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(ByteAddressBuffer, BrickGroupBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickTexture)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint2>, BrickVoxelBitMask)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<float>, BrickOpacityAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<uint32>, BrickMappingAtlas)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<uint32>, BrickPageTableTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, BrickVisFacesLighting)
		SHADER_PARAMETER_RDG_TEXTURE(Texture3D<float3>, PrevTranslucencyVolumeTex)
		SHADER_PARAMETER_RDG_TEXTURE_UAV(RWTexture3D<float3>, RWTranslucencyVolumeOut)
		SHADER_PARAMETER(FVector3f, WorldOriginCm)
		SHADER_PARAMETER(float, VoxelSizeCm)
		SHADER_PARAMETER(FVector3f, VolumeMinCm)
		SHADER_PARAMETER(FVector3f, VolumeCellSizeCm)
		SHADER_PARAMETER(FIntVector3, PrevVolumeCellShift)
		SHADER_PARAMETER(uint32, HasPrevVolume)
		SHADER_PARAMETER(FVector3f, SkyAmbientColor)
		SHADER_PARAMETER(float, SkyIntensity)
		SHADER_PARAMETER(uint32, FrameIndex)
		SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
		SHADER_PARAMETER_RDG_TEXTURE(TextureCube, SkyLightCubemap)
		SHADER_PARAMETER_SAMPLER(SamplerState, SkyLightCubemapSampler)
		SHADER_PARAMETER(float, SkyLightCubemapMip)
		SHADER_PARAMETER(uint32, SkyLightCubemapValid)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters) { return true; }
	static void ModifyCompilationEnvironment(const FGlobalShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FGlobalShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		ConfigureBrickGIFP16Environment(Parameters, OutEnvironment);
	}
};
