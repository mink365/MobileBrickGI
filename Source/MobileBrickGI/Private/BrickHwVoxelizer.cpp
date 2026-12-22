#include "BrickHwVoxelizer.h"
#include "MobileBrickGI.h"
#include "BrickGIShaders.h"
#include "MeshMaterialShader.h"
#include "MeshPassProcessor.h"
#include "MeshPassProcessor.inl"
#include "SimpleMeshDrawCommandPass.h"
#include "StaticMeshBatch.h"
#include "StaticMeshResources.h"
#include "RenderResource.h"
#include "ScenePrivate.h"
#include "SceneRendering.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "ShaderParameterStruct.h"
#include "GlobalShader.h"
#include "PipelineStateCache.h"
#include "Materials/Material.h"

// ============================================================================
// Spec 006: Pass Uniform Buffer holding 1D RWBuffer<uint> UAV (1 UAV total)
// ============================================================================
BEGIN_GLOBAL_SHADER_PARAMETER_STRUCT(FBrickVoxelPassUniformParameters, )
	SHADER_PARAMETER(uint32, NumDispatchBricks)
	SHADER_PARAMETER(uint32, HwVoxFlags)
	SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>, RWTempVoxelAccum)
END_GLOBAL_SHADER_PARAMETER_STRUCT()

IMPLEMENT_STATIC_UNIFORM_BUFFER_STRUCT(FBrickVoxelPassUniformParameters, "BrickVoxelPass", SceneTextures);

BEGIN_SHADER_PARAMETER_STRUCT(FBrickVoxelPassParameters, )
	SHADER_PARAMETER_STRUCT_REF(FViewUniformShaderParameters, View)
	SHADER_PARAMETER_RDG_UNIFORM_BUFFER(FSceneUniformParameters, Scene)
	SHADER_PARAMETER_STRUCT_INCLUDE(FInstanceCullingDrawParams, InstanceCullingDrawParams)
	SHADER_PARAMETER_RDG_UNIFORM_BUFFER(FBrickVoxelPassUniformParameters, PassUniformBuffer)
	RENDER_TARGET_BINDING_SLOTS()
END_SHADER_PARAMETER_STRUCT()

// Per-draw element data: carries brick transform + slot + axis so ALL dirty bricks x 3 axes
// execute inside ONE SINGLE AddSimpleMeshPass (zero GS, zero per-brick pass overhead!).
struct FBrickVoxelShaderElementData : public FMeshMaterialShaderElementData
{
	FVector3f BrickOriginTranslatedCm = FVector3f::ZeroVector;
	float     BrickSizeCm = 400.0f;
	uint32    BrickSlotIndex = 0u;
	uint32    AxisIndex = 0u;
};

static bool ShouldCompileBrickHwVoxelShaders(
	EMaterialDomain Domain,
	EBlendMode BlendMode,
	const FVertexFactoryType* VertexFactoryType)
{
	if (!VertexFactoryType || Domain != MD_Surface || !IsOpaqueOrMaskedBlendMode(BlendMode))
	{
		return false;
	}
	if (VertexFactoryType->SupportsNaniteRendering())
	{
		return false;
	}
	const FName VFName = VertexFactoryType->GetFName();
	return VFName == FName(TEXT("FLocalVertexFactory"))
		|| VFName == FName(TEXT("FInstancedStaticMeshVertexFactory"))
		|| VFName == FName(TEXT("FLandscapeVertexFactory"))
		|| VFName == FName(TEXT("FLandscapeFixedGridVertexFactory"))
		|| VFName == FName(TEXT("FLandscapeXYOffsetVertexFactory"));
}

// ============================================================================
// Plugin FMeshMaterialShader: FBrickHwVoxelVS + FBrickHwVoxelPS
// ============================================================================
class FBrickHwVoxelVS : public FMeshMaterialShader
{
	DECLARE_SHADER_TYPE(FBrickHwVoxelVS, MeshMaterial);

public:
	FBrickHwVoxelVS() = default;
	FBrickHwVoxelVS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
		: FMeshMaterialShader(Initializer)
	{
		BrickOriginTranslatedCmParam.Bind(Initializer.ParameterMap, TEXT("BrickOriginTranslatedCm"));
		BrickSizeCmParam.Bind(Initializer.ParameterMap, TEXT("BrickSizeCm"));
		AxisIndexParam.Bind(Initializer.ParameterMap, TEXT("AxisIndex"));
	}

	static bool ShouldCompilePermutation(const FMeshMaterialShaderPermutationParameters& Parameters)
	{
		return ShouldCompileBrickHwVoxelShaders(
			Parameters.MaterialParameters.MaterialDomain,
			Parameters.MaterialParameters.BlendMode,
			Parameters.VertexFactoryType);
	}

	static void ModifyCompilationEnvironment(const FMaterialShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FMeshMaterialShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		OutEnvironment.SetDefine(TEXT("SCENE_TEXTURES_DISABLED"), 1);
		OutEnvironment.SetDefine(TEXT("SUBSTRATE_INLINE_SHADING"), 1);
		OutEnvironment.SetDefine(TEXT("SUBSTRATE_USE_FULLYSIMPLIFIED_MATERIAL"), 1);
		OutEnvironment.SetDefine(TEXT("BRICKGI_HWVOX_ACCUM_STRIDE"), 7);
	}

	void GetShaderBindings(
		const FScene* Scene,
		ERHIFeatureLevel::Type FeatureLevel,
		const FPrimitiveSceneProxy* PrimitiveSceneProxy,
		const FMaterialRenderProxy& MaterialRenderProxy,
		const FMaterial& Material,
		const FBrickVoxelShaderElementData& ShaderElementData,
		FMeshDrawSingleShaderBindings& ShaderBindings) const
	{
		FMeshMaterialShader::GetShaderBindings(Scene, FeatureLevel, PrimitiveSceneProxy, MaterialRenderProxy, Material, ShaderElementData, ShaderBindings);
		ShaderBindings.Add(BrickOriginTranslatedCmParam, ShaderElementData.BrickOriginTranslatedCm);
		ShaderBindings.Add(BrickSizeCmParam, ShaderElementData.BrickSizeCm);
		ShaderBindings.Add(AxisIndexParam, ShaderElementData.AxisIndex);
	}

private:
	LAYOUT_FIELD(FShaderParameter, BrickOriginTranslatedCmParam);
	LAYOUT_FIELD(FShaderParameter, BrickSizeCmParam);
	LAYOUT_FIELD(FShaderParameter, AxisIndexParam);
};

class FBrickHwVoxelPS : public FMeshMaterialShader
{
	DECLARE_SHADER_TYPE(FBrickHwVoxelPS, MeshMaterial);

public:
	FBrickHwVoxelPS() = default;
	FBrickHwVoxelPS(const ShaderMetaType::CompiledShaderInitializerType& Initializer)
		: FMeshMaterialShader(Initializer)
	{
		BrickSlotIndexParam.Bind(Initializer.ParameterMap, TEXT("BrickSlotIndex"));
	}

	static bool ShouldCompilePermutation(const FMeshMaterialShaderPermutationParameters& Parameters)
	{
		return ShouldCompileBrickHwVoxelShaders(
			Parameters.MaterialParameters.MaterialDomain,
			Parameters.MaterialParameters.BlendMode,
			Parameters.VertexFactoryType);
	}

	static void ModifyCompilationEnvironment(const FMaterialShaderPermutationParameters& Parameters, FShaderCompilerEnvironment& OutEnvironment)
	{
		FMeshMaterialShader::ModifyCompilationEnvironment(Parameters, OutEnvironment);
		OutEnvironment.SetDefine(TEXT("SCENE_TEXTURES_DISABLED"), 1);
		OutEnvironment.SetDefine(TEXT("SUBSTRATE_INLINE_SHADING"), 1);
		OutEnvironment.SetDefine(TEXT("SUBSTRATE_USE_FULLYSIMPLIFIED_MATERIAL"), 1);
		OutEnvironment.SetDefine(TEXT("BRICKGI_HWVOX_ACCUM_STRIDE"), 7);
	}

	void GetShaderBindings(
		const FScene* Scene,
		ERHIFeatureLevel::Type FeatureLevel,
		const FPrimitiveSceneProxy* PrimitiveSceneProxy,
		const FMaterialRenderProxy& MaterialRenderProxy,
		const FMaterial& Material,
		const FBrickVoxelShaderElementData& ShaderElementData,
		FMeshDrawSingleShaderBindings& ShaderBindings) const
	{
		FMeshMaterialShader::GetShaderBindings(Scene, FeatureLevel, PrimitiveSceneProxy, MaterialRenderProxy, Material, ShaderElementData, ShaderBindings);
		ShaderBindings.Add(BrickSlotIndexParam, ShaderElementData.BrickSlotIndex);
	}

private:
	LAYOUT_FIELD(FShaderParameter, BrickSlotIndexParam);
};

IMPLEMENT_MATERIAL_SHADER_TYPE(, FBrickHwVoxelVS, TEXT("/Plugin/MobileBrickGI/Private/BrickHwVoxelizer.usf"), TEXT("BrickHwVoxelizeVS"), SF_Vertex);
IMPLEMENT_MATERIAL_SHADER_TYPE(, FBrickHwVoxelPS, TEXT("/Plugin/MobileBrickGI/Private/BrickHwVoxelizer.usf"), TEXT("BrickHwVoxelizePS"), SF_Pixel);

// ============================================================================
// Plugin FMeshPassProcessor (Zero Engine Mod: uses EMeshPass::Num / named ctor)
// ============================================================================
class FBrickHwVoxelMeshProcessor : public FMeshPassProcessor
{
public:
	FBrickHwVoxelMeshProcessor(
		const FScene* InScene,
		ERHIFeatureLevel::Type InFeatureLevel,
		const FSceneView* InViewIfDynamicMeshCommand,
		FMeshPassDrawListContext* InDrawListContext)
		: FMeshPassProcessor(TEXT("BrickHwVoxelization"), InScene, InFeatureLevel, InViewIfDynamicMeshCommand, InDrawListContext)
	{
		// Zero color bandwidth, depth test disabled (captures all interior layers), no backface culling!
		PassDrawRenderState.SetBlendState(TStaticBlendState<CW_NONE>::GetRHI());
		PassDrawRenderState.SetDepthStencilState(TStaticDepthStencilState<false, CF_Always>::GetRHI());
	}

	virtual void AddMeshBatch(
		const FMeshBatch& RESTRICT MeshBatch,
		uint64 BatchElementMask,
		const FPrimitiveSceneProxy* RESTRICT PrimitiveSceneProxy,
		int32 StaticMeshId = -1) override
	{
		// Use AddVoxelMeshBatch with explicit brick/axis element data instead.
	}

	// Returns true if this mesh batch fell back to a fallback material (e.g. while UE5 on-demand shader compile finishes).
	bool AddVoxelMeshBatch(
		const FMeshBatch& RESTRICT MeshBatch,
		uint64 BatchElementMask,
		const FPrimitiveSceneProxy* RESTRICT PrimitiveSceneProxy,
		const FVector3f& BrickOriginTranslatedCm,
		float BrickSizeCm,
		uint32 BrickSlotIndex,
		uint32 AxisIndex)
	{
		if (!MeshBatch.bUseForMaterial || !MeshBatch.VertexFactory || !PrimitiveSceneProxy)
		{
			return false;
		}

		const FVertexFactoryType* VFType = MeshBatch.VertexFactory->GetType();
		const FMaterialRenderProxy* MaterialRenderProxy = MeshBatch.MaterialRenderProxy;
		const FMaterialRenderProxy* OriginalProxy = MaterialRenderProxy;

		while (MaterialRenderProxy)
		{
			const FMaterial* Material = MaterialRenderProxy->GetMaterialNoFallback(FeatureLevel);
			if (Material && ShouldCompileBrickHwVoxelShaders(Material->GetMaterialDomain(), Material->GetBlendMode(), VFType))
			{
				FMaterialShaderTypes ShaderTypes;
				ShaderTypes.AddShaderType<FBrickHwVoxelVS>();
				ShaderTypes.AddShaderType<FBrickHwVoxelPS>();

				FMaterialShaders Shaders;
				if (Material->TryGetShaders(ShaderTypes, VFType, Shaders))
				{
					TMeshProcessorShaders<FBrickHwVoxelVS, FBrickHwVoxelPS> PassShaders;
					Shaders.TryGetVertexShader(PassShaders.VertexShader);
					Shaders.TryGetPixelShader(PassShaders.PixelShader);

					if (PassShaders.VertexShader.IsValid() && PassShaders.PixelShader.IsValid())
					{
						FBrickVoxelShaderElementData ShaderElementData;
						ShaderElementData.InitializeMeshMaterialData(ViewIfDynamicMeshCommand, PrimitiveSceneProxy, MeshBatch, -1, false);
						ShaderElementData.BrickOriginTranslatedCm = BrickOriginTranslatedCm;
						ShaderElementData.BrickSizeCm = BrickSizeCm;
						ShaderElementData.BrickSlotIndex = BrickSlotIndex;
						ShaderElementData.AxisIndex = AxisIndex;

						const FMeshDrawCommandSortKey SortKey = CalculateMeshStaticSortKey(PassShaders.VertexShader, PassShaders.PixelShader);

						BuildMeshDrawCommands(
							MeshBatch,
							BatchElementMask,
							PrimitiveSceneProxy,
							*MaterialRenderProxy,
							*Material,
							PassDrawRenderState,
							PassShaders,
							FM_Solid,
							CM_None, // Disable culling so all 6 surface orientations rasterize cleanly!
							SortKey,
							EMeshPassFeatures::Default,
							ShaderElementData);
						return (MaterialRenderProxy != OriginalProxy);
					}
				}
			}
			MaterialRenderProxy = MaterialRenderProxy->GetFallback(FeatureLevel);
		}
		return false;
	}

	// Spec 024 (Pack 17): Pre-resolved shader & material submission (eliminates redundant TryGetShaders across Brick x Axis loops)
	struct FResolvedVoxelBatch
	{
		int32 MeshIdx = 0;
		const FMaterialRenderProxy* MaterialRenderProxy = nullptr;
		const FMaterial* Material = nullptr;
		TMeshProcessorShaders<FBrickHwVoxelVS, FBrickHwVoxelPS> PassShaders;
		FMeshDrawCommandSortKey SortKey = FMeshDrawCommandSortKey::Default;
		bool bUsedFallback = false;
	};

	bool ResolveVoxelMeshBatch(const FMeshBatch& RESTRICT MeshBatch, int32 MeshIdx, FResolvedVoxelBatch& OutResolved) const
	{
		if (!MeshBatch.bUseForMaterial || !MeshBatch.VertexFactory)
		{
			return false;
		}
		const FVertexFactoryType* VFType = MeshBatch.VertexFactory->GetType();
		const FMaterialRenderProxy* MaterialRenderProxy = MeshBatch.MaterialRenderProxy;
		const FMaterialRenderProxy* OriginalProxy = MaterialRenderProxy;
		while (MaterialRenderProxy)
		{
			const FMaterial* Material = MaterialRenderProxy->GetMaterialNoFallback(FeatureLevel);
			if (Material && ShouldCompileBrickHwVoxelShaders(Material->GetMaterialDomain(), Material->GetBlendMode(), VFType))
			{
				FMaterialShaderTypes ShaderTypes;
				ShaderTypes.AddShaderType<FBrickHwVoxelVS>();
				ShaderTypes.AddShaderType<FBrickHwVoxelPS>();
				FMaterialShaders Shaders;
				if (Material->TryGetShaders(ShaderTypes, VFType, Shaders))
				{
					TMeshProcessorShaders<FBrickHwVoxelVS, FBrickHwVoxelPS> PassShaders;
					Shaders.TryGetVertexShader(PassShaders.VertexShader);
					Shaders.TryGetPixelShader(PassShaders.PixelShader);
					if (PassShaders.VertexShader.IsValid() && PassShaders.PixelShader.IsValid())
					{
						OutResolved.MeshIdx = MeshIdx;
						OutResolved.MaterialRenderProxy = MaterialRenderProxy;
						OutResolved.Material = Material;
						OutResolved.PassShaders = PassShaders;
						OutResolved.SortKey = CalculateMeshStaticSortKey(PassShaders.VertexShader, PassShaders.PixelShader);
						OutResolved.bUsedFallback = (MaterialRenderProxy != OriginalProxy);
						return true;
					}
				}
			}
			MaterialRenderProxy = MaterialRenderProxy->GetFallback(FeatureLevel);
		}
		return false;
	}

	void AddPreResolvedVoxelMeshBatch(
		const FMeshBatch& RESTRICT MeshBatch,
		const FResolvedVoxelBatch& Resolved,
		const FPrimitiveSceneProxy* RESTRICT PrimitiveSceneProxy,
		const FVector3f& BrickOriginTranslatedCm,
		float BrickSizeCm,
		uint32 BrickSlotIndex,
		uint32 AxisIndex)
	{
		FBrickVoxelShaderElementData ShaderElementData;
		ShaderElementData.InitializeMeshMaterialData(ViewIfDynamicMeshCommand, PrimitiveSceneProxy, MeshBatch, -1, false);
		ShaderElementData.BrickOriginTranslatedCm = BrickOriginTranslatedCm;
		ShaderElementData.BrickSizeCm = BrickSizeCm;
		ShaderElementData.BrickSlotIndex = BrickSlotIndex;
		ShaderElementData.AxisIndex = AxisIndex;

		BuildMeshDrawCommands(
			MeshBatch,
			~0ull,
			PrimitiveSceneProxy,
			*Resolved.MaterialRenderProxy,
			*Resolved.Material,
			PassDrawRenderState,
			Resolved.PassShaders,
			FM_Solid,
			CM_None,
			Resolved.SortKey,
			EMeshPassFeatures::Default,
			ShaderElementData);
	}

private:
	FMeshPassProcessorRenderState PassDrawRenderState;
};

// Spec 027 (Pack 20): GPU-Driven 1-Dispatch Terrain Voxelizer CS (replaces 256+ LandscapeComponent raster DrawCalls!)
class FBrickTerrainVoxelizeCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickTerrainVoxelizeCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickTerrainVoxelizeCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FVector4f>, BrickOriginAndVoxelSize)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float>, TerrainHeightTex)
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float4>, TerrainAlbedoTex)
		SHADER_PARAMETER_SAMPLER(SamplerState, TerrainSampler)
		SHADER_PARAMETER(FVector2f, TerrainWorldMinCm)
		SHADER_PARAMETER(FVector2f, TerrainInvWorldSizeCm)
		SHADER_PARAMETER(FVector2f, TerrainTexelSizeUv)
		SHADER_PARAMETER(FVector2f, TerrainTexelWorldStepCm)
		SHADER_PARAMETER(uint32, NumDispatchBricks)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint>, RWTempVoxelAccum)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::ES3_1);
	}
};
IMPLEMENT_GLOBAL_SHADER(FBrickTerrainVoxelizeCS, "/Plugin/MobileBrickGI/Private/BrickTerrainVoxelize.usf", "BrickTerrainVoxelizeCS", SF_Compute);

// Spec 027 (Pack 20-C): GPU-Driven Brick-Bounds HISM/ISM Instance Culling CS + Single DrawIndexedIndirect 3-Axis Raster
class FBrickHismCullCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickHismCullCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickHismCullCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FVector4f>, InInstances)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FVector4f>, InBricks)
		SHADER_PARAMETER(uint32, NumInstances)
		SHADER_PARAMETER(uint32, NumDispatchBricks)
		SHADER_PARAMETER(uint32, MaxVisiblePairs)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<uint32>, RWVisiblePairs)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWIndirectArgs)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::ES3_1);
	}
};
IMPLEMENT_GLOBAL_SHADER(FBrickHismCullCS, "/Plugin/MobileBrickGI/Private/BrickHismVoxelize.usf", "BrickHismCullCS", SF_Compute);

class FBrickHismVoxelizeVS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickHismVoxelizeVS);
	SHADER_USE_PARAMETER_STRUCT(FBrickHismVoxelizeVS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FVector4f>, InInstances)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FVector4f>, InBricks)
		SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<uint32>, InVisiblePairs)
		SHADER_PARAMETER(uint32, MaxVisiblePairs)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::ES3_1);
	}
};
IMPLEMENT_GLOBAL_SHADER(FBrickHismVoxelizeVS, "/Plugin/MobileBrickGI/Private/BrickHismVoxelize.usf", "BrickHismVoxelizeVS", SF_Vertex);

class FBrickHismVoxelizePS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickHismVoxelizePS);
	SHADER_USE_PARAMETER_STRUCT(FBrickHismVoxelizePS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER(FVector4f, HismAlbedoAndFlags)
		SHADER_PARAMETER(uint32, HismVoxFlags)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWTempVoxelAccum)
	END_SHADER_PARAMETER_STRUCT()

	static bool ShouldCompilePermutation(const FGlobalShaderPermutationParameters& Parameters)
	{
		return IsFeatureLevelSupported(Parameters.Platform, ERHIFeatureLevel::ES3_1);
	}
};
IMPLEMENT_GLOBAL_SHADER(FBrickHismVoxelizePS, "/Plugin/MobileBrickGI/Private/BrickHismVoxelize.usf", "BrickHismVoxelizePS", SF_Pixel);

class FBrickHismPosOnlyVertexDeclaration : public FRenderResource
{
public:
	FVertexDeclarationRHIRef VertexDeclarationRHI;
	virtual void InitRHI(FRHICommandListBase& RHICmdList) override
	{
		FVertexDeclarationElementList Elements;
		Elements.Add(FVertexElement(0, 0, VET_Float3, 0, sizeof(FVector3f)));
		VertexDeclarationRHI = PipelineStateCache::GetOrCreateVertexDeclaration(Elements);
	}
	virtual void ReleaseRHI() override
	{
		VertexDeclarationRHI.SafeRelease();
	}
};
static TGlobalResource<FBrickHismPosOnlyVertexDeclaration> GBrickHismPosOnlyVertexDecl;

static constexpr int32 GBrickHismMaxBatch = 8;
BEGIN_SHADER_PARAMETER_STRUCT(FBrickHismVoxelizeIndirectBatchPassParams, )
	SHADER_PARAMETER_RDG_BUFFER_SRV(StructuredBuffer<FVector4f>, InBricks)
	SHADER_PARAMETER_RDG_BUFFER_UAV(RWBuffer<uint32>, RWTempVoxelAccum)
	SHADER_PARAMETER_RDG_BUFFER_SRV_ARRAY(StructuredBuffer<FVector4f>, InInstances, [8])
	SHADER_PARAMETER_RDG_BUFFER_SRV_ARRAY(StructuredBuffer<uint32>, InVisiblePairs, [8])
	RDG_BUFFER_ACCESS(IndirectArgs0, ERHIAccess::IndirectArgs)
	RDG_BUFFER_ACCESS(IndirectArgs1, ERHIAccess::IndirectArgs)
	RDG_BUFFER_ACCESS(IndirectArgs2, ERHIAccess::IndirectArgs)
	RDG_BUFFER_ACCESS(IndirectArgs3, ERHIAccess::IndirectArgs)
	RDG_BUFFER_ACCESS(IndirectArgs4, ERHIAccess::IndirectArgs)
	RDG_BUFFER_ACCESS(IndirectArgs5, ERHIAccess::IndirectArgs)
	RDG_BUFFER_ACCESS(IndirectArgs6, ERHIAccess::IndirectArgs)
	RDG_BUFFER_ACCESS(IndirectArgs7, ERHIAccess::IndirectArgs)
	RENDER_TARGET_BINDING_SLOTS()
END_SHADER_PARAMETER_STRUCT()

// RenderThread-only persistent spatial grid cache per FScene* (Spec 027 Pack 20-B)
static TMap<const FScene*, FBrickGIRtSpatialGridCache> GRtSpatialGridCaches;

// ============================================================================
// Public Entry Point: Single-Pass 3-Axis Hardware Rasterization + Terrain CS + HISM Indirect + Resolve CS
// ============================================================================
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
	TArray<FIntVector3>* OutFallbackGlobalBricks,
	const TArray<uint32>* LargeProxyPrimIds,
	const TArray<uint64>* BrickBigProxyMasks,
	uint32 NearBrickStartIndex,
	const FVector3f& NearWorldOriginCm,
	float NearVoxelSizeCm,
	FRDGBufferRef PersistentHwVoxelAccumBuf,
	const FBrickGIGpuTerrainParams* GpuTerrainParams,
	const FBrickGIFrameUpload::FBrickGIStaticPrimGridData* RtStaticPrimGrid,
	const TArray<uint32>* RtMovablePrimIds,
	FBrickGIRtSpatialGridCache* RtSpatialGridCache,
	const TArray<FBrickGIGpuHismEntry>* GpuHismEntries)
{
	const uint32 NumDispatchBricks = uint32(DispatchBricks.Num());
	if (!Scene || NumDispatchBricks == 0u)
	{
		return;
	}

	RDG_EVENT_SCOPE(GraphBuilder, "BrickGI.HwVoxelize3Axis");

	const float BrickSizeCm = VoxelSizeCm * float(BrickGIConstants::BrickVoxelDim);
	const float EffectiveNearVoxelCm = (NearVoxelSizeCm > 0.0f) ? NearVoxelSizeCm : (VoxelSizeCm * 0.5f);
	const float NearBrickSizeCm = EffectiveNearVoxelCm * float(BrickGIConstants::BrickVoxelDim);
	const float MinVoxelSizeCm = (NearBrickStartIndex < NumDispatchBricks) ? FMath::Min(VoxelSizeCm, EffectiveNearVoxelCm) : VoxelSizeCm;
	const uint32 TotalFaces = NumDispatchBricks * 512u * 6u;
	// Pack 6 P0-4 + Spec 025 (P0-3A): Reuse self-cleared persistent HwVoxelAccum (0 ClearBuffer pass, 0 RDG size churn!)
	const uint32 TotalAccumUints = TotalFaces * 7u;
	FRDGBufferRef TempVoxelAccumBuf = nullptr;
	if (PersistentHwVoxelAccumBuf && PersistentHwVoxelAccumBuf->Desc.NumElements >= TotalAccumUints)
	{
		TempVoxelAccumBuf = PersistentHwVoxelAccumBuf;
	}
	else
	{
		TempVoxelAccumBuf = GraphBuilder.CreateBuffer(
			FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), TotalAccumUints),
			TEXT("BrickGI.HwVoxelAccum"));
		AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(TempVoxelAccumBuf, PF_R32_UINT), 0u);
	}

	// Tiny 16x16 dummy RT (256 bytes, 2x2 super-sampled per 8x8 brick slice -> zero ColorWrite bandwidth!)
	constexpr int32 RasterDim = 16;
	FRDGTextureRef DummyRT = GraphBuilder.CreateTexture(
		FRDGTextureDesc::Create2D(
			FIntPoint(RasterDim, RasterDim),
			PF_R8,
			FClearValueBinding::None,
			TexCreate_RenderTargetable),
		TEXT("BrickGI.HwVoxDummyRT"));

	const bool bDominantAxis       = (CVarBrickGIHwVoxDominantAxis.GetValueOnRenderThread() != 0);
	const bool bFoliageTranslucency = (CVarBrickGIFoliageTranslucency.GetValueOnRenderThread() != 0);
	const bool bPerBrickFilter     = (CVarBrickGIHwVoxPerBrickFilter.GetValueOnRenderThread() != 0)
		&& LargeProxyPrimIds != nullptr && !LargeProxyPrimIds->IsEmpty()
		&& BrickBigProxyMasks != nullptr && BrickBigProxyMasks->Num() == DispatchBricks.Num();

	FBrickVoxelPassUniformParameters* UniformParams = GraphBuilder.AllocParameters<FBrickVoxelPassUniformParameters>();
	UniformParams->NumDispatchBricks = NumDispatchBricks;
	UniformParams->HwVoxFlags        = (bDominantAxis ? 1u : 0u) | (bFoliageTranslucency ? 2u : 0u);
	UniformParams->RWTempVoxelAccum  = GraphBuilder.CreateUAV(TempVoxelAccumBuf, PF_R32_UINT);

	FBrickVoxelPassParameters* PassParams = GraphBuilder.AllocParameters<FBrickVoxelPassParameters>();
	PassParams->View = ViewInfo.ViewUniformBuffer;
	PassParams->Scene = ViewInfo.GetSceneUniforms().GetBuffer(GraphBuilder);
	PassParams->PassUniformBuffer = GraphBuilder.CreateUniformBuffer(UniformParams);
	PassParams->RenderTargets[0] = FRenderTargetBinding(DummyRT, ERenderTargetLoadAction::ENoAction);

	// Precompute union AABB of all dirty bricks so we scan Scene->Primitives only ONCE!
	FBox UnionBox(ForceInit);
	TArray<FBox> BrickBoxes;
	BrickBoxes.Reserve(DispatchBricks.Num());
	for (int32 i = 0; i < DispatchBricks.Num(); ++i)
	{
		const FBrickGIDispatchBrickGPU& Cmd = DispatchBricks[i];
		const bool bIsNear = (uint32(i) >= NearBrickStartIndex);
		const FVector3f& CurOrigin = bIsNear ? NearWorldOriginCm : WorldOriginCm;
		const double CurBrickSize = double(bIsNear ? NearBrickSizeCm : BrickSizeCm);
		const FVector BMin(
			double(CurOrigin.X) + double(Cmd.BrickCoord.X) * CurBrickSize,
			double(CurOrigin.Y) + double(Cmd.BrickCoord.Y) * CurBrickSize,
			double(CurOrigin.Z) + double(Cmd.BrickCoord.Z) * CurBrickSize);
		const FBox Box(BMin - FVector(5.0), BMin + FVector(CurBrickSize + 5.0));
		BrickBoxes.Add(Box);
		UnionBox += Box;
	}

	TArray<uint32> LocalLargeProxyIds;
	TArray<uint64> LocalBrickBigMasks;
	if (bPerBrickFilter)
	{
		LocalLargeProxyIds = *LargeProxyPrimIds;
		LocalBrickBigMasks = *BrickBigProxyMasks;
	}

	const FVector3f PreViewTrans(ViewInfo.ViewMatrices.GetPreViewTranslation());
	const FIntRect RasterRect(0, 0, RasterDim, RasterDim);
	const FIntVector3 OriginGlobalBrick(
		FMath::RoundToInt(WorldOriginCm.X / BrickSizeCm),
		FMath::RoundToInt(WorldOriginCm.Y / BrickSizeCm),
		FMath::RoundToInt(WorldOriginCm.Z / BrickSizeCm));

	const bool bSkipLandscapeInRaster = (GpuTerrainParams != nullptr && GpuTerrainParams->HeightTex != nullptr && GpuTerrainParams->AlbedoTex != nullptr && GpuTerrainParams->Dim > 0);
	const bool bUseRtSpatialGrid = (CVarBrickGIRtSpatialGrid.GetValueOnRenderThread() != 0) && (RtStaticPrimGrid != nullptr) && !RtStaticPrimGrid->PrimIds.IsEmpty();
	const bool bUseGpuHismCull = (CVarBrickGIGpuHismCull.GetValueOnRenderThread() != 0) && (GpuHismEntries != nullptr) && !GpuHismEntries->IsEmpty();

	// Spec 027 (Pack 20-B): Sync RT 32x32 static spatial grid -> Scene->Primitives index table ONCE per scene/grid version!
	FBrickGIRtSpatialGridCache* GridCache = RtSpatialGridCache ? RtSpatialGridCache : &GRtSpatialGridCaches.FindOrAdd(Scene);
	const int32 TotalScenePrims = Scene->Primitives.Num();
	auto SyncRtSpatialGridCache = [&]()
	{
		TMap<uint32, int32> PrimIdToIdx;
		PrimIdToIdx.Reserve(TotalScenePrims);
		for (int32 p = 0; p < TotalScenePrims; ++p)
		{
			if (const FPrimitiveSceneInfo* ScenePI = Scene->Primitives[p])
			{
				PrimIdToIdx.Add(ScenePI->PrimitiveComponentId.PrimIDValue, p);
			}
		}
		TSet<uint32> CoveredIds;
		CoveredIds.Reserve(RtStaticPrimGrid->PrimIds.Num());
		GridCache->GridEntryToSceneIdx.SetNumUninitialized(RtStaticPrimGrid->PrimIds.Num());
		for (int32 i = 0; i < RtStaticPrimGrid->PrimIds.Num(); ++i)
		{
			const uint32 Pid = RtStaticPrimGrid->PrimIds[i];
			CoveredIds.Add(Pid);
			const int32* Found = PrimIdToIdx.Find(Pid);
			GridCache->GridEntryToSceneIdx[i] = Found ? *Found : INDEX_NONE;
		}
		GridCache->ExtraSceneIndices.Reset();
		static const FName sLandVF(TEXT("FLandscapeVertexFactory"));
		static const FName sLandFixVF(TEXT("FLandscapeFixedGridVertexFactory"));
		static const FName sLandXYVF(TEXT("FLandscapeXYOffsetVertexFactory"));
		for (int32 p = 0; p < TotalScenePrims; ++p)
		{
			const FPrimitiveSceneInfo* ScenePI = Scene->Primitives[p];
			if (!ScenePI || !ScenePI->Proxy || ScenePI->StaticMeshes.IsEmpty())
			{
				continue;
			}
			if (CoveredIds.Contains(ScenePI->PrimitiveComponentId.PrimIDValue))
			{
				continue;
			}
			if (bSkipLandscapeInRaster && ScenePI->StaticMeshes[0].VertexFactory && ScenePI->StaticMeshes[0].VertexFactory->GetType())
			{
				const FName VFN = ScenePI->StaticMeshes[0].VertexFactory->GetType()->GetFName();
				if (VFN == sLandVF || VFN == sLandFixVF || VFN == sLandXYVF)
				{
					continue;
				}
			}
			GridCache->ExtraSceneIndices.Add(p);
		}
		GridCache->VisitGen.SetNumZeroed(RtStaticPrimGrid->PrimIds.Num());
		GridCache->CurrentGen = 0u;
		GridCache->BuiltVersion = RtStaticPrimGrid->Version;
		GridCache->BuiltScenePrimCount = TotalScenePrims;
	};
	if (bUseRtSpatialGrid && (GridCache->BuiltVersion != RtStaticPrimGrid->Version || GridCache->BuiltScenePrimCount != TotalScenePrims))
	{
		SyncRtSpatialGridCache();
	}

	// Spec 027 (Pack 20-C): Resolve overlapping GPU HISM entries (VB/IB/IndexCount) BEFORE HwVoxelize3AxisRaster so we skip them in raster!
	struct FResolvedGpuHismDraw
	{
		const FBrickGIGpuHismEntry* Entry = nullptr;
		FRHIBuffer* PositionVB = nullptr;
		uint32 PositionVBOffset = 0u;
		FRHIVertexDeclaration* PositionDecl = nullptr;
		FRHIBuffer* IndexBuffer = nullptr;
		uint32 FirstIndex = 0u;
		uint32 IndexCount = 0u;
		int32 BaseVertexIndex = 0;
	};
	TArray<FResolvedGpuHismDraw> ActiveGpuHismDraws;
	TSet<uint32> GpuHismHandledPrimIds;
	if (bUseGpuHismCull)
	{
		// Build quick PrimId lookup only for the handful of HISM entries
		TMap<uint32, int32> HismPrimToSceneIdx;
		HismPrimToSceneIdx.Reserve(GpuHismEntries->Num());
		for (const FBrickGIGpuHismEntry& HE : *GpuHismEntries)
		{
			if (HE.PrimId != 0u && HE.NumInstances > 0 && HE.InstanceBuffer != nullptr && HE.WorldBounds.Intersect(UnionBox))
			{
				HismPrimToSceneIdx.Add(HE.PrimId, INDEX_NONE);
			}
		}
		if (!HismPrimToSceneIdx.IsEmpty())
		{
			// First try O(1) lookup via GridCache if available
			int32 Remaining = HismPrimToSceneIdx.Num();
			if (bUseRtSpatialGrid && GridCache->GridEntryToSceneIdx.Num() == RtStaticPrimGrid->PrimIds.Num())
			{
				for (int32 gi = 0; gi < RtStaticPrimGrid->PrimIds.Num() && Remaining > 0; ++gi)
				{
					if (int32* Slot = HismPrimToSceneIdx.Find(RtStaticPrimGrid->PrimIds[gi]))
					{
						const int32 SIdx = GridCache->GridEntryToSceneIdx[gi];
						if (SIdx >= 0 && SIdx < TotalScenePrims && Scene->Primitives[SIdx] && Scene->Primitives[SIdx]->PrimitiveComponentId.PrimIDValue == RtStaticPrimGrid->PrimIds[gi])
						{
							*Slot = SIdx;
							--Remaining;
						}
					}
				}
			}
			for (int32 p = 0; p < TotalScenePrims && Remaining > 0; ++p)
			{
				if (const FPrimitiveSceneInfo* ScenePI = Scene->Primitives[p])
				{
					if (int32* Slot = HismPrimToSceneIdx.Find(ScenePI->PrimitiveComponentId.PrimIDValue))
					{
						if (*Slot == INDEX_NONE)
						{
							*Slot = p;
							--Remaining;
						}
					}
				}
			}
			for (const FBrickGIGpuHismEntry& HE : *GpuHismEntries)
			{
				const int32* FoundIdx = HismPrimToSceneIdx.Find(HE.PrimId);
				if (!FoundIdx || *FoundIdx == INDEX_NONE)
				{
					continue;
				}
				const FPrimitiveSceneInfo* ScenePI = Scene->Primitives[*FoundIdx];
				if (!ScenePI || !ScenePI->Proxy)
				{
					continue;
				}
				const int32 FirstLOD = ScenePI->Proxy->GetCurrentFirstLODIdx_RenderThread();
				FResolvedGpuHismDraw Draw;
				Draw.Entry = &HE;

				// Primary path: resolve coarsest resident LOD directly from FStaticMeshRenderData
				// (works for ALL non-RVT UHierarchicalInstancedStaticMeshComponent whose ScenePI->StaticMeshes is empty!)
				if (HE.StaticMeshRenderData && !HE.StaticMeshRenderData->LODResources.IsEmpty() && GBrickHismPosOnlyVertexDecl.VertexDeclarationRHI.IsValid())
				{
					const int32 NumLODs = HE.StaticMeshRenderData->LODResources.Num();
					for (int32 LodIdx = NumLODs - 1; LodIdx >= FMath::Max(0, FirstLOD); --LodIdx)
					{
						const FStaticMeshLODResources& LODRes = HE.StaticMeshRenderData->LODResources[LodIdx];
						const FRHIBuffer* PosVB = LODRes.VertexBuffers.PositionVertexBuffer.VertexBufferRHI.GetReference();
						const FRHIBuffer* IdxBuf = LODRes.IndexBuffer.IndexBufferRHI.GetReference();
						const uint32 NumIndices = uint32(LODRes.IndexBuffer.GetNumIndices());
						if (PosVB && IdxBuf && NumIndices > 0u)
						{
							Draw.PositionVB = const_cast<FRHIBuffer*>(PosVB);
							Draw.PositionVBOffset = 0u;
							Draw.PositionDecl = GBrickHismPosOnlyVertexDecl.VertexDeclarationRHI;
							Draw.IndexBuffer = const_cast<FRHIBuffer*>(IdxBuf);
							Draw.FirstIndex = 0u;
							Draw.IndexCount = NumIndices;
							Draw.BaseVertexIndex = 0;
							break;
						}
					}
				}

				// Fallback path: resolve from ScenePI->StaticMeshes if RenderData path did not populate
				if (Draw.IndexCount == 0u && !ScenePI->StaticMeshes.IsEmpty())
				{
					int32 BestBatchIdx = 0;
					int32 BestLOD = -1;
					for (int32 mi = 0; mi < ScenePI->StaticMeshes.Num(); ++mi)
					{
						const int32 BLOD = ScenePI->StaticMeshRelevances[mi].GetLODIndex();
						if (BLOD >= FirstLOD && BLOD > BestLOD)
						{
							BestLOD = BLOD;
							BestBatchIdx = mi;
						}
					}
					const FStaticMeshBatch& Batch = ScenePI->StaticMeshes[BestBatchIdx];
					if (Batch.VertexFactory && !Batch.Elements.IsEmpty() && Batch.Elements[0].IndexBuffer && Batch.Elements[0].IndexBuffer->IndexBufferRHI.IsValid())
					{
						FVertexInputStreamArray PosStreams;
						Batch.VertexFactory->GetStreams(Scene->GetFeatureLevel(), EVertexInputStreamType::PositionOnly, PosStreams);
						FRHIVertexDeclaration* PosDecl = Batch.VertexFactory->GetDeclaration(EVertexInputStreamType::PositionOnly);
						if (!PosStreams.IsEmpty() && PosStreams[0].VertexBuffer && PosDecl)
						{
							Draw.PositionVB = PosStreams[0].VertexBuffer;
							Draw.PositionVBOffset = PosStreams[0].Offset;
							Draw.PositionDecl = PosDecl;
							Draw.IndexBuffer = Batch.Elements[0].IndexBuffer->IndexBufferRHI;
							Draw.FirstIndex = Batch.Elements[0].FirstIndex;
							Draw.IndexCount = Batch.Elements[0].NumPrimitives * 3u;
							Draw.BaseVertexIndex = int32(Batch.Elements[0].BaseVertexIndex);
						}
					}
				}

				if (Draw.IndexCount > 0u)
				{
					ActiveGpuHismDraws.Add(Draw);
					GpuHismHandledPrimIds.Add(HE.PrimId);
				}
			}
		}
	}

	// Build local list of scene primitive indices to scan inside HwVoxelize3AxisRaster via 32x32 XY spatial grid (Spec 027 Pack 20-B)
	TArray<int32> LocalCellSceneIndices;
	bool bUseSpatialIndexList = false;
	if (bUseRtSpatialGrid && GridCache->GridEntryToSceneIdx.Num() == RtStaticPrimGrid->PrimIds.Num())
	{
		if (++GridCache->CurrentGen == 0u)
		{
			FMemory::Memzero(GridCache->VisitGen.GetData(), GridCache->VisitGen.Num() * sizeof(uint32));
			GridCache->CurrentGen = 1u;
		}
		const int32 GDim = RtStaticPrimGrid->GridDim;
		auto ClampG = [GDim](double V) -> int32 { return FMath::Clamp(FMath::FloorToInt(V), 0, GDim - 1); };
		const int32 X0 = ClampG((UnionBox.Min.X - RtStaticPrimGrid->MinXY.X) * RtStaticPrimGrid->InvCellXY.X);
		const int32 X1 = ClampG((UnionBox.Max.X - RtStaticPrimGrid->MinXY.X) * RtStaticPrimGrid->InvCellXY.X);
		const int32 Y0 = ClampG((UnionBox.Min.Y - RtStaticPrimGrid->MinXY.Y) * RtStaticPrimGrid->InvCellXY.Y);
		const int32 Y1 = ClampG((UnionBox.Max.Y - RtStaticPrimGrid->MinXY.Y) * RtStaticPrimGrid->InvCellXY.Y);
		bool bCacheValid = true;
		LocalCellSceneIndices.Reserve(256);
		for (int32 y = Y0; y <= Y1 && bCacheValid; ++y)
		{
			const int32 Row = y * GDim;
			for (int32 x = X0; x <= X1 && bCacheValid; ++x)
			{
				const int32 Cell = Row + x;
				const int32 Start = RtStaticPrimGrid->CellHeads[Cell];
				const int32 End = RtStaticPrimGrid->CellHeads[Cell + 1];
				for (int32 k = Start; k < End; ++k)
				{
					const int32 GIdx = RtStaticPrimGrid->CellIndices[k];
					if (GridCache->VisitGen[GIdx] == GridCache->CurrentGen)
					{
						continue;
					}
					GridCache->VisitGen[GIdx] = GridCache->CurrentGen;
					const int32 SIdx = GridCache->GridEntryToSceneIdx[GIdx];
					if (SIdx == INDEX_NONE)
					{
						continue;
					}
					if (SIdx >= TotalScenePrims || !Scene->Primitives[SIdx] || Scene->Primitives[SIdx]->PrimitiveComponentId.PrimIDValue != RtStaticPrimGrid->PrimIds[GIdx])
					{
						bCacheValid = false;
						break;
					}
					LocalCellSceneIndices.Add(SIdx);
				}
			}
		}
		if (bCacheValid)
		{
			for (int32 ExtraIdx : GridCache->ExtraSceneIndices)
			{
				if (ExtraIdx >= 0 && ExtraIdx < TotalScenePrims)
				{
					LocalCellSceneIndices.Add(ExtraIdx);
				}
			}
			bUseSpatialIndexList = true;
		}
		else
		{
			// Scene->Primitives shifted via RemoveAtSwap: re-sync once and fall back cleanly for this frame
			SyncRtSpatialGridCache();
		}
	}

	AddSimpleMeshPass(
		GraphBuilder,
		PassParams,
		Scene,
		ViewInfo,
		nullptr,
		RDG_EVENT_NAME("HwVoxelize3AxisRaster"),
		RasterRect,
		ERDGPassFlags::Raster | ERDGPassFlags::NeverMerge,
		[Scene, &ViewInfo, DispatchBricks, BrickBoxes = MoveTemp(BrickBoxes), UnionBox, WorldOriginCm, NearWorldOriginCm, PreViewTrans, BrickSizeCm, NearBrickSizeCm, NearBrickStartIndex, MinVoxelSizeCm, bDominantAxis, bPerBrickFilter, bSkipLandscapeInRaster, bUseSpatialIndexList, LocalCellSceneIndices = MoveTemp(LocalCellSceneIndices), GpuHismHandledPrimIds = MoveTemp(GpuHismHandledPrimIds), LocalLargeProxyIds = MoveTemp(LocalLargeProxyIds), LocalBrickBigMasks = MoveTemp(LocalBrickBigMasks), OriginGlobalBrick, OutFallbackGlobalBricks](FDynamicPassMeshDrawListContext* DynamicMeshPassContext)
		{
			static const auto* CVarCpuProf = IConsoleManager::Get().FindTConsoleVariableDataInt(TEXT("r.BrickGI.CpuProfile"));
			const bool bCpuProf = (CVarCpuProf && CVarCpuProf->GetValueOnRenderThread() != 0);
			const uint64 T_Lam0 = bCpuProf ? FPlatformTime::Cycles64() : 0;
			FBrickHwVoxelMeshProcessor Processor(Scene, Scene->GetFeatureLevel(), &ViewInfo, DynamicMeshPassContext);

			// Spec 021 (Pack 14): Map tracked large-proxy FPrimitiveComponentId -> bit index [0..63] once per pass
			TMap<uint32, int32> LargeProxyBitMap;
			if (bPerBrickFilter)
			{
				LargeProxyBitMap.Reserve(LocalLargeProxyIds.Num());
				for (int32 Bit = 0; Bit < LocalLargeProxyIds.Num() && Bit < BrickGIConstants::MaxLargeProxies; ++Bit)
				{
					LargeProxyBitMap.Add(LocalLargeProxyIds[Bit], Bit);
				}
			}

			// Spec 021 + 024 + 025 (P0-1): Exact per-brick AABB pre-filter + 32-bit BrickHitMask BEFORE chasing PrimInfo/ResolveVoxelMeshBatch!
			struct FCandidatePrimEntry
			{
				const FPrimitiveSceneInfo* PrimInfo = nullptr;
				FBox CachedBox;
				uint32 BrickHitMask = ~0u;
				uint32 AxisMask = 7u;
				int32 BigProxyBitIndex = -1;
				int32 ResolvedStart = 0;
				int32 ResolvedCount = 0;
			};

			TArray<FCandidatePrimEntry> CandidatePrims;
			TArray<FBrickHwVoxelMeshProcessor::FResolvedVoxelBatch> ResolvedBatches;
			// Spec 026 (P0-3A): Per-pass (MaterialRenderProxy, VFType) shader resolution cache (eliminates redundant TryGetShaders across shared materials!)
			using FMatVFKey = TPair<const FMaterialRenderProxy*, const FVertexFactoryType*>;
			struct FCachedResolvedShader
			{
				bool bValid = false;
				FBrickHwVoxelMeshProcessor::FResolvedVoxelBatch Batch;
			};
			TMap<FMatVFKey, FCachedResolvedShader, TInlineSetAllocator<32>> ShaderResolveCache;
			static const FName NameLandscapeVF(TEXT("FLandscapeVertexFactory"));
			static const FName NameLandscapeFixedGridVF(TEXT("FLandscapeFixedGridVertexFactory"));
			static const FName NameLandscapeXYOffsetVF(TEXT("FLandscapeXYOffsetVertexFactory"));
			static const FName NameISMVF(TEXT("FInstancedStaticMeshVertexFactory"));

			const int32 NumDispatchBricksInt = BrickBoxes.Num();
			const bool bUseBrickHitMask = (NumDispatchBricksInt <= 32);
			const int32 NumPrims = bUseSpatialIndexList ? LocalCellSceneIndices.Num() : Scene->Primitives.Num();
			// Spec 027 (P0-3): Fast center-extent AABB rejection on PrimitiveBounds (avoids 6K+ FBox constructions!)
			const FVector UnionCenter = UnionBox.GetCenter();
			const FVector UnionExtent = UnionBox.GetExtent();
			const double UCX = UnionCenter.X, UCY = UnionCenter.Y, UCZ = UnionCenter.Z;
			const double UEX = UnionExtent.X, UEY = UnionExtent.Y, UEZ = UnionExtent.Z;
			CandidatePrims.Reserve(FMath::Min(NumPrims, 128));
			ResolvedBatches.Reserve(FMath::Min(NumPrims * 2, 256));
			for (int32 Iter = 0; Iter < NumPrims; ++Iter)
			{
				const int32 PrimIdx = bUseSpatialIndexList ? LocalCellSceneIndices[Iter] : Iter;
				const FBoxSphereBounds& Bounds = Scene->PrimitiveBounds[PrimIdx].BoxSphereBounds;
				if (FMath::Abs(Bounds.Origin.X - UCX) > (Bounds.BoxExtent.X + UEX) ||
				    FMath::Abs(Bounds.Origin.Y - UCY) > (Bounds.BoxExtent.Y + UEY) ||
				    FMath::Abs(Bounds.Origin.Z - UCZ) > (Bounds.BoxExtent.Z + UEZ))
				{
					continue;
				}
				const FBox PrimBox = Bounds.GetBox();
				// Spec 025 (P0-1): Exact per-brick AABB mask BEFORE chasing PrimInfo/Proxy/TryGetShaders (eliminates scattered UnionBox false positives!)
				uint32 BrickHitMask = ~0u;
				if (bUseBrickHitMask)
				{
					BrickHitMask = 0u;
					for (int32 bi = 0; bi < NumDispatchBricksInt; ++bi)
					{
						if (PrimBox.Intersect(BrickBoxes[bi]))
						{
							BrickHitMask |= (1u << uint32(bi));
						}
					}
					if (BrickHitMask == 0u)
					{
						continue;
					}
				}
				const FPrimitiveSceneInfo* PrimInfo = Scene->Primitives[PrimIdx];
				if (PrimInfo && !GpuHismHandledPrimIds.IsEmpty() && GpuHismHandledPrimIds.Contains(PrimInfo->PrimitiveComponentId.PrimIDValue))
				{
					continue; // Spec 027 (Pack 20-C): Handled by GPU-Driven BrickHismCullCS + single DrawIndexedIndirect!
				}
				if (!PrimInfo || !PrimInfo->Proxy || PrimInfo->StaticMeshes.IsEmpty())
				{
					continue;
				}
				// Spec 019 + 020: Allow large outdoor Landscape & ISM/HISM foliage components (up to 2 km extent) while still skipping sky spheres
				const FName VFName = (PrimInfo->StaticMeshes[0].VertexFactory && PrimInfo->StaticMeshes[0].VertexFactory->GetType())
					? PrimInfo->StaticMeshes[0].VertexFactory->GetType()->GetFName()
					: NAME_None;
				const bool bIsLandscapeVF =
					VFName == NameLandscapeVF ||
					VFName == NameLandscapeFixedGridVF ||
					VFName == NameLandscapeXYOffsetVF;
				if (bSkipLandscapeInRaster && bIsLandscapeVF)
				{
					continue; // Spec 027: Handled by 1-Dispatch FBrickTerrainVoxelizeCS!
				}
				const bool bIsLargeWorldProxy =
					bIsLandscapeVF ||
					VFName == NameISMVF ||
					PrimInfo->Proxy->SupportsInstanceDataBuffer();
				if (Bounds.BoxExtent.GetMax() > (bIsLargeWorldProxy ? 200000.0 : 20000.0))
				{
					continue; // Skip sky sphere / huge background shell
				}
				if (!PrimInfo->Proxy->ShouldRenderInMainPass() || !PrimInfo->Proxy->IsShown(&ViewInfo))
				{
					continue;
				}

				// Spec 024 (Pack 17): Use coarsest available LOD (MaxAvailLOD) for 25-50cm voxelization -> fewer sections & vertices!
				const FPrimitiveSceneProxy* Proxy = PrimInfo->Proxy;
				const int32 FirstLODIdx = Proxy->GetCurrentFirstLODIdx_RenderThread();
				int32 TargetLODIdx = FirstLODIdx;
				for (int32 MIdx = 0; MIdx < PrimInfo->StaticMeshes.Num(); ++MIdx)
				{
					const int32 BatchLOD = PrimInfo->StaticMeshRelevances[MIdx].GetLODIndex();
					if (BatchLOD >= FirstLODIdx && BatchLOD > TargetLODIdx)
					{
						TargetLODIdx = BatchLOD;
					}
				}

				// Spec 024 + 026 (P0-3A): Pre-resolve shaders with per-pass (MaterialRenderProxy, VFType) cache!
				const int32 ResolvedStart = ResolvedBatches.Num();
				for (int32 MIdx = 0; MIdx < PrimInfo->StaticMeshes.Num(); ++MIdx)
				{
					if (PrimInfo->StaticMeshRelevances[MIdx].GetLODIndex() != TargetLODIdx)
					{
						continue;
					}
					const FStaticMeshBatch& SM = PrimInfo->StaticMeshes[MIdx];
					if (!SM.bUseForMaterial || !SM.VertexFactory || !SM.MaterialRenderProxy)
					{
						continue;
					}
					const FMatVFKey CacheKey(SM.MaterialRenderProxy, SM.VertexFactory->GetType());
					if (const FCachedResolvedShader* Cached = ShaderResolveCache.Find(CacheKey))
					{
						if (Cached->bValid)
						{
							FBrickHwVoxelMeshProcessor::FResolvedVoxelBatch Copy = Cached->Batch;
							Copy.MeshIdx = MIdx;
							ResolvedBatches.Add(Copy);
						}
					}
					else
					{
						FCachedResolvedShader NewEntry;
						NewEntry.bValid = Processor.ResolveVoxelMeshBatch(SM, MIdx, NewEntry.Batch);
						ShaderResolveCache.Add(CacheKey, NewEntry);
						if (NewEntry.bValid)
						{
							ResolvedBatches.Add(NewEntry.Batch);
						}
					}
				}
				const int32 ResolvedCount = ResolvedBatches.Num() - ResolvedStart;
				if (ResolvedCount == 0)
				{
					continue;
				}

				// Spec 016 + 021 + 024: Slab/wall & Landscape dominant-axis pruning (-67% redundant orthogonal draws!)
				uint32 AxisMask = 7u;
				if (bDominantAxis)
				{
					if (bIsLandscapeVF)
					{
						AxisMask = 4u;
					}
					else
					{
						const FVector Ext = Bounds.BoxExtent;
						const double ThinThresh = double(MinVoxelSizeCm) * 0.65;
						if (Ext.X < ThinThresh && Ext.X < 0.14 * FMath::Min(Ext.Y, Ext.Z))      { AxisMask = 1u; }
						else if (Ext.Y < ThinThresh && Ext.Y < 0.14 * FMath::Min(Ext.X, Ext.Z)) { AxisMask = 2u; }
						else if (Ext.Z < ThinThresh && Ext.Z < 0.14 * FMath::Min(Ext.X, Ext.Y)) { AxisMask = 4u; }
					}
				}

				int32 BigBit = -1;
				if (bPerBrickFilter && bIsLargeWorldProxy)
				{
					if (const int32* FoundBit = LargeProxyBitMap.Find(PrimInfo->PrimitiveComponentId.PrimIDValue))
					{
						BigBit = *FoundBit;
					}
				}

				FCandidatePrimEntry Entry;
				Entry.PrimInfo = PrimInfo;
				Entry.CachedBox = PrimBox;
				Entry.BrickHitMask = BrickHitMask;
				Entry.AxisMask = AxisMask;
				Entry.BigProxyBitIndex = BigBit;
				Entry.ResolvedStart = ResolvedStart;
				Entry.ResolvedCount = ResolvedCount;
				CandidatePrims.Add(Entry);
			}
			const uint64 T_AfterScan = bCpuProf ? FPlatformTime::Cycles64() : 0;
			uint32 SubmittedDraws = 0;

			for (int32 BrickIdx = 0; BrickIdx < DispatchBricks.Num(); ++BrickIdx)
			{
				const FBrickGIDispatchBrickGPU& Cmd = DispatchBricks[BrickIdx];
				const bool bIsNear = (uint32(BrickIdx) >= NearBrickStartIndex);
				const FVector3f& CurOrigin = bIsNear ? NearWorldOriginCm : WorldOriginCm;
				const float CurBrickSizeCm = bIsNear ? NearBrickSizeCm : BrickSizeCm;
				const FBox& BrickBox = BrickBoxes[BrickIdx];
				const uint32 BrickBit = bUseBrickHitMask ? (1u << uint32(BrickIdx)) : 0u;
				const uint64 BrickBigMask = bPerBrickFilter ? LocalBrickBigMasks[BrickIdx] : ~0ull;
				const FVector3f BrickOriginTranslatedCm(
					CurOrigin.X + float(Cmd.BrickCoord.X) * CurBrickSizeCm + PreViewTrans.X,
					CurOrigin.Y + float(Cmd.BrickCoord.Y) * CurBrickSizeCm + PreViewTrans.Y,
					CurOrigin.Z + float(Cmd.BrickCoord.Z) * CurBrickSizeCm + PreViewTrans.Z);
				bool bBrickUsedFallback = false;

				for (const FCandidatePrimEntry& Entry : CandidatePrims)
				{
					// Spec 025 (P0-1): Single bit-test replaces per-brick AABB intersection!
					if (bUseBrickHitMask)
					{
						if ((Entry.BrickHitMask & BrickBit) == 0u)
						{
							continue;
						}
					}
					else if (!Entry.CachedBox.Intersect(BrickBox))
					{
						continue;
					}

					// Spec 021 (Pack 14): O(1) exact GameThread CSR / HeightBand filter skips non-intersecting HISM/ISM & Landscape quadrants!
					if (Entry.BigProxyBitIndex >= 0 && (BrickBigMask & (1ull << uint32(Entry.BigProxyBitIndex))) == 0ull)
					{
						continue;
					}

					const FPrimitiveSceneInfo* PrimInfo = Entry.PrimInfo;
					const FPrimitiveSceneProxy* Proxy = PrimInfo->Proxy;

					for (int32 r = 0; r < Entry.ResolvedCount; ++r)
					{
						const FBrickHwVoxelMeshProcessor::FResolvedVoxelBatch& Resolved = ResolvedBatches[Entry.ResolvedStart + r];
						const FStaticMeshBatch& StaticMesh = PrimInfo->StaticMeshes[Resolved.MeshIdx];
						if (Resolved.bUsedFallback)
						{
							bBrickUsedFallback = true;
						}
						// Submit active orthogonal axes (X, Y, Z) with zero Geometry Shader!
						for (uint32 Axis = 0u; Axis < 3u; ++Axis)
						{
							if ((Entry.AxisMask & (1u << Axis)) == 0u)
							{
								continue;
							}
							Processor.AddPreResolvedVoxelMeshBatch(
								StaticMesh,
								Resolved,
								Proxy,
								BrickOriginTranslatedCm,
								CurBrickSizeCm,
								uint32(BrickIdx),
								Axis);
							++SubmittedDraws;
						}
					}
				}

				if (!bIsNear && bBrickUsedFallback && OutFallbackGlobalBricks)
				{
					OutFallbackGlobalBricks->AddUnique(OriginGlobalBrick + Cmd.BrickCoord);
				}
			}
			if (bCpuProf)
			{
				const uint64 T_LamEnd = FPlatformTime::Cycles64();
				static uint32 VoxProfN = 0;
				static double AccLam = 0.0, AccScan = 0.0, AccBuild = 0.0, MaxLam = 0.0;
				static uint64 AccDraws = 0, AccCands = 0, AccPrims = 0;
				const double LamMs = FPlatformTime::ToMilliseconds64(T_LamEnd - T_Lam0);
				AccLam   += LamMs;
				AccScan  += FPlatformTime::ToMilliseconds64(T_AfterScan - T_Lam0);
				AccBuild += FPlatformTime::ToMilliseconds64(T_LamEnd - T_AfterScan);
				MaxLam    = FMath::Max(MaxLam, LamMs);
				AccDraws += SubmittedDraws;
				AccCands += CandidatePrims.Num();
				AccPrims += NumPrims;
				if (++VoxProfN >= 40)
				{
					const double Inv = 1.0 / double(VoxProfN);
					UE_LOG(LogTemp, Display, TEXT("BRICKGI_HWVOX_PROF n=%u total=%.3f (max=%.3f) primScan=%.3f buildCmds=%.3f ms | avgPrims=%.0f avgCands=%.1f avgDraws=%.1f"),
						VoxProfN, AccLam * Inv, MaxLam, AccScan * Inv, AccBuild * Inv, double(AccPrims) * Inv, double(AccCands) * Inv, double(AccDraws) * Inv);
					VoxProfN = 0; AccLam = AccScan = AccBuild = MaxLam = 0.0; AccDraws = AccCands = AccPrims = 0;
				}
			}
		});

	// Spec 027 (Pack 20): GPU-Driven 1-Dispatch Terrain Voxelizer (replaces 256+ LandscapeComponent raster draws!)
	if (GpuTerrainParams != nullptr && GpuTerrainParams->HeightTex != nullptr && GpuTerrainParams->AlbedoTex != nullptr && GpuTerrainParams->Dim > 0)
	{
		TArray<FVector4f> BrickOriginVoxelSizes;
		BrickOriginVoxelSizes.SetNumUninitialized(int32(NumDispatchBricks));
		for (uint32 bi = 0u; bi < NumDispatchBricks; ++bi)
		{
			const FBrickGIDispatchBrickGPU& Cmd = DispatchBricks[int32(bi)];
			const bool bIsNear = (bi >= NearBrickStartIndex);
			const FVector3f& Orig = bIsNear ? NearWorldOriginCm : WorldOriginCm;
			const float CurBrickCm = bIsNear ? NearBrickSizeCm : BrickSizeCm;
			const float CurVoxCm   = bIsNear ? EffectiveNearVoxelCm : VoxelSizeCm;
			BrickOriginVoxelSizes[int32(bi)] = FVector4f(
				Orig.X + float(Cmd.BrickCoord.X) * CurBrickCm,
				Orig.Y + float(Cmd.BrickCoord.Y) * CurBrickCm,
				Orig.Z + float(Cmd.BrickCoord.Z) * CurBrickCm,
				CurVoxCm);
		}
		FRDGBufferRef BrickOriginBuf = CreateStructuredBuffer(
			GraphBuilder, TEXT("BrickGI.TerrainBrickOrigins"),
			sizeof(FVector4f), NumDispatchBricks,
			BrickOriginVoxelSizes.GetData(), NumDispatchBricks * sizeof(FVector4f));

		const float SafeSizeX = FMath::Max(GpuTerrainParams->WorldSizeCm.X, 1.0f);
		const float SafeSizeY = FMath::Max(GpuTerrainParams->WorldSizeCm.Y, 1.0f);
		const float InvDim = 1.0f / float(FMath::Max(GpuTerrainParams->Dim, 1));

		FGlobalShaderMap* ShaderMap = GetGlobalShaderMap(ViewInfo.GetFeatureLevel());
		auto* TerrainParams = GraphBuilder.AllocParameters<FBrickTerrainVoxelizeCS::FParameters>();
		TerrainParams->BrickOriginAndVoxelSize = GraphBuilder.CreateSRV(BrickOriginBuf);
		TerrainParams->TerrainHeightTex        = GpuTerrainParams->HeightTex;
		TerrainParams->TerrainAlbedoTex        = GpuTerrainParams->AlbedoTex;
		TerrainParams->TerrainSampler          = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		TerrainParams->TerrainWorldMinCm       = GpuTerrainParams->WorldMinCm;
		TerrainParams->TerrainInvWorldSizeCm   = FVector2f(1.0f / SafeSizeX, 1.0f / SafeSizeY);
		TerrainParams->TerrainTexelSizeUv      = FVector2f(InvDim, InvDim);
		TerrainParams->TerrainTexelWorldStepCm = FVector2f(SafeSizeX * InvDim, SafeSizeY * InvDim);
		TerrainParams->NumDispatchBricks       = NumDispatchBricks;
		TerrainParams->RWTempVoxelAccum        = GraphBuilder.CreateUAV(TempVoxelAccumBuf, PF_R32_UINT);
		TShaderMapRef<FBrickTerrainVoxelizeCS> TerrainCS(ShaderMap);
		FComputeShaderUtils::AddPass(
			GraphBuilder,
			RDG_EVENT_NAME("BrickTerrainVoxelizeCS"),
			TerrainCS,
			TerrainParams,
			FIntVector(int32(NumDispatchBricks), 1, 1));
	}

	// Spec 027 (Pack 20-C): GPU-Driven Brick-Bounds HISM/ISM Instance Culling + Single DrawIndexedIndirect 3-Axis Raster
	if (!ActiveGpuHismDraws.IsEmpty())
	{
		TArray<FVector4f> BrickOriginBrickSizes;
		BrickOriginBrickSizes.SetNumUninitialized(int32(NumDispatchBricks));
		for (uint32 bi = 0u; bi < NumDispatchBricks; ++bi)
		{
			const FBrickGIDispatchBrickGPU& Cmd = DispatchBricks[int32(bi)];
			const bool bIsNear = (bi >= NearBrickStartIndex);
			const FVector3f& Orig = bIsNear ? NearWorldOriginCm : WorldOriginCm;
			const float CurBrickCm = bIsNear ? NearBrickSizeCm : BrickSizeCm;
			BrickOriginBrickSizes[int32(bi)] = FVector4f(
				Orig.X + float(Cmd.BrickCoord.X) * CurBrickCm,
				Orig.Y + float(Cmd.BrickCoord.Y) * CurBrickCm,
				Orig.Z + float(Cmd.BrickCoord.Z) * CurBrickCm,
				CurBrickCm);
		}
		FRDGBufferRef HismBricksBuf = CreateStructuredBuffer(
			GraphBuilder, TEXT("BrickGI.HismDispatchBricks"),
			sizeof(FVector4f), NumDispatchBricks,
			BrickOriginBrickSizes.GetData(), NumDispatchBricks * sizeof(FVector4f));
		FRDGBufferSRVRef HismBricksSRV = GraphBuilder.CreateSRV(HismBricksBuf);

		FGlobalShaderMap* ShaderMap = GetGlobalShaderMap(ViewInfo.GetFeatureLevel());
		TShaderMapRef<FBrickHismCullCS> CullCS(ShaderMap);
		TShaderMapRef<FBrickHismVoxelizeVS> HismVS(ShaderMap);
		TShaderMapRef<FBrickHismVoxelizePS> HismPS(ShaderMap);

		struct FCulledGpuHismItem
		{
			FResolvedGpuHismDraw Draw;
			FRDGBufferSRVRef     InstSRV = nullptr;
			FRDGBufferSRVRef     VisiblePairsSRV = nullptr;
			FRDGBufferRef        IndirectArgsBuf = nullptr;
			uint32               MaxVisiblePairs = 64u;
		};
		TArray<FCulledGpuHismItem> CulledItems;
		CulledItems.Reserve(ActiveGpuHismDraws.Num());

		// Pass A: Dispatch all BrickHismCullCS passes back-to-back before opening the single shared Raster RenderPass
		for (const FResolvedGpuHismDraw& HDraw : ActiveGpuHismDraws)
		{
			const FBrickGIGpuHismEntry& HE = *HDraw.Entry;
			const uint32 MaxVisiblePairs = FMath::Clamp(uint32(HE.NumInstances) * 3u, 64u, 65536u);

			FRHIDrawIndexedIndirectParameters InitArgs;
			InitArgs.IndexCountPerInstance = HDraw.IndexCount;
			InitArgs.InstanceCount = 0u;
			InitArgs.StartIndexLocation = HDraw.FirstIndex;
			InitArgs.BaseVertexLocation = HDraw.BaseVertexIndex;
			InitArgs.StartInstanceLocation = 0u;

			FRDGBufferRef IndirectArgsBuf = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateIndirectDesc<FRHIDrawIndexedIndirectParameters>(1),
				TEXT("BrickGI.HismIndirectArgs"));
			GraphBuilder.QueueBufferUpload(IndirectArgsBuf, &InitArgs, sizeof(InitArgs), ERDGInitialDataFlags::None);

			FRDGBufferRef VisiblePairsBuf = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateStructuredDesc(sizeof(uint32), MaxVisiblePairs),
				TEXT("BrickGI.HismVisiblePairs"));

			FRDGBufferSRVRef InstSRV = GraphBuilder.CreateSRV(HE.InstanceBuffer);

			auto* CullParams = GraphBuilder.AllocParameters<FBrickHismCullCS::FParameters>();
			CullParams->InInstances       = InstSRV;
			CullParams->InBricks          = HismBricksSRV;
			CullParams->NumInstances      = uint32(HE.NumInstances);
			CullParams->NumDispatchBricks = NumDispatchBricks;
			CullParams->MaxVisiblePairs   = MaxVisiblePairs;
			CullParams->RWVisiblePairs    = GraphBuilder.CreateUAV(VisiblePairsBuf);
			CullParams->RWIndirectArgs    = GraphBuilder.CreateUAV(IndirectArgsBuf, PF_R32_UINT);

			FComputeShaderUtils::AddPass(
				GraphBuilder,
				RDG_EVENT_NAME("BrickHismCullCS"),
				CullCS,
				CullParams,
				FIntVector(FMath::DivideAndRoundUp(HE.NumInstances, 64), 1, 1));

			FCulledGpuHismItem Item;
			Item.Draw            = HDraw;
			Item.InstSRV         = InstSRV;
			Item.VisiblePairsSRV = GraphBuilder.CreateSRV(VisiblePairsBuf);
			Item.IndirectArgsBuf = IndirectArgsBuf;
			Item.MaxVisiblePairs = MaxVisiblePairs;
			CulledItems.Add(Item);
		}

		// Pass B (Spec 027 Pack 20-D): Batch up to 8 GPU HISMs into ONE shared Raster RenderPass (eliminates N TBDR RenderPass/UAV barriers!)
		FRDGBufferUAVRef SharedAccumUAV = GraphBuilder.CreateUAV(TempVoxelAccumBuf, PF_R32_UINT);
		const uint32 SharedVoxFlags = bDominantAxis ? 1u : 0u;
		for (int32 BatchStart = 0; BatchStart < CulledItems.Num(); BatchStart += GBrickHismMaxBatch)
		{
			const int32 BatchCount = FMath::Min(GBrickHismMaxBatch, CulledItems.Num() - BatchStart);
			auto* BatchParams = GraphBuilder.AllocParameters<FBrickHismVoxelizeIndirectBatchPassParams>();
			BatchParams->InBricks         = HismBricksSRV;
			BatchParams->RWTempVoxelAccum = SharedAccumUAV;
			BatchParams->RenderTargets[0] = FRenderTargetBinding(DummyRT, ERenderTargetLoadAction::ENoAction);

			TArray<FCulledGpuHismItem> BatchItems;
			BatchItems.Reserve(BatchCount);
			for (int32 i = 0; i < BatchCount; ++i)
			{
				const FCulledGpuHismItem& Item = CulledItems[BatchStart + i];
				BatchItems.Add(Item);
				BatchParams->InInstances[i]    = Item.InstSRV;
				BatchParams->InVisiblePairs[i] = Item.VisiblePairsSRV;
				switch (i)
				{
				case 0: BatchParams->IndirectArgs0 = Item.IndirectArgsBuf; break;
				case 1: BatchParams->IndirectArgs1 = Item.IndirectArgsBuf; break;
				case 2: BatchParams->IndirectArgs2 = Item.IndirectArgsBuf; break;
				case 3: BatchParams->IndirectArgs3 = Item.IndirectArgsBuf; break;
				case 4: BatchParams->IndirectArgs4 = Item.IndirectArgsBuf; break;
				case 5: BatchParams->IndirectArgs5 = Item.IndirectArgsBuf; break;
				case 6: BatchParams->IndirectArgs6 = Item.IndirectArgsBuf; break;
				case 7: BatchParams->IndirectArgs7 = Item.IndirectArgsBuf; break;
				default: break;
				}
			}

			GraphBuilder.AddPass(
				RDG_EVENT_NAME("BrickHismVoxelizeIndirectBatch(%d)", BatchCount),
				BatchParams,
				ERDGPassFlags::Raster | ERDGPassFlags::NeverMerge,
				[BatchParams, BatchItems = MoveTemp(BatchItems), HismVS, HismPS, RasterDim, SharedVoxFlags](FRHICommandList& RHICmdList)
				{
					RHICmdList.SetViewport(0.0f, 0.0f, 0.0f, float(RasterDim), float(RasterDim), 1.0f);
					FRHIVertexDeclaration* LastDecl = nullptr;
					for (const FCulledGpuHismItem& Item : BatchItems)
					{
						if (Item.Draw.PositionDecl != LastDecl)
						{
							FGraphicsPipelineStateInitializer GraphicsPSOInit;
							RHICmdList.ApplyCachedRenderTargets(GraphicsPSOInit);
							GraphicsPSOInit.BlendState = TStaticBlendState<CW_NONE>::GetRHI();
							GraphicsPSOInit.RasterizerState = TStaticRasterizerState<FM_Solid, CM_None>::GetRHI();
							GraphicsPSOInit.DepthStencilState = TStaticDepthStencilState<false, CF_Always>::GetRHI();
							GraphicsPSOInit.PrimitiveType = PT_TriangleList;
							GraphicsPSOInit.BoundShaderState.VertexDeclarationRHI = Item.Draw.PositionDecl;
							GraphicsPSOInit.BoundShaderState.VertexShaderRHI = HismVS.GetVertexShader();
							GraphicsPSOInit.BoundShaderState.PixelShaderRHI = HismPS.GetPixelShader();
							SetGraphicsPipelineState(RHICmdList, GraphicsPSOInit, 0);
							LastDecl = Item.Draw.PositionDecl;
						}
						FBrickHismVoxelizeVS::FParameters VSParams;
						VSParams.InInstances     = Item.InstSRV;
						VSParams.InBricks        = BatchParams->InBricks;
						VSParams.InVisiblePairs  = Item.VisiblePairsSRV;
						VSParams.MaxVisiblePairs = Item.MaxVisiblePairs;
						FBrickHismVoxelizePS::FParameters PSParams;
						PSParams.HismAlbedoAndFlags = Item.Draw.Entry->AlbedoAndFlags;
						PSParams.HismVoxFlags       = SharedVoxFlags;
						PSParams.RWTempVoxelAccum   = BatchParams->RWTempVoxelAccum;
						SetShaderParameters(RHICmdList, HismVS, HismVS.GetVertexShader(), VSParams);
						SetShaderParameters(RHICmdList, HismPS, HismPS.GetPixelShader(), PSParams);
						RHICmdList.SetStreamSource(0, Item.Draw.PositionVB, Item.Draw.PositionVBOffset);
						RHICmdList.DrawIndexedPrimitiveIndirect(Item.Draw.IndexBuffer, Item.IndirectArgsBuf->GetRHI(), 0);
					}
				});
		}
	}

	// Pack 6 P0-4: Per-voxel [numthreads(4,4,4)] resolve (6x fewer dispatches!) + 64-bit LDS TempBrickSolidMask!
	{
		FGlobalShaderMap* ShaderMap = GetGlobalShaderMap(ViewInfo.GetFeatureLevel());
		auto* ResolveParams = GraphBuilder.AllocParameters<FBrickVoxelResolveCS::FParameters>();
		ResolveParams->RWTempVoxelAccum     = GraphBuilder.CreateUAV(TempVoxelAccumBuf, PF_R32_UINT);
		ResolveParams->RWTempBrickFaces     = GraphBuilder.CreateUAV(TempBrickFacesBuf);
		ResolveParams->RWTempBrickSolidMask = GraphBuilder.CreateUAV(TempBrickSolidMaskBuf);
		ResolveParams->NumDispatchBricks    = NumDispatchBricks;
		ResolveParams->SkipEmptyWrites      = bSkipEmptyWrites ? 1u : 0u;
		ResolveParams->HwVoxDominantAxis    = bDominantAxis ? 1u : 0u;
		TShaderMapRef<FBrickVoxelResolveCS> CS(ShaderMap);
		FComputeShaderUtils::AddPass(
			GraphBuilder,
			RDG_EVENT_NAME("BrickVoxelResolve"),
			CS,
			ResolveParams,
			FIntVector(2, 2, int32(NumDispatchBricks * 2u)));
	}
}
