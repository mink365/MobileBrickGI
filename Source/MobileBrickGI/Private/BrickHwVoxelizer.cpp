#include "BrickHwVoxelizer.h"
#include "MobileBrickGI.h"
#include "BrickGIShaders.h"
#include "MeshMaterialShader.h"
#include "MeshPassProcessor.h"
#include "MeshPassProcessor.inl"
#include "SimpleMeshDrawCommandPass.h"
#include "StaticMeshBatch.h"
#include "ScenePrivate.h"
#include "SceneRendering.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "ShaderParameterStruct.h"
#include "GlobalShader.h"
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

// ============================================================================
// Public Entry Point: Single-Pass 3-Axis Hardware Rasterization + Resolve CS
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
	FRDGBufferRef PersistentHwVoxelAccumBuf)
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

	AddSimpleMeshPass(
		GraphBuilder,
		PassParams,
		Scene,
		ViewInfo,
		nullptr,
		RDG_EVENT_NAME("HwVoxelize3AxisRaster"),
		RasterRect,
		ERDGPassFlags::Raster | ERDGPassFlags::NeverMerge,
		[Scene, &ViewInfo, DispatchBricks, BrickBoxes = MoveTemp(BrickBoxes), UnionBox, WorldOriginCm, NearWorldOriginCm, PreViewTrans, BrickSizeCm, NearBrickSizeCm, NearBrickStartIndex, MinVoxelSizeCm, bDominantAxis, bPerBrickFilter, LocalLargeProxyIds = MoveTemp(LocalLargeProxyIds), LocalBrickBigMasks = MoveTemp(LocalBrickBigMasks), OriginGlobalBrick, OutFallbackGlobalBricks](FDynamicPassMeshDrawListContext* DynamicMeshPassContext)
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
			const int32 NumPrims = Scene->Primitives.Num();
			CandidatePrims.Reserve(FMath::Min(NumPrims, 128));
			ResolvedBatches.Reserve(FMath::Min(NumPrims * 2, 256));
			for (int32 PrimIdx = 0; PrimIdx < NumPrims; ++PrimIdx)
			{
				const FBoxSphereBounds& Bounds = Scene->PrimitiveBounds[PrimIdx].BoxSphereBounds;
				const FBox PrimBox = Bounds.GetBox();
				// Spec 022 (Pack 15): Cheap UnionBox AABB rejection FIRST!
				if (!PrimBox.Intersect(UnionBox))
				{
					continue;
				}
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
