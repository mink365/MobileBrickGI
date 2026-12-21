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
	TArray<FIntVector3>* OutFallbackGlobalBricks)
{
	const uint32 NumDispatchBricks = uint32(DispatchBricks.Num());
	if (!Scene || NumDispatchBricks == 0u)
	{
		return;
	}

	RDG_EVENT_SCOPE(GraphBuilder, "BrickGI.HwVoxelize3Axis");

	const float BrickSizeCm = VoxelSizeCm * float(BrickGIConstants::BrickVoxelDim);
	const uint32 TotalFaces = NumDispatchBricks * 512u * 6u;
	// Pack 6 P0-4: Compact 7-uint fixed-point accumulators (-30% buffer & clear, -43% fragment atomics!)
	const uint32 TotalAccumUints = TotalFaces * 7u;

	FRDGBufferRef TempVoxelAccumBuf = GraphBuilder.CreateBuffer(
		FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), TotalAccumUints),
		TEXT("BrickGI.HwVoxelAccum"));
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(TempVoxelAccumBuf, PF_R32_UINT), 0u);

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
	for (const FBrickGIDispatchBrickGPU& Cmd : DispatchBricks)
	{
		const FVector BMin(
			double(WorldOriginCm.X) + double(Cmd.BrickCoord.X) * double(BrickSizeCm),
			double(WorldOriginCm.Y) + double(Cmd.BrickCoord.Y) * double(BrickSizeCm),
			double(WorldOriginCm.Z) + double(Cmd.BrickCoord.Z) * double(BrickSizeCm));
		const FBox Box(BMin - FVector(5.0), BMin + FVector(double(BrickSizeCm) + 5.0));
		BrickBoxes.Add(Box);
		UnionBox += Box;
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
		[Scene, &ViewInfo, DispatchBricks, BrickBoxes = MoveTemp(BrickBoxes), UnionBox, WorldOriginCm, PreViewTrans, BrickSizeCm, VoxelSizeCm, bDominantAxis, OriginGlobalBrick, OutFallbackGlobalBricks](FDynamicPassMeshDrawListContext* DynamicMeshPassContext)
		{
			FBrickHwVoxelMeshProcessor Processor(Scene, Scene->GetFeatureLevel(), &ViewInfo, DynamicMeshPassContext);

			// Shortlist scene primitives intersecting the union of all dirty bricks
			TArray<int32> CandidatePrimIndices;
			const int32 NumPrims = Scene->Primitives.Num();
			for (int32 PrimIdx = 0; PrimIdx < NumPrims; ++PrimIdx)
			{
				const FPrimitiveSceneInfo* PrimInfo = Scene->Primitives[PrimIdx];
				if (!PrimInfo || !PrimInfo->Proxy || PrimInfo->StaticMeshes.IsEmpty())
				{
					continue;
				}
				const FBoxSphereBounds& Bounds = Scene->PrimitiveBounds[PrimIdx].BoxSphereBounds;
				// Spec 019 + 020: Allow large outdoor Landscape & ISM/HISM foliage components (up to 2 km extent) while still skipping sky spheres
				const FName VFName = (PrimInfo->StaticMeshes[0].VertexFactory && PrimInfo->StaticMeshes[0].VertexFactory->GetType())
					? PrimInfo->StaticMeshes[0].VertexFactory->GetType()->GetFName()
					: NAME_None;
				const bool bIsLargeWorldProxy =
					VFName == FName(TEXT("FInstancedStaticMeshVertexFactory")) ||
					VFName == FName(TEXT("FLandscapeVertexFactory")) ||
					VFName == FName(TEXT("FLandscapeFixedGridVertexFactory")) ||
					VFName == FName(TEXT("FLandscapeXYOffsetVertexFactory")) ||
					PrimInfo->Proxy->SupportsInstanceDataBuffer();
				if (Bounds.BoxExtent.GetMax() > (bIsLargeWorldProxy ? 200000.0 : 20000.0))
				{
					continue; // Skip sky sphere / huge background shell
				}
				if (!Bounds.GetBox().Intersect(UnionBox))
				{
					continue;
				}
				if (!PrimInfo->Proxy->ShouldRenderInMainPass() || !PrimInfo->Proxy->IsShown(&ViewInfo))
				{
					continue;
				}
				CandidatePrimIndices.Add(PrimIdx);
			}

			for (int32 BrickIdx = 0; BrickIdx < DispatchBricks.Num(); ++BrickIdx)
			{
				const FBrickGIDispatchBrickGPU& Cmd = DispatchBricks[BrickIdx];
				const FBox& BrickBox = BrickBoxes[BrickIdx];
				const FVector3f BrickOriginTranslatedCm(
					WorldOriginCm.X + float(Cmd.BrickCoord.X) * BrickSizeCm + PreViewTrans.X,
					WorldOriginCm.Y + float(Cmd.BrickCoord.Y) * BrickSizeCm + PreViewTrans.Y,
					WorldOriginCm.Z + float(Cmd.BrickCoord.Z) * BrickSizeCm + PreViewTrans.Z);
				bool bBrickUsedFallback = false;

				for (int32 PrimIdx : CandidatePrimIndices)
				{
					const FBoxSphereBounds& Bounds = Scene->PrimitiveBounds[PrimIdx].BoxSphereBounds;
					if (!Bounds.GetBox().Intersect(BrickBox))
					{
						continue;
					}

					const FPrimitiveSceneInfo* PrimInfo = Scene->Primitives[PrimIdx];
					const FPrimitiveSceneProxy* Proxy = PrimInfo->Proxy;
					const int32 FirstLODIdx = Proxy->GetCurrentFirstLODIdx_RenderThread();
					// Spec 008: Voxelizer RT is 16x16! Pick coarse available LOD (+2 when present) to cut
					// vertex shading & FS atomic contention by 70-90% with identical 25-50cm voxel silhouettes.
					int32 MaxAvailLOD = FirstLODIdx;
					for (int32 MIdx = 0; MIdx < PrimInfo->StaticMeshes.Num(); ++MIdx)
					{
						const int32 BatchLOD = PrimInfo->StaticMeshRelevances[MIdx].GetLODIndex();
						if (BatchLOD >= FirstLODIdx && BatchLOD > MaxAvailLOD)
						{
							MaxAvailLOD = BatchLOD;
						}
					}
					const int32 DesiredLOD = FMath::Min(MaxAvailLOD, FirstLODIdx + 2);
					int32 TargetLODIdx = FirstLODIdx;
					for (int32 MIdx = 0; MIdx < PrimInfo->StaticMeshes.Num(); ++MIdx)
					{
						const int32 BatchLOD = PrimInfo->StaticMeshRelevances[MIdx].GetLODIndex();
						if (BatchLOD >= FirstLODIdx && BatchLOD <= DesiredLOD && BatchLOD > TargetLODIdx)
						{
							TargetLODIdx = BatchLOD;
						}
					}

					// Spec 016: CPU Flat-AABB Axis Pruning — thin floors/ceilings/walls skip 2 redundant orthogonal axes (-67% draws)!
					uint32 AxisMask = 7u;
					if (bDominantAxis)
					{
						const FVector Ext = Bounds.BoxExtent;
						const double ThinThresh = double(VoxelSizeCm) * 0.25;
						if (Ext.X < ThinThresh && Ext.X < 0.08 * FMath::Min(Ext.Y, Ext.Z))      { AxisMask = 1u; }
						else if (Ext.Y < ThinThresh && Ext.Y < 0.08 * FMath::Min(Ext.X, Ext.Z)) { AxisMask = 2u; }
						else if (Ext.Z < ThinThresh && Ext.Z < 0.08 * FMath::Min(Ext.X, Ext.Y)) { AxisMask = 4u; }
					}

					for (int32 MeshIdx = 0; MeshIdx < PrimInfo->StaticMeshes.Num(); ++MeshIdx)
					{
						const FStaticMeshBatchRelevance& Rel = PrimInfo->StaticMeshRelevances[MeshIdx];
						if (Rel.GetLODIndex() != TargetLODIdx)
						{
							continue;
						}
						const FStaticMeshBatch& StaticMesh = PrimInfo->StaticMeshes[MeshIdx];
						// Submit active orthogonal axes (X, Y, Z) with zero Geometry Shader!
						for (uint32 Axis = 0u; Axis < 3u; ++Axis)
						{
							if ((AxisMask & (1u << Axis)) == 0u)
							{
								continue;
							}
							if (Processor.AddVoxelMeshBatch(
								StaticMesh,
								~0ull,
								Proxy,
								BrickOriginTranslatedCm,
								BrickSizeCm,
								uint32(BrickIdx),
								Axis))
							{
								bBrickUsedFallback = true;
							}
						}
					}
				}

				if (bBrickUsedFallback && OutFallbackGlobalBricks)
				{
					OutFallbackGlobalBricks->AddUnique(OriginGlobalBrick + Cmd.BrickCoord);
				}
			}
		});

	// Pack 6 P0-4: Per-voxel [numthreads(4,4,4)] resolve (6x fewer dispatches!) + 64-bit LDS TempBrickSolidMask!
	{
		FGlobalShaderMap* ShaderMap = GetGlobalShaderMap(ViewInfo.GetFeatureLevel());
		auto* ResolveParams = GraphBuilder.AllocParameters<FBrickVoxelResolveCS::FParameters>();
		ResolveParams->TempVoxelAccumSRV    = GraphBuilder.CreateSRV(TempVoxelAccumBuf, PF_R32_UINT);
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
