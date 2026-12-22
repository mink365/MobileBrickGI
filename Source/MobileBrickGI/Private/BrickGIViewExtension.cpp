#include "BrickGIViewExtension.h"
#include "MobileBrickGI.h"
#include "BrickGIShaders.h"
#include "BrickHwVoxelizer.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphBlackboard.h"
#include "RenderGraphUtils.h"
#include "ScenePrivate.h"
#include "SceneProxies/SkyLightSceneProxy.h"
#include "SceneRendering.h"
#include "SceneTextures.h"
#include "PostProcess/PostProcessInputs.h"
#include "PostProcess/MobilePostProcessInputs.h"
#include "PostProcess/PostProcessing.h"
#include "SystemTextures.h"
#include "ScreenPass.h"
#include "GlobalShader.h"
#include "PipelineStateCache.h"
#include "RHIStaticStates.h"
#include "CommonRenderResources.h"

BEGIN_SHADER_PARAMETER_STRUCT(FBrickGIUploadTerrainPassParams, )
	RDG_TEXTURE_ACCESS(HeightTex, ERHIAccess::CopyDest)
	RDG_TEXTURE_ACCESS(AlbedoTex, ERHIAccess::CopyDest)
END_SHADER_PARAMETER_STRUCT()
#if defined(__has_include) && __has_include("MobileTileCompositeHook.h")
#define BRICKGI_HAS_MOBILE_TILE_HOOK 1
#include "MobileTileCompositeHook.h"
#else
#define BRICKGI_HAS_MOBILE_TILE_HOOK 0
#endif

static TAutoConsoleVariable<int32> CVarBrickGINeuralAdaptiveBudget(
	TEXT("r.BrickGI.NeuralAdaptiveBudget"), 0,
	TEXT("NeuralProbe + QuarterRate with valid history: 0=Pack 6, 1=prioritized 8-ray updates, 2=mixed 8/16, 3=mixed 8/16 in one dispatch. Camera cuts and full rate use ProbeRayCount."),
	ECVF_RenderThreadSafe);
static TAutoConsoleVariable<int32> CVarBrickGINeuralBudgetPercent(
	TEXT("r.BrickGI.NeuralBudgetPercent"), 100,
	TEXT("Mixed mode target per 8x8 group, 100..125 percent of quarter-rate N8. Disoccluded probes and staggered deadlines always run."),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarBrickGIHitFeedbackInterval(
	TEXT("r.BrickGI.HitFeedbackInterval"), 1,
	TEXT("Sample hit feedback once per 1..8 main-view frames. Mirror pixel phases advance per sample."),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarBrickGIUnifiedLighting(
	TEXT("r.BrickGI.UnifiedLighting"), 1,
	TEXT("Spec 018 (Pack 11): 1=Fuse BrickDirectLighting + BrickRadiosity into a single 8-lane collaborative pass eliminating LightingDirectBuf DRAM round-trip & 1 GPU barrier (default), 0=legacy 2-pass."),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarBrickGINeuralDepthBudgetTilt(
	TEXT("r.BrickGI.NeuralDepthBudgetTilt"), 1,
	TEXT("Spec 018 (Pack 11): 1=Relax distant calm probes (>25m, low variance) from 8-frame to 16-frame cadence to free tokens for near-field N16 upgrades (default), 0=uniform distance cadence."),
	ECVF_RenderThreadSafe);

struct FBrickGIGraphPoolState
{
	uint64 GraphId = 0;
	FBrickGIPoolRDGTextures PoolTex;
};
RDG_REGISTER_BLACKBOARD_STRUCT(FBrickGIGraphPoolState);

static uint64 CalcTexBytes(const FRDGTextureDesc& Desc)
{
	const uint64 BlockBytes = GPixelFormats[Desc.Format].BlockBytes;
	const uint64 DimX = FMath::Max<uint64>(1, Desc.Extent.X / FMath::Max<uint64>(1, GPixelFormats[Desc.Format].BlockSizeX));
	const uint64 DimY = FMath::Max<uint64>(1, Desc.Extent.Y / FMath::Max<uint64>(1, GPixelFormats[Desc.Format].BlockSizeY));
	const uint64 DimZ = FMath::Max<uint64>(1, Desc.Depth);
	return DimX * DimY * DimZ * BlockBytes;
}

// Binds the SkyLight cubemap for Lumen-style sky lighting, following the engine's SetupReflectionUniformParameters:
// processed cubemap (or the real-time capture convolution) with its own sampler, or a black cube when unavailable.
// Lumen's screen probes evaluate the sky at a 4096 prefilter resolution (most blurred mip); SkyLightCubemapMip
// reproduces that: MipLevel = clamp(CubemapMaxMip - log2(4096), 0, CubemapMaxMip).
struct FBrickGISkyCubemap
{
	FRDGTextureRef Cubemap = nullptr;
	FSamplerStateRHIRef Sampler;
	float Mip = 0.0f;
	uint32 Valid = 0u;
};

static FBrickGISkyCubemap GetBrickGISkyCubemap(FRDGBuilder& GraphBuilder, const FViewInfo& View)
{
	FBrickGISkyCubemap Out;
	FTextureRHIRef CubemapRHI;
	FSamplerStateRHIRef SamplerRHI;
	const FScene* Scene = static_cast<const FScene*>(View.Family->Scene);
	const bool bHasRealTimeCapture = Scene && Scene->ConvolvedSkyRenderTarget[Scene->ConvolvedSkyRenderTargetReadyIndex] != nullptr;
	if (Scene && Scene->SkyLight && View.Family->EngineShowFlags.SkyLighting
		&& (Scene->SkyLight->ProcessedTexture || bHasRealTimeCapture))
	{
		if (bHasRealTimeCapture)
		{
			CubemapRHI = Scene->ConvolvedSkyRenderTarget[Scene->ConvolvedSkyRenderTargetReadyIndex]->GetRHI();
		}
		else if (Scene->SkyLight->ProcessedTexture)
		{
			CubemapRHI = Scene->SkyLight->ProcessedTexture->TextureRHI;
			SamplerRHI = Scene->SkyLight->ProcessedTexture->SamplerStateRHI;
		}
	}

	if (CubemapRHI && CubemapRHI->GetTextureCube())
	{
		const float MaxMip = FMath::Log2(float(FMath::Max<int32>(1, CubemapRHI->GetSizeXYZ().X)));
		Out.Cubemap = RegisterExternalTexture(GraphBuilder, CubemapRHI, TEXT("BrickGI.SkyLightCubemap"));
		// Pack 4: Integer diffuse cone mip + Bilinear sampler (4-tap single-mip instead of 8-tap trilinear -> 2x faster sky fetch!)
		Out.Mip = FMath::FloorToFloat(FMath::Clamp(MaxMip - 2.0f, 0.0f, MaxMip));
		Out.Valid = 1u;
	}
	else
	{
		// Use pre-initialized system black cubemap so RDG never sees an unproduced texture on Frame 1 before SkyLight capture!
		Out.Cubemap = GSystemTextures.GetCubeBlackDummy(GraphBuilder);
	}
	Out.Sampler = FSamplerStateRHIRef(TStaticSamplerState<SF_Bilinear>::GetRHI());

	static int32 DiagCounter = 0;
	if (DiagCounter++ % 300 == 0)
	{
		UE_LOG(LogMobileBrickGI, Display, TEXT("SkyLight cubemap: valid=%u size=%dx%d mips=%d mip=%.1f | affectGI=%d realTimeCapture=%d processedTexture=%d convolvedReady=%d"),
			Out.Valid, CubemapRHI ? CubemapRHI->GetSizeXYZ().X : 0, CubemapRHI ? CubemapRHI->GetSizeXYZ().Y : 0,
			CubemapRHI ? CubemapRHI->GetNumMips() : 0, Out.Mip,
			Scene && Scene->SkyLight ? (int32)Scene->SkyLight->bAffectGlobalIllumination : -1,
			Scene && Scene->SkyLight ? (int32)Scene->SkyLight->bRealTimeCaptureEnabled : -1,
			Scene && Scene->SkyLight ? (int32)(Scene->SkyLight->ProcessedTexture != nullptr) : -1,
			Scene ? (int32)(Scene->ConvolvedSkyRenderTarget[Scene->ConvolvedSkyRenderTargetReadyIndex] != nullptr) : -1);
	}
	return Out;
}

static void SetBrickGISkyCubemapParameters(FRDGBuilder& GraphBuilder, const FViewInfo& View,
	FRDGTextureRef& OutCubemap, FRHISamplerState*& OutSampler, float& OutMip, uint32& OutValid)
{
	const FBrickGISkyCubemap Sky = GetBrickGISkyCubemap(GraphBuilder, View);
	OutCubemap = Sky.Cubemap;
	OutSampler = Sky.Sampler.GetReference();
	OutMip = Sky.Mip;
	OutValid = Sky.Valid;
}

FBrickGIViewExtension::FBrickGIViewExtension(const FAutoRegister& AutoReg)
	: FSceneViewExtensionBase(AutoReg)
	, DumpStatsCmd(
		TEXT("BrickGI.DumpStats"),
		TEXT("Logs exact Mobile BrickGI VRAM breakdown, active bricks, pages, and config."),
		FConsoleCommandDelegate::CreateRaw(this, &FBrickGIViewExtension::DumpStatsToLog))
{
#if BRICKGI_HAS_MOBILE_TILE_HOOK
	FMobileTileCompositeHooks::PreLightingComputeDelegate.BindRaw(this, &FBrickGIViewExtension::HandleMobilePreLightingCompute);
	FMobileTileCompositeHooks::InLightingCompositeDelegate.BindRaw(this, &FBrickGIViewExtension::HandleMobileInLightingComposite);
#endif
}

FBrickGIViewExtension::~FBrickGIViewExtension()
{
#if BRICKGI_HAS_MOBILE_TILE_HOOK
	FMobileTileCompositeHooks::PreLightingComputeDelegate.Unbind();
	FMobileTileCompositeHooks::InLightingCompositeDelegate.Unbind();
#endif
	for (FPageCursorReadbackSlot& Slot : PageCursorReadbacks)
	{
		Slot.Readback.Reset();
		Slot.Meta.Reset();
		Slot.World = nullptr;
		Slot.bInFlight = false;
	}
	{
		FScopeLock Lock(&DataLock);
		LatestTranslucencyVolume.SafeRelease();
	}
	GPUPool.ReleaseAll();
}

void FBrickGIViewExtension::SubmitWorldUpload(const UWorld* World, const TSharedPtr<FBrickGIFrameUpload>& Upload)
{
	FScopeLock Lock(&DataLock);
	WorldUploads.Add(World, Upload);
	ActiveUpload = Upload;

	if (Upload.IsValid())
	{
		if (Upload->bResetAll)
		{
			PendingWorldLighting.Remove(World);
		}
		const bool bHasMutation = Upload->bResetAll ||
			Upload->Reprojection.bNeedsReprojection ||
			!Upload->BricksToClear.IsEmpty() ||
			!Upload->BricksToVoxelize.IsEmpty() ||
			Upload->NearReprojection.bNeedsReprojection ||
			!Upload->NearBricksToClear.IsEmpty() ||
			!Upload->NearBricksToVoxelize.IsEmpty();
		if (bHasMutation)
		{
			TArray<TSharedPtr<FBrickGIFrameUpload>>& Queue = PendingWorldMutations.FindOrAdd(World);
			if (Upload->bResetAll)
			{
				Queue.Reset();
			}
			Queue.Add(Upload);
		}
		if (!Upload->BricksToLight.IsEmpty() || !Upload->NearBricksToLight.IsEmpty())
		{
			TArray<TSharedPtr<FBrickGIFrameUpload>>& LightQueue = PendingWorldLighting.FindOrAdd(World);
			if (LightQueue.Num() >= 8)
			{
				LightQueue.RemoveAt(0);
			}
			LightQueue.Add(Upload);
		}
	}
}

void FBrickGIViewExtension::UnregisterWorldUpload(const UWorld* World)
{
	FScopeLock Lock(&DataLock);
	WorldUploads.Remove(World);
	PendingWorldMutations.Remove(World);
	PendingWorldLighting.Remove(World);
	PendingHwVoxRetryBricks.Remove(World);
	PendingPageReclaims.Remove(World);
	PendingHits.Remove(World);
	if (WorldUploads.IsEmpty())
	{
		ActiveUpload.Reset();
		LatestTranslucencyVolume.SafeRelease();
	}
}

void FBrickGIViewExtension::ConsumeHwVoxRetryBricks(const UWorld* World, TArray<FIntVector3>& OutGlobalBricks)
{
	FScopeLock Lock(&DataLock);
	if (TArray<FIntVector3>* Found = PendingHwVoxRetryBricks.Find(World))
	{
		OutGlobalBricks.Append(*Found);
		Found->Reset();
	}
}

void FBrickGIViewExtension::ConsumeCompletedPageReclaims(const UWorld* World, TArray<FBrickPageReclaimResult>& OutResults)
{
	FScopeLock Lock(&DataLock);
	if (TArray<FBrickPageReclaimResult>* Found = PendingPageReclaims.Find(World))
	{
		OutResults.Append(*Found);
		Found->Reset();
	}
}

TRefCountPtr<IPooledRenderTarget> FBrickGIViewExtension::GetLatestTranslucencyVolume(FVector3f& OutMinCm, FVector3f& OutInvSizeCm) const
{
	FScopeLock Lock(&DataLock);
	OutMinCm = LatestTranslucencyVolumeMinCm;
	OutInvSizeCm = LatestTranslucencyVolumeInvSizeCm;
	return LatestTranslucencyVolume;
}

void FBrickGIViewExtension::PollPageCursorReadbacks()
{
	for (FPageCursorReadbackSlot& Slot : PageCursorReadbacks)
	{
		if (Slot.bInFlight && Slot.Readback && Slot.Readback->IsReady())
		{
			const uint32 NumEntries = uint32(Slot.Meta.Num());
			const uint32 NumBytes = NumEntries * sizeof(uint32);
			if (NumBytes > 0u)
			{
				const uint32* Data = static_cast<const uint32*>(Slot.Readback->Lock(NumBytes));
				if (Data && Slot.World)
				{
					FScopeLock Lock(&DataLock);
					if (WorldUploads.Contains(Slot.World))
					{
						TArray<FBrickPageReclaimResult>& OutList = PendingPageReclaims.FindOrAdd(Slot.World);
						for (uint32 idx = 0u; idx < NumEntries; ++idx)
						{
							const FBrickPageReclaimMeta& M = Slot.Meta[idx];
							const uint32 UsedPages = FMath::Clamp(FMath::DivideAndRoundUp(Data[idx], 64u), 1u, FMath::Max(M.AllocatedPages, 1u));
							if (UsedPages < M.AllocatedPages)
							{
								FBrickPageReclaimResult Res;
								Res.GlobalCoord   = M.GlobalCoord;
								Res.AllocationGen = M.AllocationGen;
								Res.UsedPages     = UsedPages;
								Res.ResetGen      = M.ResetGen;
								OutList.Add(Res);
							}
						}
					}
				}
				Slot.Readback->Unlock();
			}
			Slot.Meta.Reset();
			Slot.World = nullptr;
			Slot.bInFlight = false;
		}
	}
}

void FBrickGIViewExtension::DumpStatsToLog() const
{
	FScopeLock Lock(&DataLock);
	const FBrickGIMemoryStats& M = GPUPool.MemoryStats;
	const int32 ActiveBricks = ActiveUpload.IsValid() ? ActiveUpload->TotalActiveBricks : 0;
	const int32 AllocPages   = ActiveUpload.IsValid() ? ActiveUpload->TotalAllocatedPages : 0;
	const int32 Pending      = ActiveUpload.IsValid() ? ActiveUpload->PendingCandidateBricks : 0;

	const int32 PoolPreset   = FMath::Clamp(GPUPool.LastPoolPreset, 0, 1);
	const int32 MaxBricksCap = (PoolPreset == 1) ? (BrickGIConstants::MaxActiveBricks / 2) : BrickGIConstants::MaxActiveBricks;
	const int32 MaxPagesCap  = (PoolPreset == 1) ? (BrickGIConstants::MaxVisFacePages / 2) : BrickGIConstants::MaxVisFacePages;
	const int32 BricksY      = (PoolPreset == 1) ? (BrickGIConstants::MappingAtlasBricksY / 2) : BrickGIConstants::MappingAtlasBricksY;
	const int32 MapAtlasY    = BricksY * BrickGIConstants::BrickVoxelDim;
	const int32 VisAtlasY    = (PoolPreset == 1) ? (BrickGIConstants::VisFacesAtlasSize / 2) : BrickGIConstants::VisFacesAtlasSize;

	UE_LOG(LogMobileBrickGI, Display, TEXT("================ Mobile BrickGI Stats ================"));
	UE_LOG(LogMobileBrickGI, Display, TEXT("Core 9 Textures Total : %.3f MB (%llu bytes)"), M.GetCore9TexturesMB(), M.GetCore9TexturesBytes());
	UE_LOG(LogMobileBrickGI, Display, TEXT("  BrickGroupBitMask   : %.3f MB (64 KB ByteAddressBuffer, 32x32x8 x uint64 Load2)"), double(M.BrickGroupBitMaskBytes) / (1024.0 * 1024.0));
	UE_LOG(LogMobileBrickGI, Display, TEXT("  BrickTexture        : %.3f MB (128x128x32 R16_UINT)"), double(M.BrickTextureBytes) / (1024.0 * 1024.0));
	UE_LOG(LogMobileBrickGI, Display, TEXT("  BrickBitMask        : %.3f MB (64x128 R32_UINT)"), double(M.BrickBitMaskBytes) / (1024.0 * 1024.0));
	UE_LOG(LogMobileBrickGI, Display, TEXT("  BrickVoxelBitMask   : %.3f MB (512x%d R32G32_UINT, VoxelRT 4x4x4 single-load)"), double(M.BrickVoxelBitMaskBytes) / (1024.0 * 1024.0), BricksY);
	UE_LOG(LogMobileBrickGI, Display, TEXT("  BrickOpacityAtlas   : %.3f MB (512x%dx8 R8, legacy A/B baseline)"), double(M.BrickOpacityAtlasBytes) / (1024.0 * 1024.0), MapAtlasY);
	UE_LOG(LogMobileBrickGI, Display, TEXT("  BrickMappingAtlas   : %.3f MB (512x%dx8 R16_UINT, Spec 010 16-bit)"), double(M.BrickMappingAtlasBytes) / (1024.0 * 1024.0), MapAtlasY);
	UE_LOG(LogMobileBrickGI, Display, TEXT("  BrickPageTableTex   : %.3f MB (2048x%d R16_UINT, 32 pages/brick)"), double(M.BrickPageTableTexBytes) / (1024.0 * 1024.0), BricksY);
	UE_LOG(LogMobileBrickGI, Display, TEXT("  VisFacesAlbedoAtlas : %.3f MB (1024x%d R32_UINT, sqrt-R5G6B5 + EmisRGBE16)"), double(M.VisFacesAlbedoBytes) / (1024.0 * 1024.0), VisAtlasY);
	UE_LOG(LogMobileBrickGI, Display, TEXT("  VisFacesNormalAtlas : %.3f MB (1024x%d R16_UINT, Oct8-8)"), double(M.VisFacesNormalBytes) / (1024.0 * 1024.0), VisAtlasY);
	UE_LOG(LogMobileBrickGI, Display, TEXT("  VisFacesLightAtlas  : %.3f MB (1024x%d R11G11B10F)"), double(M.VisFacesLightingBytes) / (1024.0 * 1024.0), VisAtlasY);
	UE_LOG(LogMobileBrickGI, Display, TEXT("  VisFacesEmisAtlas   : %.3f MB (retired -> 16-bit HDR RGBE packed inline)"), double(M.VisFacesEmissiveBytes) / (1024.0 * 1024.0));
	UE_LOG(LogMobileBrickGI, Display, TEXT("VoxelRT Core Net VRAM : %.3f MB (saves %.3f MB vs 28.094 MB baseline | PoolPreset=%d)"),
		M.GetVoxelRTOptCoreMB(), 28.094 - M.GetVoxelRTOptCoreMB(), PoolPreset);
	UE_LOG(LogMobileBrickGI, Display, TEXT("Screen Probe History  : %.3f MB (View %dx%d, ProbeGrid %dx%d, HalfRes=%d, L1SH=%d, Octa=%d, Neural=%d[Rays=%d,KPCN=%d,NSpec=%d], Adaptive=%d)"),
		M.GetScreenProbeMB(), GPUPool.LastViewSize.X, GPUPool.LastViewSize.Y, GPUPool.LastProbeGridSize.X, GPUPool.LastProbeGridSize.Y,
		CVarBrickGIHalfRes.GetValueOnAnyThread(), CVarBrickGIL1SH.GetValueOnAnyThread(), CVarBrickGIOcta.GetValueOnAnyThread(),
		CVarBrickGINeuralProbe.GetValueOnAnyThread(), CVarBrickGIProbeRayCount.GetValueOnAnyThread(),
		CVarBrickGINeuralKPCN.GetValueOnAnyThread(), CVarBrickGINeuralSpecular.GetValueOnAnyThread(),
		CVarBrickGIAdaptiveProbes.GetValueOnAnyThread());
	UE_LOG(LogMobileBrickGI, Display, TEXT("Active Bricks: %d / %d | VisFace Pages: %d / %d | Pending Queue: %d"),
		ActiveBricks, MaxBricksCap, AllocPages, MaxPagesCap, Pending);
	UE_LOG(LogMobileBrickGI, Display, TEXT("CVars: Enable=%d Radiosity=%d RadRays=%d ScreenTrace=%d STQual=%d SpecGI=%d QuarterRate=%d DebugView=%d HDDAOpt=%d L1SH=%d HalfRes=%d Octa=%d Adaptive=%d HwVox=%d VoxelSize=%.1fcm"),
		CVarBrickGIEnable.GetValueOnAnyThread(), CVarBrickGIRadiosity.GetValueOnAnyThread(),
		CVarBrickGIRadiosityRays.GetValueOnAnyThread(), CVarBrickGIScreenTrace.GetValueOnAnyThread(),
		CVarBrickGIScreenTraceQuality.GetValueOnAnyThread(), CVarBrickGISpecularGI.GetValueOnAnyThread(),
		CVarBrickGIQuarterRate.GetValueOnAnyThread(), CVarBrickGIDebugView.GetValueOnAnyThread(),
		CVarBrickGIHDDAOpt.GetValueOnAnyThread(), CVarBrickGIL1SH.GetValueOnAnyThread(),
		CVarBrickGIHalfRes.GetValueOnAnyThread(), CVarBrickGIOcta.GetValueOnAnyThread(),
		CVarBrickGIAdaptiveProbes.GetValueOnAnyThread(), CVarBrickGIHwVoxelize.GetValueOnAnyThread(),
		CVarBrickGIVoxelSizeCm.GetValueOnAnyThread());
	UE_LOG(LogMobileBrickGI, Display, TEXT("======================================================"));
}

bool FBrickGIViewExtension::IsActiveThisFrame_Internal(const FSceneViewExtensionContext& Context) const
{
	return CVarBrickGIEnable.GetValueOnAnyThread() != 0;
}

void FBrickGIViewExtension::PrePostProcessPass_RenderThread(
	FRDGBuilder& GraphBuilder,
	const FSceneView& InView,
	const FPostProcessingInputs& Inputs)
{
	if (CVarBrickGIEnable.GetValueOnRenderThread() == 0)
	{
		return;
	}

	const FViewInfo& ViewInfo = static_cast<const FViewInfo&>(InView);
	const FSceneTextures& SceneTextures = ViewInfo.GetSceneTextures();

	FRDGTextureRef SceneColor = (SceneTextures.Color.Resolve && SceneTextures.Color.Resolve->HasBeenProduced())
		? SceneTextures.Color.Resolve
		: ((SceneTextures.Color.Target && SceneTextures.Color.Target->HasBeenProduced()) ? SceneTextures.Color.Target : Inputs.ViewFamilyTexture);
	FRDGTextureRef SceneDepth = (SceneTextures.Depth.Resolve && SceneTextures.Depth.Resolve->HasBeenProduced()) ? SceneTextures.Depth.Resolve : Inputs.ViewFamilyDepthTexture;
	FRDGTextureRef GBufferA   = (SceneTextures.GBufferA && SceneTextures.GBufferA->HasBeenProduced()) ? SceneTextures.GBufferA : nullptr;
	FRDGTextureRef GBufferB   = (SceneTextures.GBufferB && SceneTextures.GBufferB->HasBeenProduced()) ? SceneTextures.GBufferB : nullptr;
	FRDGTextureRef GBufferC   = (SceneTextures.GBufferC && SceneTextures.GBufferC->HasBeenProduced()) ? SceneTextures.GBufferC : nullptr;

	const uint32 NormalMode = GBufferA ? 1u : 0u;
	ExecuteBrickGI_RenderThread(GraphBuilder, InView, SceneColor, SceneDepth, GBufferA, GBufferB, GBufferC, NormalMode);
}

void FBrickGIViewExtension::PrePostProcessPassMobile_RenderThread(
	FRDGBuilder& GraphBuilder,
	const FSceneView& InView,
	const FMobilePostProcessingInputs& Inputs)
{
	if (const FRDGBuilder** CompositedGB = CompositedInLightingViews.Find(&InView))
	{
		const bool bAlreadyComposited = (*CompositedGB == &GraphBuilder);
		CompositedInLightingViews.Remove(&InView);
		if (bAlreadyComposited)
		{
			// Spec 008: Extract final lit Mobile SceneColor (Direct+GI) for next frame's Pre-Lighting TBDR ScreenTrace!
			if (CVarBrickGIScreenTrace.GetValueOnRenderThread() != 0)
			{
				const FViewInfo& ViewInfo = static_cast<const FViewInfo&>(InView);
				const FSceneTextures& SceneTextures = ViewInfo.GetSceneTextures();
				FRDGTextureRef FinalSceneColor = (SceneTextures.Color.Resolve && SceneTextures.Color.Resolve->HasBeenProduced())
					? SceneTextures.Color.Resolve
					: ((SceneTextures.Color.Target && SceneTextures.Color.Target->HasBeenProduced()) ? SceneTextures.Color.Target : Inputs.ViewFamilyTexture);
				if (FinalSceneColor && !EnumHasAnyFlags(FinalSceneColor->Desc.Flags, TexCreate_Memoryless))
				{
					const void* ViewKey = InView.State ? static_cast<const void*>(InView.State) : static_cast<const void*>(InView.Family);
					if (TSharedPtr<FBrickGIViewHistory>* FoundHist = GPUPool.ViewHistories.Find(ViewKey))
					{
						if (FoundHist->IsValid())
						{
							if (const FBrickGIGraphPoolState* GraphState = GraphBuilder.Blackboard.Get<FBrickGIGraphPoolState>())
							{
								(*FoundHist)->LastExtractedGraphId = GraphState->GraphId;
							}
							GraphBuilder.QueueTextureExtraction(FinalSceneColor, &(*FoundHist)->PrevSceneColor);
						}
					}
				}
			}
			return;
		}
	}

	if (CVarBrickGIEnable.GetValueOnRenderThread() == 0)
	{
		PendingTileComposites.Remove(&InView);
		return;
	}

	const FViewInfo& ViewInfo = static_cast<const FViewInfo&>(InView);
	const FSceneTextures& SceneTextures = ViewInfo.GetSceneTextures();

	const auto IsReadableMobileTexture = [](FRDGTextureRef Tex) -> bool
	{
		return Tex && Tex->HasBeenProduced() && !EnumHasAnyFlags(Tex->Desc.Flags, TexCreate_Memoryless);
	};

	FRDGTextureRef SceneColor = (SceneTextures.Color.Resolve && SceneTextures.Color.Resolve->HasBeenProduced())
		? SceneTextures.Color.Resolve
		: ((SceneTextures.Color.Target && SceneTextures.Color.Target->HasBeenProduced()) ? SceneTextures.Color.Target : Inputs.ViewFamilyTexture);

	// Fallback: if Compute ran in PreLighting but InLightingComposite didn't execute, finish Composite here.
	if (FPendingCompositeData* Pending = PendingTileComposites.Find(&InView))
	{
		const bool bValidPending = Pending->bValid && (Pending->GraphBuilderPtr == &GraphBuilder);
		FPendingCompositeData PendingCopy = *Pending;
		PendingTileComposites.Remove(&InView);
		if (bValidPending && SceneColor)
		{
			AddBrickGICompositePass(GraphBuilder, ViewInfo, SceneColor, PendingCopy, nullptr);
			return;
		}
	}

	FRDGTextureRef SceneDepth = IsReadableMobileTexture(SceneTextures.Depth.Resolve) ? SceneTextures.Depth.Resolve : Inputs.ViewFamilyDepthTexture;
	FRDGTextureRef GBufferA   = IsReadableMobileTexture(SceneTextures.GBufferA) ? SceneTextures.GBufferA : nullptr;
	FRDGTextureRef GBufferB   = IsReadableMobileTexture(SceneTextures.GBufferB) ? SceneTextures.GBufferB : nullptr;
	FRDGTextureRef GBufferC   = IsReadableMobileTexture(SceneTextures.GBufferC) ? SceneTextures.GBufferC : nullptr;

	// UE 5.8.4 DeferredShadingCommon.ush:721:
	// MOBILE_EXTENDED_GBUFFER && !ALLOW_STATIC_LIGHTING -> RGB linear normal (mode 1)
	// Otherwise Mobile Deferred uses Octahedral RG normal (mode 2); Memoryless GBuffer or Mobile Forward uses depth-derivative (mode 0)
	const bool bMobileRGBNormal = MobileUsesExtendedGBuffer(ViewInfo.GetShaderPlatform()) && !IsStaticLightingAllowed();
	const uint32 NormalMode = GBufferA ? (bMobileRGBNormal ? 1u : 2u) : 0u;
	ExecuteBrickGI_RenderThread(GraphBuilder, InView, SceneColor, SceneDepth, GBufferA, GBufferB, GBufferC, NormalMode);
}

void FBrickGIViewExtension::HandleMobilePreLightingCompute(
	FRDGBuilder& GraphBuilder,
	const FViewInfo& View,
	const FSceneTextures& SceneTextures)
{
	PendingTileComposites.Remove(&View);
	CompositedInLightingViews.Remove(&View);

	const uint32 DebugView = uint32(FMath::Clamp(CVarBrickGIDebugView.GetValueOnRenderThread(), 0, 7));
	if (CVarBrickGIEnable.GetValueOnRenderThread() == 0 ||
		CVarBrickGITileComposite.GetValueOnRenderThread() == 0 ||
		DebugView != 0u)
	{
		return;
	}

	const auto IsReadableMobileTexture = [](FRDGTextureRef Tex) -> bool
	{
		return Tex && Tex->HasBeenProduced() && !EnumHasAnyFlags(Tex->Desc.Flags, TexCreate_Memoryless);
	};

	FRDGTextureRef SceneColor = (SceneTextures.Color.Target && SceneTextures.Color.Target->HasBeenProduced()) ? SceneTextures.Color.Target : nullptr;
	FRDGTextureRef SceneDepth = IsReadableMobileTexture(SceneTextures.Depth.Resolve)
		? SceneTextures.Depth.Resolve
		: (IsReadableMobileTexture(SceneTextures.Depth.Target) ? SceneTextures.Depth.Target : nullptr);
	FRDGTextureRef GBufferA   = IsReadableMobileTexture(SceneTextures.GBufferA) ? SceneTextures.GBufferA : nullptr;
	FRDGTextureRef GBufferB   = IsReadableMobileTexture(SceneTextures.GBufferB) ? SceneTextures.GBufferB : nullptr;
	FRDGTextureRef GBufferC   = IsReadableMobileTexture(SceneTextures.GBufferC) ? SceneTextures.GBufferC : nullptr;
	if (!SceneColor || !SceneDepth)
	{
		return;
	}

	const bool bMobileRGBNormal = MobileUsesExtendedGBuffer(View.GetShaderPlatform()) && !IsStaticLightingAllowed();
	const uint32 NormalMode = GBufferA ? (bMobileRGBNormal ? 1u : 2u) : 0u;

	FPendingCompositeData CompData = ExecuteBrickGI_ComputeOnly(GraphBuilder, View, SceneColor, SceneDepth, GBufferA, GBufferB, GBufferC, NormalMode, /*bAllowScreenDirectRescue*/ false);
	if (CompData.bValid)
	{
		CompData.GraphBuilderPtr = &GraphBuilder;
		CompData.ExpectedSceneColor = SceneColor;
		PendingTileComposites.Add(&View, CompData);
	}
}

void FBrickGIViewExtension::HandleMobileInLightingComposite(
	FRDGBuilder& GraphBuilder,
	const FViewInfo& View,
	const FSceneTextures& SceneTextures,
	const FRenderTargetBindingSlots& LightingRenderTargets)
{
	FPendingCompositeData CompData;
	if (!PendingTileComposites.RemoveAndCopyValue(&View, CompData))
	{
		return;
	}

	FRDGTextureRef LightingSceneColor = LightingRenderTargets[0].GetTexture();
	if (!CompData.bValid ||
		CompData.GraphBuilderPtr != &GraphBuilder ||
		!LightingSceneColor ||
		LightingSceneColor != CompData.ExpectedSceneColor)
	{
		return;
	}

	AddBrickGICompositePass(GraphBuilder, View, LightingSceneColor, CompData, &LightingRenderTargets);
	CompositedInLightingViews.Add(&View, &GraphBuilder);
}

FBrickGIPoolRDGTextures FBrickGIViewExtension::AcquirePoolTextures(FRDGBuilder& GraphBuilder, bool bForceClear, bool bNeedLegacyHDDA, int32 PoolPreset, bool bNeedNearCascade)
{
	// Pack 10 P0: Store per-FRDGBuilder pool state on GraphBuilder.Blackboard (immune to stack-address reuse of
	// FRDGBuilder across frames/captures) so multi-view / split-screen frames reuse exact RDG handles and never
	// destroy earlier views' queued extraction targets mid-graph.
	if (FBrickGIGraphPoolState* ExistingState = GraphBuilder.Blackboard.GetMutable<FBrickGIGraphPoolState>())
	{
		return ExistingState->PoolTex;
	}

	// Brand-new FRDGBuilder: previous graph has already finished Execute(), so release any deferred histories now.
	for (TSharedPtr<FBrickGIViewHistory>& Retired : GPUPool.RetiredGraphHistories)
	{
		if (Retired.IsValid())
		{
			Retired->Release();
		}
	}
	GPUPool.RetiredGraphHistories.Reset();

	FBrickGIGraphPoolState& GraphState = GraphBuilder.Blackboard.Create<FBrickGIGraphPoolState>();
	GraphState.GraphId = ++GPUPool.GraphSequenceId;

	FBrickGIPoolRDGTextures Out;
	const bool bHasValidPool = GPUPool.bInitialized &&
		(!bNeedLegacyHDDA || GPUPool.bHasLegacyHDDA) &&
		(!bNeedNearCascade || GPUPool.bHasNearCascade) &&
		(GPUPool.LastPoolPreset == PoolPreset) &&
		GPUPool.BrickGroupBitMask.IsValid() &&
		GPUPool.BrickTexture.IsValid() &&
		GPUPool.NearBrickGroupBitMask.IsValid() &&
		GPUPool.NearBrickTexture.IsValid() &&
		GPUPool.BrickBitMask.IsValid() &&
		GPUPool.BrickVoxelBitMask.IsValid() &&
		GPUPool.BrickOpacityAtlas.IsValid() &&
		GPUPool.BrickMappingAtlas.IsValid() &&
		GPUPool.BrickPageTableTex.IsValid() &&
		GPUPool.BrickVisFacesAlbedo.IsValid() &&
		GPUPool.BrickVisFacesNormal.IsValid() &&
		GPUPool.BrickVisFacesLighting.IsValid() &&
		GPUPool.ZeroUintBuffer.IsValid() &&
		GPUPool.PersistentTraceIndirectArgs.IsValid() &&
		GPUPool.PersistentNeuralTraceCounter.IsValid() &&
		GPUPool.PersistentLightingFaceCounter.IsValid() &&
		GPUPool.PersistentHwVoxelAccum.IsValid();

	if (bHasValidPool && !bForceClear)
	{
		Out.BrickGroupBitMask           = GraphBuilder.RegisterExternalBuffer(GPUPool.BrickGroupBitMask,  TEXT("BrickGI.BrickGroupBitMask"));
		Out.BrickTexture                = GraphBuilder.RegisterExternalTexture(GPUPool.BrickTexture,      TEXT("BrickGI.BrickTexture"));
		Out.NearBrickGroupBitMask       = GraphBuilder.RegisterExternalBuffer(GPUPool.NearBrickGroupBitMask, TEXT("BrickGI.NearBrickGroupBitMask"));
		Out.NearBrickTexture            = GraphBuilder.RegisterExternalTexture(GPUPool.NearBrickTexture,     TEXT("BrickGI.NearBrickTexture"));
		Out.BrickBitMask                = GraphBuilder.RegisterExternalTexture(GPUPool.BrickBitMask,      TEXT("BrickGI.BrickBitMask"));
		Out.BrickVoxelBitMask           = GraphBuilder.RegisterExternalTexture(GPUPool.BrickVoxelBitMask, TEXT("BrickGI.BrickVoxelBitMask"));
		Out.BrickOpacityAtlas           = GraphBuilder.RegisterExternalTexture(GPUPool.BrickOpacityAtlas, TEXT("BrickGI.BrickOpacityAtlas"));
		Out.BrickMappingAtlas           = GraphBuilder.RegisterExternalTexture(GPUPool.BrickMappingAtlas, TEXT("BrickGI.BrickMappingAtlas"));
		Out.BrickPageTableTex           = GraphBuilder.RegisterExternalTexture(GPUPool.BrickPageTableTex, TEXT("BrickGI.BrickPageTableTex"));
		Out.VisFacesAlbedo              = GraphBuilder.RegisterExternalTexture(GPUPool.BrickVisFacesAlbedo,   TEXT("BrickGI.VisFacesAlbedoAtlas"));
		Out.VisFacesNormal              = GraphBuilder.RegisterExternalTexture(GPUPool.BrickVisFacesNormal,   TEXT("BrickGI.VisFacesNormalAtlas"));
		Out.VisFacesLighting            = GraphBuilder.RegisterExternalTexture(GPUPool.BrickVisFacesLighting, TEXT("BrickGI.VisFacesLightingAtlas"));
		Out.ZeroUintBuffer              = GraphBuilder.RegisterExternalBuffer(GPUPool.ZeroUintBuffer,         TEXT("BrickGI.ZeroUintBuffer"));
		Out.PersistentTraceIndirectArgs  = GraphBuilder.RegisterExternalBuffer(GPUPool.PersistentTraceIndirectArgs, TEXT("BrickGI.PersistentTraceIndirectArgs"));
		Out.PersistentNeuralTraceCounter = GraphBuilder.RegisterExternalBuffer(GPUPool.PersistentNeuralTraceCounter, TEXT("BrickGI.PersistentNeuralTraceCounter"));
		Out.PersistentLightingFaceCounter = GraphBuilder.RegisterExternalBuffer(GPUPool.PersistentLightingFaceCounter, TEXT("BrickGI.PersistentLightingFaceCounter"));
		Out.PersistentHwVoxelAccum        = GraphBuilder.RegisterExternalBuffer(GPUPool.PersistentHwVoxelAccum, TEXT("BrickGI.PersistentHwVoxelAccum"));
		GraphState.PoolTex = Out;
		return Out;
	}

	const ETextureCreateFlags TexFlags = TexCreate_ShaderResource | TexCreate_UAV;
	const ETextureCreateFlags AtomicTexFlags = TexFlags | TexCreate_AtomicCompatible;

	// Pack 5: Scalable GPU pool preset (0 = 4096 bricks + 1024x1024 = 15.56 MB; 1 = 2048 bricks + 1024x512 = 8.31 MB, -7.25 MB!)
	const int32 AtlasBricksY = (PoolPreset == 1) ? (BrickGIConstants::MappingAtlasBricksY / 2) : BrickGIConstants::MappingAtlasBricksY;
	const int32 VisAtlasH    = (PoolPreset == 1) ? (BrickGIConstants::VisFacesAtlasSize / 2)   : BrickGIConstants::VisFacesAtlasSize;

	// Pack 3: 64 KB ByteAddressBuffer for BrickGroupBitMask (single 64-bit Load2 + InterlockedOr/And!)
	const uint32 GroupMaskBytes = uint32(BrickGIConstants::WorldGroupsXY * BrickGIConstants::WorldGroupsXY * BrickGIConstants::WorldGroupsZ) * sizeof(uint64);
	const FRDGBufferDesc GroupMaskDesc = FRDGBufferDesc::CreateByteAddressDesc(GroupMaskBytes);

	const FRDGTextureDesc BrickTexDesc = FRDGTextureDesc::Create3D(
		FIntVector(BrickGIConstants::WorldBricksXY, BrickGIConstants::WorldBricksXY, BrickGIConstants::WorldBricksZ),
		PF_R16_UINT, FClearValueBinding::None, TexFlags);

	// Spec 019 (Pack 12): Cascade 0 Near Clipmap (2 KB GroupBitMask + 32 KB BrickTexture = 34 KB total when CascadeNear=1; 1x1x1 dummy when 0!)
	const uint32 NearGroupMaskBytes = bNeedNearCascade
		? (uint32(BrickGIConstants::NearGroupsXY * BrickGIConstants::NearGroupsXY * BrickGIConstants::NearGroupsZ) * sizeof(uint64))
		: sizeof(uint64);
	const FRDGBufferDesc NearGroupMaskDesc = FRDGBufferDesc::CreateByteAddressDesc(NearGroupMaskBytes);
	const FRDGTextureDesc NearBrickTexDesc = bNeedNearCascade
		? FRDGTextureDesc::Create3D(FIntVector(BrickGIConstants::NearBricksXY, BrickGIConstants::NearBricksXY, BrickGIConstants::NearBricksZ), PF_R16_UINT, FClearValueBinding::None, TexFlags)
		: FRDGTextureDesc::Create3D(FIntVector(1, 1, 1), PF_R16_UINT, FClearValueBinding::None, TexFlags);

	// Spec 007: Retire 2.031 MB legacy BrickOpacityAtlas + BrickBitMask when HDDAOpt=1 (lazy-alloc only if HDDAOpt=0)!
	const FRDGTextureDesc BrickMaskDesc = bNeedLegacyHDDA
		? FRDGTextureDesc::Create2D(FIntPoint(BrickGIConstants::MappingAtlasBricksX, AtlasBricksY * 2), PF_R32_UINT, FClearValueBinding::None, AtomicTexFlags)
		: FRDGTextureDesc::Create2D(FIntPoint(1, 1), PF_R32_UINT, FClearValueBinding::None, AtomicTexFlags);

	const FRDGTextureDesc VoxelBitMaskDesc = FRDGTextureDesc::Create2D(
		FIntPoint(BrickGIConstants::MappingAtlasBricksX * 8, AtlasBricksY),
		PF_R32G32_UINT, FClearValueBinding::None, TexFlags);

	const FRDGTextureDesc OpacityDesc = bNeedLegacyHDDA
		? FRDGTextureDesc::Create3D(
			FIntVector(BrickGIConstants::MappingAtlasBricksX * BrickGIConstants::BrickVoxelDim,
			           AtlasBricksY * BrickGIConstants::BrickVoxelDim,
			           BrickGIConstants::BrickVoxelDim),
			PF_G8, FClearValueBinding::None, TexFlags)
		: FRDGTextureDesc::Create3D(FIntVector(1, 1, 1), PF_G8, FClearValueBinding::None, TexFlags);

	// Spec 010: 16-bit BrickMappingAtlas (4.000 MB or 2.000 MB Mobile Low) + PageTableTex
	const FRDGTextureDesc MappingDesc = FRDGTextureDesc::Create3D(
		FIntVector(BrickGIConstants::MappingAtlasBricksX * BrickGIConstants::BrickVoxelDim,
		           AtlasBricksY * BrickGIConstants::BrickVoxelDim,
		           BrickGIConstants::BrickVoxelDim),
		PF_R16_UINT, FClearValueBinding::None, TexFlags);

	const FRDGTextureDesc PageTableTexDesc = FRDGTextureDesc::Create2D(
		FIntPoint(BrickGIConstants::MappingAtlasBricksX * 32, AtlasBricksY),
		PF_R16_UINT, FClearValueBinding::None, TexFlags);

	const FRDGTextureDesc VisU32Desc = FRDGTextureDesc::Create2D(
		FIntPoint(BrickGIConstants::VisFacesAtlasSize, VisAtlasH),
		PF_R32_UINT, FClearValueBinding::None, TexFlags);

	// Pack 3 (P1-1): 16-bit Oct8-8 VisFacesNormalAtlas (2.000 MB or 1.000 MB Mobile Low)
	const FRDGTextureDesc VisU16Desc = FRDGTextureDesc::Create2D(
		FIntPoint(BrickGIConstants::VisFacesAtlasSize, VisAtlasH),
		PF_R16_UINT, FClearValueBinding::None, TexFlags);

	const FRDGTextureDesc VisHDRDesc = FRDGTextureDesc::Create2D(
		FIntPoint(BrickGIConstants::VisFacesAtlasSize, VisAtlasH),
		PF_FloatR11G11B10, FClearValueBinding::None, TexFlags);

	Out.BrickGroupBitMask           = GraphBuilder.CreateBuffer(GroupMaskDesc,  TEXT("BrickGI.BrickGroupBitMask"));
	Out.BrickTexture                = GraphBuilder.CreateTexture(BrickTexDesc,  TEXT("BrickGI.BrickTexture"));
	Out.NearBrickGroupBitMask       = GraphBuilder.CreateBuffer(NearGroupMaskDesc, TEXT("BrickGI.NearBrickGroupBitMask"));
	Out.NearBrickTexture            = GraphBuilder.CreateTexture(NearBrickTexDesc, TEXT("BrickGI.NearBrickTexture"));
	Out.BrickBitMask                = GraphBuilder.CreateTexture(BrickMaskDesc,    TEXT("BrickGI.BrickBitMask"));
	Out.BrickVoxelBitMask           = GraphBuilder.CreateTexture(VoxelBitMaskDesc, TEXT("BrickGI.BrickVoxelBitMask"));
	Out.BrickOpacityAtlas           = GraphBuilder.CreateTexture(OpacityDesc,      TEXT("BrickGI.BrickOpacityAtlas"));
	Out.BrickMappingAtlas           = GraphBuilder.CreateTexture(MappingDesc,      TEXT("BrickGI.BrickMappingAtlas"));
	Out.BrickPageTableTex           = GraphBuilder.CreateTexture(PageTableTexDesc, TEXT("BrickGI.BrickPageTableTex"));
	Out.VisFacesAlbedo              = GraphBuilder.CreateTexture(VisU32Desc,    TEXT("BrickGI.VisFacesAlbedoAtlas"));
	Out.VisFacesNormal              = GraphBuilder.CreateTexture(VisU16Desc,    TEXT("BrickGI.VisFacesNormalAtlas"));
	Out.VisFacesLighting            = GraphBuilder.CreateTexture(VisHDRDesc,    TEXT("BrickGI.VisFacesLightingAtlas"));
	Out.ZeroUintBuffer              = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), 1), TEXT("BrickGI.ZeroUintBuffer"));
	// Preserve the Pack 6 offsets: base traces, mirror tiles, then Pack 7 N16 promotions.
	Out.PersistentTraceIndirectArgs  = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateIndirectDesc<FRHIDispatchIndirectParameters>(3), TEXT("BrickGI.PersistentTraceIndirectArgs"));
	Out.PersistentNeuralTraceCounter = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), 2), TEXT("BrickGI.PersistentNeuralTraceCounter"));
	// Spec 025 (P0-3A & P0-3B): Self-cleared persistent buffers eliminate per-frame ClearBuffer passes & RDG size churn!
	Out.PersistentLightingFaceCounter = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), 2), TEXT("BrickGI.PersistentLightingFaceCounter"));
	constexpr uint32 PersistentHwAccumBricks = 32u;
	Out.PersistentHwVoxelAccum = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), PersistentHwAccumBricks * 512u * 6u * 7u), TEXT("BrickGI.PersistentHwVoxelAccum"));

	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.BrickGroupBitMask), 0u);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.BrickTexture),      uint32(BrickGIConstants::InvalidAtlasBias));
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.NearBrickGroupBitMask), 0u);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.NearBrickTexture),      uint32(BrickGIConstants::InvalidAtlasBias));
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.BrickBitMask),      0u);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.BrickVoxelBitMask), FUintVector4(0u, 0u, 0u, 0u));
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.BrickOpacityAtlas), 0.0f);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.BrickMappingAtlas), 0u);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.BrickPageTableTex), 0u);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.VisFacesAlbedo),    0u);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.VisFacesNormal),    0u);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.VisFacesLighting),  FLinearColor::Black);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.ZeroUintBuffer, PF_R32_UINT), 0u);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.PersistentTraceIndirectArgs, PF_R32_UINT), 0u);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.PersistentNeuralTraceCounter, PF_R32_UINT), 0u);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.PersistentLightingFaceCounter, PF_R32_UINT), 0u);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.PersistentHwVoxelAccum, PF_R32_UINT), 0u);

	GraphBuilder.QueueBufferExtraction(Out.BrickGroupBitMask,           &GPUPool.BrickGroupBitMask);
	GraphBuilder.QueueTextureExtraction(Out.BrickTexture,               &GPUPool.BrickTexture);
	GraphBuilder.QueueBufferExtraction(Out.NearBrickGroupBitMask,       &GPUPool.NearBrickGroupBitMask);
	GraphBuilder.QueueTextureExtraction(Out.NearBrickTexture,           &GPUPool.NearBrickTexture);
	GraphBuilder.QueueTextureExtraction(Out.BrickBitMask,               &GPUPool.BrickBitMask);
	GraphBuilder.QueueTextureExtraction(Out.BrickVoxelBitMask,          &GPUPool.BrickVoxelBitMask);
	GraphBuilder.QueueTextureExtraction(Out.BrickOpacityAtlas,          &GPUPool.BrickOpacityAtlas);
	GraphBuilder.QueueTextureExtraction(Out.BrickMappingAtlas,          &GPUPool.BrickMappingAtlas);
	GraphBuilder.QueueTextureExtraction(Out.BrickPageTableTex,          &GPUPool.BrickPageTableTex);
	GraphBuilder.QueueTextureExtraction(Out.VisFacesAlbedo,             &GPUPool.BrickVisFacesAlbedo);
	GraphBuilder.QueueTextureExtraction(Out.VisFacesNormal,             &GPUPool.BrickVisFacesNormal);
	GraphBuilder.QueueTextureExtraction(Out.VisFacesLighting,           &GPUPool.BrickVisFacesLighting);
	GraphBuilder.QueueBufferExtraction(Out.ZeroUintBuffer,              &GPUPool.ZeroUintBuffer);
	GraphBuilder.QueueBufferExtraction(Out.PersistentTraceIndirectArgs,  &GPUPool.PersistentTraceIndirectArgs);
	GraphBuilder.QueueBufferExtraction(Out.PersistentNeuralTraceCounter, &GPUPool.PersistentNeuralTraceCounter);
	GraphBuilder.QueueBufferExtraction(Out.PersistentLightingFaceCounter, &GPUPool.PersistentLightingFaceCounter);
	GraphBuilder.QueueBufferExtraction(Out.PersistentHwVoxelAccum,       &GPUPool.PersistentHwVoxelAccum);

	GPUPool.MemoryStats.BrickGroupBitMaskBytes = GroupMaskBytes;
	GPUPool.MemoryStats.BrickTextureBytes      = CalcTexBytes(BrickTexDesc);
	GPUPool.MemoryStats.BrickBitMaskBytes      = bNeedLegacyHDDA ? CalcTexBytes(BrickMaskDesc) : 0;
	GPUPool.MemoryStats.BrickVoxelBitMaskBytes = CalcTexBytes(VoxelBitMaskDesc);
	GPUPool.MemoryStats.BrickOpacityAtlasBytes = bNeedLegacyHDDA ? CalcTexBytes(OpacityDesc) : 0;
	GPUPool.MemoryStats.BrickMappingAtlasBytes = CalcTexBytes(MappingDesc);
	GPUPool.MemoryStats.BrickPageTableTexBytes = CalcTexBytes(PageTableTexDesc);
	GPUPool.MemoryStats.VisFacesAlbedoBytes    = CalcTexBytes(VisU32Desc);
	GPUPool.MemoryStats.VisFacesNormalBytes    = CalcTexBytes(VisU16Desc);
	GPUPool.MemoryStats.VisFacesLightingBytes  = CalcTexBytes(VisHDRDesc);
	GPUPool.MemoryStats.VisFacesEmissiveBytes  = 0;

	GPUPool.bInitialized = true;
	GPUPool.bHasLegacyHDDA = bNeedLegacyHDDA;
	GPUPool.bHasNearCascade = bNeedNearCascade;
	GPUPool.LastPoolPreset = PoolPreset;
	GPUPool.ReleaseAllHistories(GraphState.GraphId);
	GraphState.PoolTex = Out;
	return Out;
}

void FBrickGIViewExtension::ExecuteBrickGI_RenderThread(
	FRDGBuilder& GraphBuilder,
	const FSceneView& InView,
	FRDGTextureRef SceneColorTarget,
	FRDGTextureRef SceneDepthTex,
	FRDGTextureRef GBufferATex,
	FRDGTextureRef GBufferBTex,
	FRDGTextureRef GBufferCTex,
	uint32 NormalDecodeMode)
{
	FPendingCompositeData CompData = ExecuteBrickGI_ComputeOnly(
		GraphBuilder, InView, SceneColorTarget, SceneDepthTex, GBufferATex, GBufferBTex, GBufferCTex, NormalDecodeMode);
	if (CompData.bValid)
	{
		const FViewInfo& ViewInfo = static_cast<const FViewInfo&>(InView);
		AddBrickGICompositePass(GraphBuilder, ViewInfo, SceneColorTarget, CompData, nullptr);
	}
}

FBrickGIViewExtension::FPendingCompositeData FBrickGIViewExtension::ExecuteBrickGI_ComputeOnly(
	FRDGBuilder& GraphBuilder,
	const FSceneView& InView,
	FRDGTextureRef SceneColorTarget,
	FRDGTextureRef SceneDepthTex,
	FRDGTextureRef GBufferATex,
	FRDGTextureRef GBufferBTex,
	FRDGTextureRef GBufferCTex,
	uint32 NormalDecodeMode,
	bool bAllowScreenDirectRescue)
{
	static const auto* CVarCpuProf = IConsoleManager::Get().FindTConsoleVariableDataInt(TEXT("r.BrickGI.CpuProfile"));
	const bool bCpuProf = (CVarCpuProf && CVarCpuProf->GetValueOnRenderThread() != 0);
	const uint64 RT_Start = bCpuProf ? FPlatformTime::Cycles64() : 0;
	uint64 RT_VoxCycles = 0, RT_LightCycles = 0, RT_FGCycles = 0;

	FPendingCompositeData OutComp;
	if (!SceneColorTarget || !SceneDepthTex)
	{
		return OutComp;
	}

	TSharedPtr<FBrickGIFrameUpload> Upload;
	bool bMatchingWorldUpload = false;
	TArray<TSharedPtr<FBrickGIFrameUpload>> QueuedMutations;
	TArray<TSharedPtr<FBrickGIFrameUpload>> QueuedLighting;
	const UWorld* ViewWorld = InView.Family && InView.Family->Scene ? InView.Family->Scene->GetWorld() : nullptr;
	{
		FScopeLock Lock(&DataLock);
		if (ViewWorld)
		{
			if (const TSharedPtr<FBrickGIFrameUpload>* Found = WorldUploads.Find(ViewWorld))
			{
				Upload = *Found;
				bMatchingWorldUpload = Upload.IsValid();
			}
			if (TArray<TSharedPtr<FBrickGIFrameUpload>>* FoundQueue = PendingWorldMutations.Find(ViewWorld))
			{
				QueuedMutations = MoveTemp(*FoundQueue);
				FoundQueue->Reset();
			}
			if (TArray<TSharedPtr<FBrickGIFrameUpload>>* FoundLightQueue = PendingWorldLighting.Find(ViewWorld))
			{
				QueuedLighting = MoveTemp(*FoundLightQueue);
				FoundLightQueue->Reset();
			}
		}
		if (!Upload.IsValid())
		{
			Upload = ActiveUpload;
		}
	}

	if (!Upload.IsValid())
	{
		return OutComp;
	}

	const FViewInfo& ViewInfo = static_cast<const FViewInfo&>(InView);
	const FIntRect ViewRect = ViewInfo.ViewRect;
	// Skip tiny Editor thumbnail / reflection capture / cubemap capture views so they don't waste GPU or pollute temporal state
	if (ViewInfo.bIsReflectionCapture || ViewInfo.bIsSceneCaptureCube || ViewInfo.bIsPlanarReflection || ViewInfo.bIsVirtualTexture ||
		ViewRect.Width() < 128 || ViewRect.Height() < 128)
	{
		// Re-queue mutations and lighting so they are never lost if a tiny view ran before the main viewport!
		if (ViewWorld && (!QueuedMutations.IsEmpty() || !QueuedLighting.IsEmpty()))
		{
			FScopeLock Lock(&DataLock);
			if (!QueuedMutations.IsEmpty())
			{
				TArray<TSharedPtr<FBrickGIFrameUpload>>& Queue = PendingWorldMutations.FindOrAdd(ViewWorld);
				QueuedMutations.Append(Queue);
				Queue = MoveTemp(QueuedMutations);
			}
			if (!QueuedLighting.IsEmpty())
			{
				TArray<TSharedPtr<FBrickGIFrameUpload>>& LightQueue = PendingWorldLighting.FindOrAdd(ViewWorld);
				QueuedLighting.Append(LightQueue);
				LightQueue = MoveTemp(QueuedLighting);
			}
		}
		return OutComp;
	}

	const ERHIFeatureLevel::Type FeatureLevel = ViewInfo.GetFeatureLevel();
	FGlobalShaderMap* ShaderMap = GetGlobalShaderMap(FeatureLevel);
	if (!ShaderMap)
	{
		return OutComp;
	}

	RDG_EVENT_SCOPE(GraphBuilder, "MobileBrickGI");

	const bool bNewUploadThisFrame = (Upload->FrameIndex != LastProcessedUploadFrame);
	bool bQueuedReset = false;
	for (const TSharedPtr<FBrickGIFrameUpload>& Mut : QueuedMutations)
	{
		if (Mut.IsValid() && Mut->bResetAll)
		{
			bQueuedReset = true;
			break;
		}
	}
	const bool bWorldChanged = (ViewWorld != nullptr && LastPoolWorld != nullptr && ViewWorld != LastPoolWorld);
	const bool bForceReset = (!GPUPool.bInitialized || bWorldChanged || bQueuedReset || (bNewUploadThisFrame && Upload->bResetAll));
	if (bForceReset)
	{
		LastProcessedUploadFrame = 0;
		LastFeedbackUploadFrame = MAX_uint64;
	}
	if (ViewWorld != nullptr)
	{
		LastPoolWorld = ViewWorld;
	}

	const bool bNeedLegacyHDDA = (CVarBrickGIHDDAOpt.GetValueOnRenderThread() == 0);
	const bool bNeedNearCascade = Upload->bHasNearCascade;
	const uint32 WriteLegacyMasks = bNeedLegacyHDDA ? 1u : 0u;
	const int32 PoolPreset = FMath::Clamp(CVarBrickGIPoolPreset.GetValueOnRenderThread(), 0, 1);
	// Acquire persistent texture pool (15.56 MB Standard / 8.31 MB Mobile Low when HDDAOpt=1; +34 KB if CascadeNear=1)
	const FBrickGIPoolRDGTextures PoolTex = AcquirePoolTextures(GraphBuilder, bForceReset, bNeedLegacyHDDA, PoolPreset, bNeedNearCascade);
	FRDGBufferRef  BrickGroupBitMask           = PoolTex.BrickGroupBitMask;
	FRDGTextureRef BrickTexture                = PoolTex.BrickTexture;
	FRDGBufferRef  NearBrickGroupBitMask       = PoolTex.NearBrickGroupBitMask;
	FRDGTextureRef NearBrickTexture            = PoolTex.NearBrickTexture;
	FRDGTextureRef BrickBitMask                = PoolTex.BrickBitMask;
	FRDGTextureRef BrickVoxelBitMask           = PoolTex.BrickVoxelBitMask;
	FRDGTextureRef BrickOpacityAtlas           = PoolTex.BrickOpacityAtlas;
	FRDGTextureRef BrickMappingAtlas           = PoolTex.BrickMappingAtlas;
	FRDGTextureRef BrickPageTableTex           = PoolTex.BrickPageTableTex;
	FRDGTextureRef VisFacesAlbedo              = PoolTex.VisFacesAlbedo;
	FRDGTextureRef VisFacesNormal              = PoolTex.VisFacesNormal;
	FRDGTextureRef VisFacesLighting            = PoolTex.VisFacesLighting;
	FRDGBufferRef  ZeroUintBuffer              = PoolTex.ZeroUintBuffer;
	FRDGBufferRef  PersistentTraceIndirectArgs  = PoolTex.PersistentTraceIndirectArgs;
	FRDGBufferRef  PersistentNeuralTraceCounter = PoolTex.PersistentNeuralTraceCounter;
	FRDGBufferRef  PersistentLightingFaceCounter = PoolTex.PersistentLightingFaceCounter;
	FRDGBufferRef  PersistentHwVoxelAccum        = PoolTex.PersistentHwVoxelAccum;

	const FVector3f SkyCol(Upload->SkyAmbientColor.R, Upload->SkyAmbientColor.G, Upload->SkyAmbientColor.B);
	const float SkyIntensity = CVarBrickGISkyIntensity.GetValueOnRenderThread();
	const float SpecularSkyScale = FMath::Max(0.0f, CVarBrickGISpecularSkyScale.GetValueOnRenderThread());

	// Pack 6 P0-3: Non-blocking poll of any completed GPU PageCursor readbacks
	PollPageCursorReadbacks();
	PollPack7Readbacks();

	// ========================================================================
	// STAGE 1: BRICKLIZER (FIFO queue drain: ZERO dropped bricks even during GT>RT hitches!)
	// ========================================================================
	TArray<FBrickGIDispatchBrickGPU> NewlyVoxelizedForLighting;
	uint64 LastCoordInvalidatingFrame = 0;
	// Pack 10 P1 + Spec 025 (P0-2): Only allocate/populate cross-frame stale-slot TMaps when >1 upload is queued (0 allocs on 1:1 steady-state!)
	const bool bNeedCrossFrameStaleMaps = (QueuedMutations.Num() > 1 || QueuedLighting.Num() > 1);
	TMap<uint32, uint64> LastSlotMutatedFrame;
	TMap<FIntVector3, uint64> LastCoordMutatedFrame;
	for (const TSharedPtr<FBrickGIFrameUpload>& Mut : QueuedMutations)
	{
		if (!Mut.IsValid())
		{
			continue;
		}
		if (Mut->bResetAll || Mut->Reprojection.bNeedsReprojection)
		{
			LastCoordInvalidatingFrame = FMath::Max(LastCoordInvalidatingFrame, Mut->FrameIndex);
		}
		if (bNeedCrossFrameStaleMaps)
		{
			for (const FBrickGIClearBrickGPU& Clr : Mut->BricksToClear)
			{
				uint64& SlotF = LastSlotMutatedFrame.FindOrAdd(Clr.AtlasBiasPacked, 0u);
				SlotF = FMath::Max(SlotF, Mut->FrameIndex);
				uint64& CoordF = LastCoordMutatedFrame.FindOrAdd(Clr.BrickCoord, 0u);
				CoordF = FMath::Max(CoordF, Mut->FrameIndex);
			}
			for (const FBrickGIDispatchBrickGPU& Vox : Mut->BricksToVoxelize)
			{
				uint64& SlotF = LastSlotMutatedFrame.FindOrAdd(Vox.AtlasBiasPacked, 0u);
				SlotF = FMath::Max(SlotF, Mut->FrameIndex);
				uint64& CoordF = LastCoordMutatedFrame.FindOrAdd(Vox.BrickCoord, 0u);
				CoordF = FMath::Max(CoordF, Mut->FrameIndex);
			}
		}

		// 1A. Brick Reprojection when camera exceeds MapBox (SIGGRAPH 2024 p.24)
		if (Mut->Reprojection.bNeedsReprojection)
		{
			RDG_EVENT_SCOPE(GraphBuilder, "BrickGI.BrickReprojection");

			FRDGTextureRef TmpBrickTex  = GraphBuilder.CreateTexture(BrickTexture->Desc, TEXT("BrickGI.TmpBrickTexture"));
			FRDGBufferRef  TmpGroupMask = GraphBuilder.CreateBuffer(BrickGroupBitMask->Desc, TEXT("BrickGI.TmpGroupBitMask"));

			{
				auto* Params = GraphBuilder.AllocParameters<FBrickReprojectTextureCS::FParameters>();
				Params->SrcBrickTexture = BrickTexture;
				Params->DstBrickTexture = GraphBuilder.CreateUAV(TmpBrickTex);
				Params->BrickShift = Mut->Reprojection.BrickShift;
				Params->GridBricksDim = FUintVector3(BrickGIConstants::WorldBricksXY, BrickGIConstants::WorldBricksXY, BrickGIConstants::WorldBricksZ);
				TShaderMapRef<FBrickReprojectTextureCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("ReprojectBrickTexture"), CS, Params,
					FIntVector(BrickGIConstants::WorldBricksXY / 4, BrickGIConstants::WorldBricksXY / 4, BrickGIConstants::WorldBricksZ / 4));
			}
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickReprojectGroupMaskCS::FParameters>();
				Params->SrcBrickGroupBitMask = GraphBuilder.CreateSRV(BrickGroupBitMask);
				Params->DstBrickGroupBitMask = GraphBuilder.CreateUAV(TmpGroupMask);
				Params->BrickShift = Mut->Reprojection.BrickShift;
				Params->GridGroupsDim = FUintVector3(BrickGIConstants::WorldGroupsXY, BrickGIConstants::WorldGroupsXY, BrickGIConstants::WorldGroupsZ);
				Params->GroupShiftXY = 5u;
				TShaderMapRef<FBrickReprojectGroupMaskCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("ReprojectGroupBitMask"), CS, Params,
					FIntVector(BrickGIConstants::WorldGroupsXY / 4, (BrickGIConstants::WorldGroupsXY) / 4, BrickGIConstants::WorldGroupsZ / 4));
			}

			AddCopyTexturePass(GraphBuilder, TmpBrickTex, BrickTexture);
			AddCopyBufferPass(GraphBuilder, BrickGroupBitMask, TmpGroupMask);
		}

		// 1B. Clear removed / emptied bricks
		if (!Mut->BricksToClear.IsEmpty())
		{
			RDG_EVENT_SCOPE(GraphBuilder, "BrickGI.ClearBricks");
			FRDGBufferRef ClearBuf = CreateStructuredBuffer(
				GraphBuilder, TEXT("BrickGI.ClearBricks"),
				sizeof(FBrickGIClearBrickGPU), Mut->BricksToClear.Num(),
				Mut->BricksToClear.GetData(), Mut->BricksToClear.Num() * sizeof(FBrickGIClearBrickGPU));

			auto* Params = GraphBuilder.AllocParameters<FBrickClearCS::FParameters>();
			Params->ClearBricks = GraphBuilder.CreateSRV(ClearBuf);
			Params->RWBrickTexture = GraphBuilder.CreateUAV(BrickTexture);
			Params->RWBrickBitMask = GraphBuilder.CreateUAV(BrickBitMask);
			Params->RWBrickVoxelBitMask = GraphBuilder.CreateUAV(BrickVoxelBitMask);
			Params->RWBrickGroupBitMask = GraphBuilder.CreateUAV(BrickGroupBitMask);
			Params->NumClearBricks = uint32(Mut->BricksToClear.Num());
			Params->WriteLegacyMasks = WriteLegacyMasks;
			Params->GroupShiftXY = 5u;

			TShaderMapRef<FBrickClearCS> CS(ShaderMap);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("ClearBricks"), CS, Params,
				FIntVector(FMath::DivideAndRoundUp(Mut->BricksToClear.Num(), 64), 1, 1));
		}

		// 1C. Incremental Voxelization (Spec 006 3-Axis HW Raster OR Compute Triangle-AABB) + FixHoles + VisFaceCompact
		const FScene* RenderScene = (ViewInfo.Family && ViewInfo.Family->Scene) ? ViewInfo.Family->Scene->GetRenderScene() : nullptr;
		// Spec 019 + 023: Reproject Near clipmap BEFORE unified Far+Near HwVoxelize so both cascades write freshly reprojected tables in ONE pass!
		if (Mut->bHasNearCascade && bNeedNearCascade && Mut->NearReprojection.bNeedsReprojection)
		{
			RDG_EVENT_SCOPE(GraphBuilder, "BrickGI.NearCascadeReproject");
			FRDGTextureRef TmpNearTex = GraphBuilder.CreateTexture(NearBrickTexture->Desc, TEXT("BrickGI.TmpNearBrickTexture"));
			FRDGBufferRef TmpNearMask = GraphBuilder.CreateBuffer(NearBrickGroupBitMask->Desc, TEXT("BrickGI.TmpNearGroupMask"));
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickReprojectTextureCS::FParameters>();
				Params->SrcBrickTexture = NearBrickTexture;
				Params->DstBrickTexture = GraphBuilder.CreateUAV(TmpNearTex);
				Params->BrickShift = Mut->NearReprojection.BrickShift;
				Params->GridBricksDim = FUintVector3(BrickGIConstants::NearBricksXY, BrickGIConstants::NearBricksXY, BrickGIConstants::NearBricksZ);
				TShaderMapRef<FBrickReprojectTextureCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("ReprojectNearBrickTexture"), CS, Params,
					FIntVector(BrickGIConstants::NearBricksXY / 4, BrickGIConstants::NearBricksXY / 4, BrickGIConstants::NearBricksZ / 4));
			}
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickReprojectGroupMaskCS::FParameters>();
				Params->SrcBrickGroupBitMask = GraphBuilder.CreateSRV(NearBrickGroupBitMask);
				Params->DstBrickGroupBitMask = GraphBuilder.CreateUAV(TmpNearMask);
				Params->BrickShift = Mut->NearReprojection.BrickShift;
				Params->GridGroupsDim = FUintVector3(BrickGIConstants::NearGroupsXY, BrickGIConstants::NearGroupsXY, BrickGIConstants::NearGroupsZ);
				Params->GroupShiftXY = 3u;
				TShaderMapRef<FBrickReprojectGroupMaskCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("ReprojectNearGroupBitMask"), CS, Params,
					FIntVector(BrickGIConstants::NearGroupsXY / 4, BrickGIConstants::NearGroupsXY / 4, BrickGIConstants::NearGroupsZ / 4));
			}
			AddCopyTexturePass(GraphBuilder, TmpNearTex, NearBrickTexture);
			AddCopyBufferPass(GraphBuilder, NearBrickGroupBitMask, TmpNearMask);
		}

		// Spec 023 (Pack 16): Unified Far + Near Dual-Cascade HwVoxelize + Fused FixHoles-in-VisFaceCompact!
		// Eliminates all 7 separate NearCascadeVoxelize passes, TempFacesB buffer, FixHoles pass, and 2nd RT Scene->Primitives scan.
		const bool bRunHwVox = Mut->bHwVoxelize && (RenderScene != nullptr);
		const bool bHasFarVox = !Mut->BricksToVoxelize.IsEmpty() && !Mut->BrickPageTable.IsEmpty() && (bRunHwVox || !Mut->VoxelizerTriangles.IsEmpty());
		const bool bHasNearVox = bRunHwVox && Mut->bHasNearCascade && bNeedNearCascade && !Mut->NearBricksToVoxelize.IsEmpty() && !Mut->NearBrickPageTable.IsEmpty();
		if (bHasFarVox || bHasNearVox)
		{
			const uint64 T_Vox0 = bCpuProf ? FPlatformTime::Cycles64() : 0;
			RDG_EVENT_SCOPE(GraphBuilder, "BrickGI.VoxelizeAndCompact");

			const uint32 NumFarBricks = bHasFarVox ? uint32(Mut->BricksToVoxelize.Num()) : 0u;
			const uint32 NumNearBricks = bHasNearVox ? uint32(Mut->NearBricksToVoxelize.Num()) : 0u;
			const uint32 NumBricks = NumFarBricks + NumNearBricks;
			const uint32 NearBrickStartIdx = bHasNearVox ? NumFarBricks : UINT32_MAX;

			TArray<FBrickGIDispatchBrickGPU> CombinedVoxBricks;
			TArray<uint32> CombinedVoxPageTable;
			TArray<uint64> CombinedVoxBigMasks;
			const TArray<FBrickGIDispatchBrickGPU>* VoxBricksPtr = nullptr;
			const TArray<uint32>* VoxPageTablePtr = nullptr;
			const TArray<uint64>* VoxBigMasksPtr = nullptr;
			if (bHasFarVox && !bHasNearVox)
			{
				VoxBricksPtr = &Mut->BricksToVoxelize;
				VoxPageTablePtr = &Mut->BrickPageTable;
				VoxBigMasksPtr = &Mut->FarBrickBigProxyMasks;
			}
			else if (!bHasFarVox && bHasNearVox)
			{
				VoxBricksPtr = &Mut->NearBricksToVoxelize;
				VoxPageTablePtr = &Mut->NearBrickPageTable;
				VoxBigMasksPtr = &Mut->NearBrickBigProxyMasks;
			}
			else
			{
				CombinedVoxBricks.Reserve(int32(NumBricks));
				CombinedVoxBricks.Append(Mut->BricksToVoxelize);
				const uint32 FarPageOffset = uint32(Mut->BrickPageTable.Num());
				for (FBrickGIDispatchBrickGPU NearCmd : Mut->NearBricksToVoxelize)
				{
					NearCmd.PageTableStart += FarPageOffset;
					CombinedVoxBricks.Add(NearCmd);
				}
				CombinedVoxPageTable.Reserve(Mut->BrickPageTable.Num() + Mut->NearBrickPageTable.Num());
				CombinedVoxPageTable.Append(Mut->BrickPageTable);
				CombinedVoxPageTable.Append(Mut->NearBrickPageTable);
				if (Mut->FarBrickBigProxyMasks.Num() == int32(NumFarBricks) && Mut->NearBrickBigProxyMasks.Num() == int32(NumNearBricks))
				{
					CombinedVoxBigMasks.Reserve(int32(NumBricks));
					CombinedVoxBigMasks.Append(Mut->FarBrickBigProxyMasks);
					CombinedVoxBigMasks.Append(Mut->NearBrickBigProxyMasks);
				}
				VoxBricksPtr = &CombinedVoxBricks;
				VoxPageTablePtr = &CombinedVoxPageTable;
				VoxBigMasksPtr = &CombinedVoxBigMasks;
			}

			const uint32 TotalTempFaces = NumBricks * 512u * 6u;

			FRDGBufferRef DispatchBuf = CreateStructuredBuffer(
				GraphBuilder, TEXT("BrickGI.DispatchBricks"),
				sizeof(FBrickGIDispatchBrickGPU), NumBricks,
				VoxBricksPtr->GetData(), NumBricks * sizeof(FBrickGIDispatchBrickGPU));

			FRDGBufferRef PageTableBuf = CreateStructuredBuffer(
				GraphBuilder, TEXT("BrickGI.BrickPageTable"),
				sizeof(uint32), VoxPageTablePtr->Num(),
				VoxPageTablePtr->GetData(), VoxPageTablePtr->Num() * sizeof(uint32));

			// Pack 4 + Spec 023: Only TempFacesA needed when fusing FixHoles into VisFaceCompact (-50% temp voxel DRAM & zero FixHoles pass!)
			FRDGBufferRef TempFacesA = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), TotalTempFaces), TEXT("BrickGI.TempFacesA"));
			FRDGBufferRef PageCursorBuf = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateStructuredDesc(sizeof(uint32), NumBricks), TEXT("BrickGI.PageCursor"));

			const bool bUseTempSolidMask = bRunHwVox && !bNeedLegacyHDDA;
			const bool bFuseFixHoles = bUseTempSolidMask;
			FRDGBufferRef TempBrickSolidMaskBuf = nullptr;
			if (bRunHwVox)
			{
				// Spec 027 (Pack 20): Upload unified 2D Terrain Height+Albedo textures ONCE per world (0 bytes/frame steady state!)
				FBrickGIGpuTerrainParams GpuTerrainParams;
				const bool bWantGpuTerrain = (CVarBrickGIGpuTerrainVoxelize.GetValueOnRenderThread() != 0)
					&& Mut->TerrainHeightfield.IsValid()
					&& Mut->TerrainHeightfield->Dim > 0
					&& Mut->TerrainHeightfield->HeightsZ.Num() == Mut->TerrainHeightfield->Dim * Mut->TerrainHeightfield->Dim
					&& Mut->TerrainHeightfield->AlbedoColors.Num() == Mut->TerrainHeightfield->Dim * Mut->TerrainHeightfield->Dim;
				if (bWantGpuTerrain)
				{
					const auto& TerrainData = Mut->TerrainHeightfield;
					if (GPUPool.UploadedTerrainVersion != TerrainData->Version || !GPUPool.TerrainHeightTex.IsValid() || !GPUPool.TerrainAlbedoTex.IsValid())
					{
						const int32 Dim = TerrainData->Dim;
						FRDGTextureRef NewHeightTex = GraphBuilder.CreateTexture(
							FRDGTextureDesc::Create2D(FIntPoint(Dim, Dim), PF_R32_FLOAT, FClearValueBinding::None, TexCreate_ShaderResource),
							TEXT("BrickGI.TerrainHeightTex"));
						FRDGTextureRef NewAlbedoTex = GraphBuilder.CreateTexture(
							FRDGTextureDesc::Create2D(FIntPoint(Dim, Dim), PF_B8G8R8A8, FClearValueBinding::None, TexCreate_ShaderResource),
							TEXT("BrickGI.TerrainAlbedoTex"));

						auto* UploadParams = GraphBuilder.AllocParameters<FBrickGIUploadTerrainPassParams>();
						UploadParams->HeightTex = NewHeightTex;
						UploadParams->AlbedoTex = NewAlbedoTex;
						TSharedPtr<const FBrickGIFrameUpload::FBrickGITerrainHeightfieldData> CapturedData = TerrainData;
						GraphBuilder.AddPass(
							RDG_EVENT_NAME("BrickGI.UploadTerrainHeightfield"),
							UploadParams,
							ERDGPassFlags::Copy | ERDGPassFlags::NeverCull,
							[UploadParams, CapturedData, Dim](FRHICommandListImmediate& RHICmdList)
							{
								const FUpdateTextureRegion2D Region(0, 0, 0, 0, uint32(Dim), uint32(Dim));
								RHICmdList.UpdateTexture2D(
									UploadParams->HeightTex->GetRHI(), 0u, Region,
									uint32(Dim) * sizeof(float),
									reinterpret_cast<const uint8*>(CapturedData->HeightsZ.GetData()));
								RHICmdList.UpdateTexture2D(
									UploadParams->AlbedoTex->GetRHI(), 0u, Region,
									uint32(Dim) * sizeof(FColor),
									reinterpret_cast<const uint8*>(CapturedData->AlbedoColors.GetData()));
							});
						GraphBuilder.QueueTextureExtraction(NewHeightTex, &GPUPool.TerrainHeightTex);
						GraphBuilder.QueueTextureExtraction(NewAlbedoTex, &GPUPool.TerrainAlbedoTex);
						GPUPool.UploadedTerrainVersion = TerrainData->Version;
						GPUPool.TerrainWorldMinCm      = TerrainData->WorldMinCm;
						GPUPool.TerrainWorldSizeCm     = TerrainData->WorldSizeCm;
						GPUPool.TerrainDim             = Dim;
						GpuTerrainParams.HeightTex  = NewHeightTex;
						GpuTerrainParams.AlbedoTex  = NewAlbedoTex;
					}
					else
					{
						GpuTerrainParams.HeightTex = GraphBuilder.RegisterExternalTexture(GPUPool.TerrainHeightTex, TEXT("BrickGI.TerrainHeightTex"));
						GpuTerrainParams.AlbedoTex = GraphBuilder.RegisterExternalTexture(GPUPool.TerrainAlbedoTex, TEXT("BrickGI.TerrainAlbedoTex"));
					}
					GpuTerrainParams.WorldMinCm  = GPUPool.TerrainWorldMinCm;
					GpuTerrainParams.WorldSizeCm = GPUPool.TerrainWorldSizeCm;
					GpuTerrainParams.Dim         = GPUPool.TerrainDim;
				}

				// Spec 027 (Pack 20-C/D): Upload persistent per-HISM GPU instance buffers ONCE (0 bytes/frame steady state!)
				// Only route large HISM/ISM components (>= GpuHismMinInstances) to GPU CS culling + batched Indirect raster.
				TArray<FBrickGIGpuHismEntry> GpuHismEntries;
				const bool bWantGpuHismCull = (CVarBrickGIGpuHismCull.GetValueOnRenderThread() != 0);
				const int32 MinHismInstances = FMath::Max(1, CVarBrickGIGpuHismMinInstances.GetValueOnRenderThread());
				if (bWantGpuHismCull && !Mut->HismGpuEntries.IsEmpty())
				{
					GpuHismEntries.Reserve(Mut->HismGpuEntries.Num());
					for (const TSharedPtr<const FBrickGIFrameUpload::FBrickGIHismGpuData>& HismData : Mut->HismGpuEntries)
					{
						if (!HismData.IsValid() || HismData->PrimId == 0u || HismData->NumInstances < MinHismInstances || HismData->InstanceVec4s.IsEmpty())
						{
							continue;
						}
						TUniquePtr<FBrickGIGPUPool::FCachedHismGpuBuf>& CachedPtr = GPUPool.HismGpuBuffers.FindOrAdd(HismData->PrimId);
						if (!CachedPtr.IsValid())
						{
							CachedPtr = MakeUnique<FBrickGIGPUPool::FCachedHismGpuBuf>();
						}
						FBrickGIGPUPool::FCachedHismGpuBuf& Cached = *CachedPtr;
						Cached.LastUsedFrame = GPUPool.GraphSequenceId;
						FRDGBufferRef InstBuf = nullptr;
						if (!Cached.InstanceBuffer.IsValid() || Cached.Version != HismData->Version || Cached.NumInstances != HismData->NumInstances)
						{
							InstBuf = CreateStructuredBuffer(
								GraphBuilder,
								TEXT("BrickGI.HismInstanceData"),
								sizeof(FVector4f),
								uint32(HismData->InstanceVec4s.Num()),
								HismData->InstanceVec4s.GetData(),
								uint32(HismData->InstanceVec4s.Num()) * sizeof(FVector4f),
								ERDGInitialDataFlags::None);
							GraphBuilder.QueueBufferExtraction(InstBuf, &Cached.InstanceBuffer);
							Cached.Version = HismData->Version;
							Cached.NumInstances = HismData->NumInstances;
						}
						else
						{
							InstBuf = GraphBuilder.RegisterExternalBuffer(Cached.InstanceBuffer, TEXT("BrickGI.HismInstanceData"));
						}
						FBrickGIGpuHismEntry Entry;
						Entry.PrimId = HismData->PrimId;
						Entry.NumInstances = HismData->NumInstances;
						Entry.WorldBounds = HismData->WorldBounds;
						Entry.AlbedoAndFlags = HismData->AlbedoAndFlags;
						Entry.StaticMeshRenderData = HismData->StaticMeshRenderData;
						Entry.InstanceBuffer = InstBuf;
						GpuHismEntries.Add(Entry);
					}
				}
				// Periodic LRU cleanup of streamed-out / destroyed HISM GPU buffers (every 64 graphs, >300 graphs idle)
				if ((GPUPool.GraphSequenceId & 63ull) == 0ull && !GPUPool.HismGpuBuffers.IsEmpty())
				{
					for (auto It = GPUPool.HismGpuBuffers.CreateIterator(); It; ++It)
					{
						if (!It.Value().IsValid() || (GPUPool.GraphSequenceId - It.Value()->LastUsedFrame) > 300ull)
						{
							It.RemoveCurrent();
						}
					}
				}

				TempBrickSolidMaskBuf = GraphBuilder.CreateBuffer(
					FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), FMath::Max(NumBricks * 8u, 1u)),
					TEXT("BrickGI.TempBrickSolidMask"));
				TArray<FIntVector3> FallbackGlobalBricks;
				AddBrickHwVoxelizationPass(
					GraphBuilder,
					RenderScene,
					ViewInfo,
					*VoxBricksPtr,
					Mut->WorldOriginCm,
					Mut->VoxelSizeCm,
					TempFacesA,
					TempBrickSolidMaskBuf,
					bUseTempSolidMask,
					bHasFarVox ? &FallbackGlobalBricks : nullptr,
					&Mut->LargeProxyPrimIds,
					VoxBigMasksPtr,
					NearBrickStartIdx,
					Mut->NearWorldOriginCm,
					Mut->NearVoxelSizeCm,
					PersistentHwVoxelAccum,
					bWantGpuTerrain ? &GpuTerrainParams : nullptr,
					Mut->StaticPrimGrid.Get(),
					&Mut->MovablePrimIds,
					nullptr,
					!GpuHismEntries.IsEmpty() ? &GpuHismEntries : nullptr);
				if (ViewWorld && !FallbackGlobalBricks.IsEmpty())
				{
					FScopeLock Lock(&DataLock);
					TArray<FIntVector3>& RetryList = PendingHwVoxRetryBricks.FindOrAdd(ViewWorld);
					for (const FIntVector3& Coord : FallbackGlobalBricks)
					{
						RetryList.AddUnique(Coord);
					}
				}
			}
			else
			{
				const FUintVector2 ZeroMask(0u, 0u);
				TempBrickSolidMaskBuf = CreateStructuredBuffer(
					GraphBuilder, TEXT("BrickGI.DummySolidMask"),
					sizeof(FUintVector2), 1u, &ZeroMask, sizeof(FUintVector2));

				FRDGBufferRef TriBuf = CreateStructuredBuffer(
					GraphBuilder, TEXT("BrickGI.VoxelizerTriangles"),
					sizeof(FBrickGITriangleGPU), Mut->VoxelizerTriangles.Num(),
					Mut->VoxelizerTriangles.GetData(), Mut->VoxelizerTriangles.Num() * sizeof(FBrickGITriangleGPU));

				auto* Params = GraphBuilder.AllocParameters<FBrickVoxelizeTrianglesCS::FParameters>();
				Params->DispatchBricks = GraphBuilder.CreateSRV(DispatchBuf);
				Params->VoxelizerTriangles = GraphBuilder.CreateSRV(TriBuf);
				Params->RWTempBrickFaces = GraphBuilder.CreateUAV(TempFacesA);
				Params->WorldOriginCm = Mut->WorldOriginCm;
				Params->VoxelSizeCm = Mut->VoxelSizeCm;
				Params->NumDispatchBricks = NumBricks;
				TShaderMapRef<FBrickVoxelizeTrianglesCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("VoxelizeTriangles"), CS, Params,
					FIntVector(2, 2, int32(NumBricks * 2u)));
			}

			// Legacy standalone FixHoles only when CPU triangle voxelizer or legacy HDDAOpt=0 is active
			FRDGBufferRef CompactInputFaces = TempFacesA;
			if (!bFuseFixHoles)
			{
				FRDGBufferRef TempFacesB = GraphBuilder.CreateBuffer(
					FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), TotalTempFaces), TEXT("BrickGI.TempFacesB"));
				auto* Params = GraphBuilder.AllocParameters<FBrickFixHolesCS::FParameters>();
				Params->DispatchBricks = GraphBuilder.CreateSRV(DispatchBuf);
				Params->TempBrickFacesIn = GraphBuilder.CreateSRV(TempFacesA);
				Params->TempBrickSolidMask = GraphBuilder.CreateSRV(TempBrickSolidMaskBuf);
				Params->BrickTexture = BrickTexture;
				Params->BrickVoxelBitMask = BrickVoxelBitMask;
				Params->RWTempBrickFacesOut = GraphBuilder.CreateUAV(TempFacesB);
				Params->NumDispatchBricks = NumBricks;
				Params->HasTempSolidMask = bUseTempSolidMask ? 1u : 0u;
				Params->GridBricksDim = FUintVector3(BrickGIConstants::WorldBricksXY, BrickGIConstants::WorldBricksXY, BrickGIConstants::WorldBricksZ);
				TShaderMapRef<FBrickFixHolesCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("FixHoles"), CS, Params,
					FIntVector(2, 2, int32(NumBricks * 2u)));
				CompactInputFaces = TempFacesB;
			}

			// Prepare Far + Near BrickTexture, per-brick PageTableTex & GroupBitMask in ONE pass (8 UAVs <= ES3.1 limit!)
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickPrepareCompactCS::FParameters>();
				Params->DispatchBricks = GraphBuilder.CreateSRV(DispatchBuf);
				Params->BrickPageTable = GraphBuilder.CreateSRV(PageTableBuf);
				Params->RWBrickPageCursor = GraphBuilder.CreateUAV(PageCursorBuf);
				Params->RWBrickTexture = GraphBuilder.CreateUAV(BrickTexture);
				Params->RWBrickPageTableTex = GraphBuilder.CreateUAV(BrickPageTableTex);
				Params->RWBrickBitMask = GraphBuilder.CreateUAV(BrickBitMask);
				Params->RWBrickVoxelBitMask = GraphBuilder.CreateUAV(BrickVoxelBitMask);
				Params->RWBrickGroupBitMask = GraphBuilder.CreateUAV(BrickGroupBitMask);
				Params->RWNearBrickTexture = GraphBuilder.CreateUAV(NearBrickTexture);
				Params->RWNearBrickGroupBitMask = GraphBuilder.CreateUAV(NearBrickGroupBitMask);
				Params->NumDispatchBricks = NumBricks;
				Params->WriteLegacyMasks = WriteLegacyMasks;
				Params->GroupShiftXY = 5u;
				Params->NearBrickStartIndex = NearBrickStartIdx;
				Params->NearGroupShiftXY = 3u;
				TShaderMapRef<FBrickPrepareCompactCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("PrepareCompact"), CS, Params,
					FIntVector(FMath::DivideAndRoundUp(int32(NumBricks), 64), 1, 1));
			}

			// VisFaceCompact (+ fused FixHoles via 64B LDS TempBrickSolidMask) into 8x8 pages (7 UAVs <= 8 ES3.1 limit!)
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickVisFaceCompactCS::FParameters>();
				Params->DispatchBricks = GraphBuilder.CreateSRV(DispatchBuf);
				Params->TempBrickFaces = GraphBuilder.CreateSRV(CompactInputFaces);
				Params->TempBrickSolidMask = GraphBuilder.CreateSRV(TempBrickSolidMaskBuf);
				Params->BrickPageTable = GraphBuilder.CreateSRV(PageTableBuf);
				Params->RWBrickPageCursor = GraphBuilder.CreateUAV(PageCursorBuf);
				Params->RWBrickOpacityAtlas = GraphBuilder.CreateUAV(BrickOpacityAtlas);
				Params->RWBrickMappingAtlas = GraphBuilder.CreateUAV(BrickMappingAtlas);
				Params->RWBrickVisFacesAlbedo = GraphBuilder.CreateUAV(VisFacesAlbedo);
				Params->RWBrickVisFacesNormal = GraphBuilder.CreateUAV(VisFacesNormal);
				Params->RWBrickVisFacesLighting = GraphBuilder.CreateUAV(VisFacesLighting);
				Params->RWBrickVoxelBitMask = GraphBuilder.CreateUAV(BrickVoxelBitMask);
				Params->NumDispatchBricks = NumBricks;
				Params->WriteLegacyMasks = WriteLegacyMasks;
				Params->HasTempSolidMask = bUseTempSolidMask ? 1u : 0u;
				Params->FuseFixHoles = bFuseFixHoles ? 1u : 0u;
				TShaderMapRef<FBrickVisFaceCompactCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("VisFaceCompact"), CS, Params,
					FIntVector(2, 2, int32(NumBricks * 2u)));
			}

			// Pack 6 + Spec 025 (P1-1): Throttle PageCursor GPU->CPU readback to every 4th frame while page pool < 75% of active MaxPagesCap
			const int32 ActiveMaxPages = (PoolPreset == 1) ? (BrickGIConstants::MaxVisFacePages / 2) : BrickGIConstants::MaxVisFacePages;
			const bool bNeedPageReclaimCopy = (Upload->TotalAllocatedPages >= (ActiveMaxPages * 3) / 4) || ((Upload->FrameIndex & 3ull) == 0ull);
			if (bHasFarVox && bNeedPageReclaimCopy && ViewWorld && CVarBrickGIReclaimVisFacePages.GetValueOnRenderThread() != 0 &&
				Mut->BricksToVoxelizeMeta.Num() == int32(NumFarBricks))
			{
				for (FPageCursorReadbackSlot& Slot : PageCursorReadbacks)
				{
					if (!Slot.bInFlight)
					{
						if (!Slot.Readback)
						{
							Slot.Readback = MakeUnique<FRHIGPUBufferReadback>(TEXT("BrickGI.PageCursorReadback"));
						}
						Slot.Meta = Mut->BricksToVoxelizeMeta;
						Slot.World = ViewWorld;
						Slot.bInFlight = true;
						AddEnqueueCopyPass(GraphBuilder, Slot.Readback.Get(), PageCursorBuf, NumFarBricks * sizeof(uint32));
						break;
					}
				}
			}

			// Legacy BrickBitMask builder ONLY when HDDAOpt=0 (production HDDAOpt=1 already fused BrickVoxelBitMask into VisFaceCompact!)
			if (bNeedLegacyHDDA)
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickBuildBitMasksCS::FParameters>();
				Params->DispatchBricks = GraphBuilder.CreateSRV(DispatchBuf);
				Params->TempBrickFaces = GraphBuilder.CreateSRV(CompactInputFaces);
				Params->RWBrickBitMask = GraphBuilder.CreateUAV(BrickBitMask);
				Params->RWBrickVoxelBitMask = GraphBuilder.CreateUAV(BrickVoxelBitMask);
				Params->NumDispatchBricks = NumBricks;
				Params->WriteLegacyMasks = WriteLegacyMasks;
				TShaderMapRef<FBrickBuildBitMasksCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BuildBitMasks"), CS, Params,
					FIntVector(2, 2, int32(NumBricks * 2u)));
			}

			if (bHasFarVox)
			{
				NewlyVoxelizedForLighting.Append(Mut->BricksToVoxelize);
			}
			if (bCpuProf) { RT_VoxCycles += (FPlatformTime::Cycles64() - T_Vox0); }
		}
	}

	// ========================================================================
	// STAGE 2: LIGHTING INJECTION (Direct Lighting + Multi-Bounce Radiosity)
	// FIFO lighting queue drain guarantees ZERO dropped GT lighting schedules (including priority relights),
	// while filtering out any BrickCoord / AtlasBiasPacked slot mutated by a newer clear/revoxelize.
	// ========================================================================
	TArray<FBrickGIDispatchBrickGPU> CombinedLightBricks;
	uint64 SeenLightSlotBits[64] = {};
	TSet<FIntVector3> SeenLightCoords;
	SeenLightCoords.Reserve(128);
	auto AppendUniqueLightBrick = [&](const FBrickGIDispatchBrickGPU& Cmd)
	{
		const uint32 Slot = (Cmd.AtlasBiasPacked & 0x3Fu) | (((Cmd.AtlasBiasPacked >> 16u) & 0x3Fu) << 6u);
		const uint64 Mask = 1ull << (Slot & 63u);
		if ((SeenLightSlotBits[Slot >> 6u] & Mask) != 0ull || SeenLightCoords.Contains(Cmd.BrickCoord))
		{
			return;
		}
		SeenLightSlotBits[Slot >> 6u] |= Mask;
		SeenLightCoords.Add(Cmd.BrickCoord);
		CombinedLightBricks.Add(Cmd);
	};
	// Always prioritize newly voxelized bricks first (fresh AtlasBiasPacked & PageCount).
	for (int32 ni = NewlyVoxelizedForLighting.Num() - 1; ni >= 0; --ni)
	{
		AppendUniqueLightBrick(NewlyVoxelizedForLighting[ni]);
	}
	if (!QueuedLighting.IsEmpty())
	{
		// Drain newest-to-oldest so if a BrickCoord or AtlasBiasPacked was reallocated/resized, the newest entry wins.
		for (int32 qi = QueuedLighting.Num() - 1; qi >= 0; --qi)
		{
			const TSharedPtr<FBrickGIFrameUpload>& LitUp = QueuedLighting[qi];
			if (!LitUp.IsValid() || LitUp->ResetGen != Upload->ResetGen || LitUp->FrameIndex < LastCoordInvalidatingFrame)
			{
				continue;
			}
			for (const FBrickGIDispatchBrickGPU& Cmd : LitUp->BricksToLight)
			{
				if (bNeedCrossFrameStaleMaps)
				{
					if (const uint64* SlotMutF = LastSlotMutatedFrame.Find(Cmd.AtlasBiasPacked))
					{
						if (*SlotMutF > LitUp->FrameIndex) continue;
					}
					if (const uint64* CoordMutF = LastCoordMutatedFrame.Find(Cmd.BrickCoord))
					{
						if (*CoordMutF > LitUp->FrameIndex) continue;
					}
				}
				AppendUniqueLightBrick(Cmd);
			}
		}
	}
	else if (bNewUploadThisFrame && !Upload->BricksToLight.IsEmpty())
	{
		for (const FBrickGIDispatchBrickGPU& Cmd : Upload->BricksToLight)
		{
			AppendUniqueLightBrick(Cmd);
		}
	}
	if (bNewUploadThisFrame)
	{
		LastProcessedUploadFrame = Upload->FrameIndex;
	}

	// Spec 022 (Pack 15): Adaptive Dual-Cascade Relight Throttling + Shared LightsBuf
	const uint32 CurLightHash = Upload->Lights.IsEmpty()
		? 0u
		: FCrc::MemCrc32(Upload->Lights.GetData(), Upload->Lights.Num() * sizeof(FBrickGILightGPU), uint32(Upload->Lights.Num()));
	if (CurLightHash == GPUPool.LastSteadyLightHash)
	{
		GPUPool.SteadyLightingFrames = FMath::Min(GPUPool.SteadyLightingFrames + 1u, 10000u);
	}
	else
	{
		GPUPool.LastSteadyLightHash = CurLightHash;
		GPUPool.SteadyLightingFrames = 0u;
	}
	bool bHasNewNearVox = false;
	for (const TSharedPtr<FBrickGIFrameUpload>& MutCheck : QueuedMutations)
	{
		if (MutCheck.IsValid() && !MutCheck->NearBricksToVoxelize.IsEmpty())
		{
			bHasNewNearVox = true;
			break;
		}
	}
	bool bRunFarLighting = !CombinedLightBricks.IsEmpty();
	bool bRunNearLighting = bNeedNearCascade && !Upload->NearBricksToLight.IsEmpty();
	if (CVarBrickGIAdaptiveRelight.GetValueOnRenderThread() != 0 && bRunFarLighting && bRunNearLighting && NewlyVoxelizedForLighting.IsEmpty() && !bHasNewNearVox && GPUPool.SteadyLightingFrames >= 4u)
	{
		if ((Upload->FrameIndex & 1ull) == 0ull)
		{
			bRunNearLighting = false;
		}
		else
		{
			bRunFarLighting = false;
		}
	}

	FRDGBufferRef SharedLightsBuf = nullptr;
	if (bRunFarLighting || bRunNearLighting)
	{
		TArray<FBrickGILightGPU> SafeLights = Upload->Lights;
		if (SafeLights.IsEmpty())
		{
			FBrickGILightGPU DummyLight;
			DummyLight.Position_Radius = FVector4f(0.0f, 0.0f, 0.0f, 0.0f);
			DummyLight.Color_Type = FVector4f(0.0f, 0.0f, 0.0f, 0.0f);
			DummyLight.Direction_CosOuter = FVector4f(0.0f, 0.0f, -1.0f, 0.0f);
			DummyLight.ExtraParams = FVector4f::Zero();
			SafeLights.Add(DummyLight);
		}
		SharedLightsBuf = CreateStructuredBuffer(
			GraphBuilder, TEXT("BrickGI.SceneLights"),
			sizeof(FBrickGILightGPU), SafeLights.Num(),
			SafeLights.GetData(), SafeLights.Num() * sizeof(FBrickGILightGPU));
	}

	// Spec 024 (P1-1): Always route Near-only frames through unified BrickGI.LightingInjection too (0 NearCascadeLighting fallback!)
	const bool bEnableRadiosityPre = (CVarBrickGIRadiosity.GetValueOnRenderThread() != 0);
	const bool bCanMergeNearLighting = bRunNearLighting && bEnableRadiosityPre && (CVarBrickGIUnifiedLighting.GetValueOnRenderThread() != 0);
	if (bRunFarLighting || bCanMergeNearLighting)
	{
		{
			const uint64 T_Lit0 = bCpuProf ? FPlatformTime::Cycles64() : 0;
			RDG_EVENT_SCOPE(GraphBuilder, "BrickGI.LightingInjection");

			if (!bRunFarLighting)
			{
				CombinedLightBricks.Reset();
			}
			uint32 MergedNearStartIndex = 0xFFFFFFFFu;
			if (bCanMergeNearLighting)
			{
				// Spec 023 + 024: Fuse Far + Near (or Near-only) cascade lighting into ONE unified pass!
				MergedNearStartIndex = uint32(CombinedLightBricks.Num());
				CombinedLightBricks.Append(Upload->NearBricksToLight);
				bRunNearLighting = false;
			}

			const uint32 NumLightBricks = uint32(CombinedLightBricks.Num());
			uint32 MaxLightingFaces = 0u;
			for (const FBrickGIDispatchBrickGPU& LitCmd : CombinedLightBricks)
			{
				MaxLightingFaces += FMath::Max<uint32>(LitCmd.PageCount, 1u) * 64u;
			}
			MaxLightingFaces = FMath::Max<uint32>(MaxLightingFaces, 64u);

			FRDGBufferRef LightBricksBuf = CreateStructuredBuffer(
				GraphBuilder, TEXT("BrickGI.LightingBricks"),
				sizeof(FBrickGIDispatchBrickGPU), NumLightBricks,
				CombinedLightBricks.GetData(), NumLightBricks * sizeof(FBrickGIDispatchBrickGPU));

			FRDGBufferRef LightsBuf = SharedLightsBuf;

			// Spec 015 + 023: Compute exact 64-bit Per-Brick Light Culling Mask (Far + merged Near in one loop)
			const bool bUsePerBrickLightMask = (CVarBrickGIPerBrickLightCulling.GetValueOnRenderThread() != 0);
			const int32 ActiveLightCount = FMath::Min(Upload->Lights.Num(), 64);
			TArray<FUintVector2> BrickLightMasks;
			BrickLightMasks.SetNumUninitialized(NumLightBricks);
			const float BrickCellCm = Upload->VoxelSizeCm * float(BrickGIConstants::BrickVoxelDim);
			const float MarginCm = Upload->VoxelSizeCm * 0.75f;
			const float NearBrickCellCm = Upload->NearVoxelSizeCm * float(BrickGIConstants::BrickVoxelDim);
			const float NearMarginCm = Upload->NearVoxelSizeCm * 0.75f;
			for (uint32 b = 0u; b < NumLightBricks; ++b)
			{
				if (!bUsePerBrickLightMask || ActiveLightCount == 0)
				{
					BrickLightMasks[b] = FUintVector2(0xFFFFFFFFu, 0xFFFFFFFFu);
					continue;
				}
				const bool bIsNearBrick = (b >= MergedNearStartIndex);
				const FVector3f& CurOrigin = bIsNearBrick ? Upload->NearWorldOriginCm : Upload->WorldOriginCm;
				const float CurCellCm = bIsNearBrick ? NearBrickCellCm : BrickCellCm;
				const float CurMarginCm = bIsNearBrick ? NearMarginCm : MarginCm;
				const FIntVector3& BC = CombinedLightBricks[b].BrickCoord;
				const FVector3f BMin(
					CurOrigin.X + float(BC.X) * CurCellCm - CurMarginCm,
					CurOrigin.Y + float(BC.Y) * CurCellCm - CurMarginCm,
					CurOrigin.Z + float(BC.Z) * CurCellCm - CurMarginCm);
				const FVector3f BMax(
					CurOrigin.X + float(BC.X + 1) * CurCellCm + CurMarginCm,
					CurOrigin.Y + float(BC.Y + 1) * CurCellCm + CurMarginCm,
					CurOrigin.Z + float(BC.Z + 1) * CurCellCm + CurMarginCm);

				uint32 MaskLo = 0u;
				uint32 MaskHi = 0u;
				for (int32 li = 0; li < ActiveLightCount; ++li)
				{
					const FBrickGILightGPU& L = Upload->Lights[li];
					const uint32 LightType = uint32(L.Color_Type.W + 0.5f) & 3u;
					bool bTouches = (LightType == 0u);
					if (!bTouches)
					{
						const float Radius = FMath::Max(L.Position_Radius.W, 1.0f);
						const float Cx = FMath::Clamp(L.Position_Radius.X, BMin.X, BMax.X) - L.Position_Radius.X;
						const float Cy = FMath::Clamp(L.Position_Radius.Y, BMin.Y, BMax.Y) - L.Position_Radius.Y;
						const float Cz = FMath::Clamp(L.Position_Radius.Z, BMin.Z, BMax.Z) - L.Position_Radius.Z;
						bTouches = (Cx * Cx + Cy * Cy + Cz * Cz) <= (Radius * Radius);
					}
					if (bTouches)
					{
						if (li < 32) { MaskLo |= (1u << uint32(li)); }
						else         { MaskHi |= (1u << uint32(li - 32)); }
					}
				}
				BrickLightMasks[b] = FUintVector2(MaskLo, MaskHi);
			}
			FRDGBufferRef BrickLightMasksBuf = CreateStructuredBuffer(
				GraphBuilder, TEXT("BrickGI.LightingBrickLightMasks"),
				sizeof(FUintVector2), NumLightBricks,
				BrickLightMasks.GetData(), NumLightBricks * sizeof(FUintVector2));

			// Pack 4: Compact 8-byte FLightingFaceItem (uint2, -50% bandwidth across all 4 lighting passes!)
			FRDGBufferRef LightingFacesBuf = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), MaxLightingFaces), TEXT("BrickGI.LightingFaces"));
			// Spec 025 (P0-3B): Persistent self-resetting 2-uint counter ([0]=atomic reset in BuildIndirectArgs, [1]=latched count -> 0 ClearBuffer!)
			FRDGBufferRef FaceCounterBuf = PersistentLightingFaceCounter;
			// 2 indirect slots: Slot 0 = 64 faces/group (Direct/Scatter), Slot 1 = 8 faces/group (8-lane/face Radiosity!)
			FRDGBufferRef IndirectArgsBuf = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateIndirectDesc<FRHIDispatchIndirectParameters>(2), TEXT("BrickGI.LightingIndirectArgs"));

			// Spec 016 (Pack 9): Optional AsyncCompute queue overlap for Stage 2 LightingInjection
			const bool bUseAsyncLighting = (CVarBrickGIAsyncComputeLighting.GetValueOnRenderThread() != 0) && GSupportsEfficientAsyncCompute;
			const ERDGPassFlags LightingPassFlags = bUseAsyncLighting ? ERDGPassFlags::AsyncCompute : ERDGPassFlags::Compute;

			// Compact valid visible faces of scheduled bricks (Pack 5: 64-bit BrickVoxelBitMask skips 85-92% empty MappingAtlas reads!)
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickCompactLightingFacesCS::FParameters>();
				Params->LightingBricks = GraphBuilder.CreateSRV(LightBricksBuf);
				Params->BrickMappingAtlas = BrickMappingAtlas;
				Params->BrickPageTableTex = BrickPageTableTex;
				Params->BrickVoxelBitMask = BrickVoxelBitMask;
				Params->RWLightingFaces = GraphBuilder.CreateUAV(LightingFacesBuf);
				Params->RWLightingFaceCounter = GraphBuilder.CreateUAV(FaceCounterBuf, PF_R32_UINT);
				Params->NumLightingBricks = NumLightBricks;
				Params->MaxLightingFaces = MaxLightingFaces;
				TShaderMapRef<FBrickCompactLightingFacesCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("CompactLightingFaces"), LightingPassFlags, CS, Params,
					FIntVector(2, 2, int32(NumLightBricks * 2u)));
			}

			// Build indirect dispatch args
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickBuildIndirectArgsCS::FParameters>();
				Params->RWLightingFaceCounter = GraphBuilder.CreateUAV(FaceCounterBuf, PF_R32_UINT);
				Params->RWIndirectDispatchArgs = GraphBuilder.CreateUAV(IndirectArgsBuf, PF_R32_UINT);
				Params->MaxLightingFaces = MaxLightingFaces;
				TShaderMapRef<FBrickBuildIndirectArgsCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BuildIndirectArgs"), LightingPassFlags, CS, Params, FIntVector(1, 1, 1));
			}

			const bool bUseVoxelRTHDDA = (CVarBrickGIHDDAOpt.GetValueOnRenderThread() != 0);
			const bool bEnableRadiosity = (CVarBrickGIRadiosity.GetValueOnRenderThread() != 0);
			const bool bUseUnifiedLighting = bEnableRadiosity && (CVarBrickGIUnifiedLighting.GetValueOnRenderThread() != 0);
			const bool bDirectWriteAtlas = !bEnableRadiosity;

			// When AsyncComputeLighting=1, skip current-frame SceneColor rescue so Stage 2 has 0 dependency on Graphics BasePass!
			const bool bCanSampleSceneDirect = bAllowScreenDirectRescue && !bUseAsyncLighting &&
				SceneColorTarget && SceneColorTarget->HasBeenProduced() &&
				!EnumHasAnyFlags(SceneColorTarget->Desc.Flags, TexCreate_Memoryless) &&
				SceneDepthTex && SceneDepthTex->HasBeenProduced() &&
				!EnumHasAnyFlags(SceneDepthTex->Desc.Flags, TexCreate_Memoryless);
			const FIntPoint DirectViewSize = ViewRect.Size();

			if (bUseUnifiedLighting)
			{
				// Spec 018 (Pack 11): Fused BrickUnifiedLightingCS + Scatter (eliminates LightingDirectBuf + 1 pass & barrier!)
				FRDGBufferRef LightingStagingBuf = GraphBuilder.CreateBuffer(
					FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), MaxLightingFaces),
					TEXT("BrickGI.LightingStaging"));

				{
					const uint32 NumRadiosityRays = uint32(FMath::Clamp(CVarBrickGIRadiosityRays.GetValueOnRenderThread(), 4, 32));
					auto* Params = GraphBuilder.AllocParameters<FBrickUnifiedLightingCS::FParameters>();
					Params->IndirectArgs = IndirectArgsBuf;
					Params->LightingFacesSRV = GraphBuilder.CreateSRV(LightingFacesBuf);
					Params->LightingFaceCounterSRV = GraphBuilder.CreateSRV(FaceCounterBuf, PF_R32_UINT);
					Params->SceneLights = GraphBuilder.CreateSRV(LightsBuf);
					Params->LightingBrickLightMasks = GraphBuilder.CreateSRV(BrickLightMasksBuf);
					Params->BrickGroupBitMask = GraphBuilder.CreateSRV(BrickGroupBitMask);
					Params->BrickTexture = BrickTexture;
					Params->BrickBitMask = BrickBitMask;
					Params->BrickVoxelBitMask = BrickVoxelBitMask;
					Params->BrickOpacityAtlas = BrickOpacityAtlas;
					Params->BrickMappingAtlas = BrickMappingAtlas;
					Params->BrickPageTableTex = BrickPageTableTex;
					Params->BrickVisFacesAlbedo = VisFacesAlbedo;
					Params->BrickVisFacesNormal = VisFacesNormal;
					Params->BrickVisFacesLightingPrev = VisFacesLighting;
					Params->SceneColorTex = bCanSampleSceneDirect ? SceneColorTarget : GSystemTextures.GetBlackDummy(GraphBuilder);
					Params->SceneDepthTex = bCanSampleSceneDirect ? SceneDepthTex : GSystemTextures.GetBlackDummy(GraphBuilder);
					Params->GBufferBTex   = (bCanSampleSceneDirect && GBufferBTex) ? GBufferBTex : GSystemTextures.GetWhiteDummy(GraphBuilder);
					Params->RWLightingStagingOut = GraphBuilder.CreateUAV(LightingStagingBuf);
					Params->WorldToClip = FMatrix44f(ViewInfo.ViewMatrices.GetWorldToClip());
					Params->ViewRectMinSize = FVector4f(float(ViewRect.Min.X), float(ViewRect.Min.Y), float(DirectViewSize.X), float(DirectViewSize.Y));
					Params->InvDeviceZToWorldZTransform = FVector4f(ViewInfo.InvDeviceZToWorldZTransform);
					Params->CameraWorldPosCm = FVector3f(ViewInfo.ViewMatrices.GetViewOrigin());
					Params->PreExposure = ViewInfo.PreExposure;
					Params->HasSceneColorDirect = bCanSampleSceneDirect ? 1u : 0u;
					Params->HasGBufferB = (bCanSampleSceneDirect && GBufferBTex) ? 1u : 0u;
					Params->WorldOriginCm = Upload->WorldOriginCm;
					Params->VoxelSizeCm = Upload->VoxelSizeCm;
					Params->FaceWorldOriginCm = Upload->WorldOriginCm;
					Params->FaceVoxelSizeCm = Upload->VoxelSizeCm;
					Params->NearFaceWorldOriginCm = Upload->NearWorldOriginCm;
					Params->NearFaceVoxelSizeCm = Upload->NearVoxelSizeCm;
					Params->NearBrickStartIndex = MergedNearStartIndex;
					Params->SkyAmbientColor = SkyCol;
					Params->SkyIntensity = SkyIntensity;
					Params->View = ViewInfo.ViewUniformBuffer;
					SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, Params->SkyLightCubemap, Params->SkyLightCubemapSampler, Params->SkyLightCubemapMip, Params->SkyLightCubemapValid);
					Params->NumLightingBricks = NumLightBricks;
					Params->MaxLightingFaces = MaxLightingFaces;
					Params->NumLights = uint32(ActiveLightCount);
					Params->UsePerBrickLightMask = bUsePerBrickLightMask ? 1u : 0u;
					Params->StochasticDirectLights = (CVarBrickGIStochasticDirectLights.GetValueOnRenderThread() != 0) ? 1u : 0u;
					Params->EnableFoliageTranslucency = (CVarBrickGIFoliageTranslucency.GetValueOnRenderThread() != 0) ? 1u : 0u;
					Params->NumRadiosityRays = NumRadiosityRays;
					Params->EnableRadiosity = 1u;
					Params->FrameIndex = uint32(Upload->FrameIndex);
					FBrickUnifiedLightingCS::FPermutationDomain Perm;
					Perm.Set<FBrickUnifiedLightingCS::FUseVoxelRTHDDADim>(bUseVoxelRTHDDA);
					Perm.Set<FBrickUnifiedLightingCS::FUse8RaysDim>(NumRadiosityRays == 8u);
					TShaderMapRef<FBrickUnifiedLightingCS> CS(ShaderMap, Perm);
					FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BrickUnifiedLighting"), LightingPassFlags, CS, Params, IndirectArgsBuf, sizeof(FRHIDispatchIndirectParameters));
				}

				{
					auto* Params = GraphBuilder.AllocParameters<FBrickRadiosityScatterCS::FParameters>();
					Params->IndirectArgs = IndirectArgsBuf;
					Params->LightingFacesSRV = GraphBuilder.CreateSRV(LightingFacesBuf);
					Params->LightingFaceCounterSRV = GraphBuilder.CreateSRV(FaceCounterBuf, PF_R32_UINT);
					Params->LightingStagingSRV = GraphBuilder.CreateSRV(LightingStagingBuf);
					Params->RWBrickVisFacesLightingOut = GraphBuilder.CreateUAV(VisFacesLighting);
					Params->MaxLightingFaces = MaxLightingFaces;
					TShaderMapRef<FBrickRadiosityScatterCS> CS(ShaderMap);
					FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BrickRadiosityScatter"), LightingPassFlags, CS, Params, IndirectArgsBuf, 0);
				}
			}
			else
			{
			// Pack 4+5: Compact 8B FP16 LightingDirect buffer (omitted completely when Radiosity=0 -> direct write to VisFacesLighting!)
			FRDGBufferRef LightingDirectBuf = bDirectWriteAtlas
				? nullptr
				: GraphBuilder.CreateBuffer(
					FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), MaxLightingFaces),
					TEXT("BrickGI.LightingDirect"));

			// First Bounce Direct Lighting (HDDA ShadowRay + depth-validated on-screen SceneColor direct rescue)
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickDirectLightingCS::FParameters>();
				Params->IndirectArgs = IndirectArgsBuf;
				Params->LightingFacesSRV = GraphBuilder.CreateSRV(LightingFacesBuf);
				Params->LightingFaceCounterSRV = GraphBuilder.CreateSRV(FaceCounterBuf, PF_R32_UINT);
				Params->SceneLights = GraphBuilder.CreateSRV(LightsBuf);
				Params->LightingBrickLightMasks = GraphBuilder.CreateSRV(BrickLightMasksBuf);
				Params->BrickGroupBitMask = GraphBuilder.CreateSRV(BrickGroupBitMask);
				Params->BrickTexture = BrickTexture;
				Params->BrickBitMask = BrickBitMask;
				Params->BrickVoxelBitMask = BrickVoxelBitMask;
				Params->BrickOpacityAtlas = BrickOpacityAtlas;
				Params->BrickMappingAtlas = BrickMappingAtlas;
				Params->BrickPageTableTex = BrickPageTableTex;
				Params->BrickVisFacesAlbedo = VisFacesAlbedo;
				Params->BrickVisFacesNormal = VisFacesNormal;
				Params->SceneColorTex = bCanSampleSceneDirect ? SceneColorTarget : GSystemTextures.GetBlackDummy(GraphBuilder);
				Params->SceneDepthTex = bCanSampleSceneDirect ? SceneDepthTex : GSystemTextures.GetBlackDummy(GraphBuilder);
				Params->GBufferBTex   = (bCanSampleSceneDirect && GBufferBTex) ? GBufferBTex : GSystemTextures.GetWhiteDummy(GraphBuilder);
				Params->RWLightingDirectOut = bDirectWriteAtlas ? nullptr : GraphBuilder.CreateUAV(LightingDirectBuf);
				Params->RWBrickVisFacesLightingOut = bDirectWriteAtlas ? GraphBuilder.CreateUAV(VisFacesLighting) : nullptr;
				Params->WorldToClip = FMatrix44f(ViewInfo.ViewMatrices.GetWorldToClip());
				Params->ViewRectMinSize = FVector4f(float(ViewRect.Min.X), float(ViewRect.Min.Y), float(DirectViewSize.X), float(DirectViewSize.Y));
				Params->InvDeviceZToWorldZTransform = FVector4f(ViewInfo.InvDeviceZToWorldZTransform);
				Params->CameraWorldPosCm = FVector3f(ViewInfo.ViewMatrices.GetViewOrigin());
				Params->PreExposure = ViewInfo.PreExposure;
				Params->HasSceneColorDirect = bCanSampleSceneDirect ? 1u : 0u;
				Params->HasGBufferB = (bCanSampleSceneDirect && GBufferBTex) ? 1u : 0u;
				Params->WorldOriginCm = Upload->WorldOriginCm;
				Params->VoxelSizeCm = Upload->VoxelSizeCm;
				Params->NumLightingBricks = NumLightBricks;
				Params->MaxLightingFaces = MaxLightingFaces;
				Params->NumLights = uint32(ActiveLightCount);
				Params->UsePerBrickLightMask = bUsePerBrickLightMask ? 1u : 0u;
				Params->StochasticDirectLights = (CVarBrickGIStochasticDirectLights.GetValueOnRenderThread() != 0) ? 1u : 0u;
				Params->EnableFoliageTranslucency = (CVarBrickGIFoliageTranslucency.GetValueOnRenderThread() != 0) ? 1u : 0u;
				Params->FrameIndex = uint32(Upload->FrameIndex);
				FBrickDirectLightingCS::FPermutationDomain Perm;
				Perm.Set<FBrickDirectLightingCS::FUseVoxelRTHDDADim>(bUseVoxelRTHDDA);
				Perm.Set<FBrickDirectLightingCS::FDirectWriteAtlasDim>(bDirectWriteAtlas);
				TShaderMapRef<FBrickDirectLightingCS> CS(ShaderMap, Perm);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BrickDirectLighting"), LightingPassFlags, CS, Params, IndirectArgsBuf, 0);
			}

			// Multi-Bounce Radiosity (Pack 5: skipped completely when Radiosity=0 -> 0 staging, 0 Radiosity, 0 Scatter!)
			if (bEnableRadiosity)
			{
				FRDGBufferRef LightingStagingBuf = GraphBuilder.CreateBuffer(
					FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), MaxLightingFaces),
					TEXT("BrickGI.LightingStaging"));

				{
					const uint32 NumRadiosityRays = uint32(FMath::Clamp(CVarBrickGIRadiosityRays.GetValueOnRenderThread(), 4, 32));
					auto* Params = GraphBuilder.AllocParameters<FBrickRadiosityCS::FParameters>();
					Params->IndirectArgs = IndirectArgsBuf;
					Params->LightingFacesSRV = GraphBuilder.CreateSRV(LightingFacesBuf);
					Params->LightingFaceCounterSRV = GraphBuilder.CreateSRV(FaceCounterBuf, PF_R32_UINT);
					Params->BrickGroupBitMask = GraphBuilder.CreateSRV(BrickGroupBitMask);
					Params->BrickTexture = BrickTexture;
					Params->BrickBitMask = BrickBitMask;
					Params->BrickVoxelBitMask = BrickVoxelBitMask;
					Params->BrickOpacityAtlas = BrickOpacityAtlas;
					Params->BrickMappingAtlas = BrickMappingAtlas;
					Params->BrickPageTableTex = BrickPageTableTex;
					Params->BrickVisFacesAlbedo = VisFacesAlbedo;
					Params->BrickVisFacesNormal = VisFacesNormal;
					Params->LightingDirectSRV = GraphBuilder.CreateSRV(LightingDirectBuf);
					Params->BrickVisFacesLightingPrev = VisFacesLighting;
					Params->RWLightingStagingOut = GraphBuilder.CreateUAV(LightingStagingBuf);
					Params->WorldOriginCm = Upload->WorldOriginCm;
					Params->VoxelSizeCm = Upload->VoxelSizeCm;
					Params->SkyAmbientColor = SkyCol;
					Params->SkyIntensity = SkyIntensity;
					Params->View = ViewInfo.ViewUniformBuffer;
					SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, Params->SkyLightCubemap, Params->SkyLightCubemapSampler, Params->SkyLightCubemapMip, Params->SkyLightCubemapValid);
					Params->MaxLightingFaces = MaxLightingFaces;
					Params->NumRadiosityRays = NumRadiosityRays;
					Params->EnableRadiosity = 1u;
					Params->FrameIndex = uint32(Upload->FrameIndex);
					FBrickRadiosityCS::FPermutationDomain Perm;
					Perm.Set<FBrickRadiosityCS::FUseVoxelRTHDDADim>(bUseVoxelRTHDDA);
					Perm.Set<FBrickRadiosityCS::FUse8RaysDim>(NumRadiosityRays == 8u);
					TShaderMapRef<FBrickRadiosityCS> CS(ShaderMap, Perm);
					// Slot 1 (byte offset 12): 8 faces/group x 8 collaborative ray lanes/face!
					FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BrickRadiosity"), LightingPassFlags, CS, Params, IndirectArgsBuf, sizeof(FRHIDispatchIndirectParameters));
				}

				{
					auto* Params = GraphBuilder.AllocParameters<FBrickRadiosityScatterCS::FParameters>();
					Params->IndirectArgs = IndirectArgsBuf;
					Params->LightingFacesSRV = GraphBuilder.CreateSRV(LightingFacesBuf);
					Params->LightingFaceCounterSRV = GraphBuilder.CreateSRV(FaceCounterBuf, PF_R32_UINT);
					Params->LightingStagingSRV = GraphBuilder.CreateSRV(LightingStagingBuf);
					Params->RWBrickVisFacesLightingOut = GraphBuilder.CreateUAV(VisFacesLighting);
					Params->MaxLightingFaces = MaxLightingFaces;
					TShaderMapRef<FBrickRadiosityScatterCS> CS(ShaderMap);
					FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BrickRadiosityScatter"), LightingPassFlags, CS, Params, IndirectArgsBuf, 0);
				}
			}
			}
		}
	}

	// Spec 019 + 022 (Pack 12/15): Cascade 0 Near High-Res Clipmap Lighting Injection with Per-Brick 64-bit Light Mask, Shared LightsBuf & AsyncCompute
	if (bRunNearLighting)
	{
		RDG_EVENT_SCOPE(GraphBuilder, "BrickGI.NearCascadeLighting");
		const uint32 NumNearLight = uint32(Upload->NearBricksToLight.Num());
		uint32 MaxNearFaces = 0u;
		for (const FBrickGIDispatchBrickGPU& LitCmd : Upload->NearBricksToLight)
		{
			MaxNearFaces += FMath::Max<uint32>(LitCmd.PageCount, 1u) * 64u;
		}
		MaxNearFaces = FMath::Max<uint32>(MaxNearFaces, 64u);

		FRDGBufferRef NearLightBricksBuf = CreateStructuredBuffer(
			GraphBuilder, TEXT("BrickGI.NearLightingBricks"),
			sizeof(FBrickGIDispatchBrickGPU), NumNearLight,
			Upload->NearBricksToLight.GetData(), NumNearLight * sizeof(FBrickGIDispatchBrickGPU));

		const bool bUsePerBrickLightMask = (CVarBrickGIPerBrickLightCulling.GetValueOnRenderThread() != 0);
		const int32 ActiveLightCount = FMath::Min(Upload->Lights.Num(), 64);
		TArray<FUintVector2> NearLightMasks;
		NearLightMasks.SetNumUninitialized(NumNearLight);
		const float NearBrickCellCm = Upload->NearVoxelSizeCm * float(BrickGIConstants::BrickVoxelDim);
		const float NearMarginCm = Upload->NearVoxelSizeCm * 0.75f;
		for (uint32 b = 0u; b < NumNearLight; ++b)
		{
			if (!bUsePerBrickLightMask || ActiveLightCount == 0)
			{
				NearLightMasks[b] = FUintVector2(0xFFFFFFFFu, 0xFFFFFFFFu);
				continue;
			}
			const FIntVector3& BC = Upload->NearBricksToLight[b].BrickCoord;
			const FVector3f BMin(
				Upload->NearWorldOriginCm.X + float(BC.X) * NearBrickCellCm - NearMarginCm,
				Upload->NearWorldOriginCm.Y + float(BC.Y) * NearBrickCellCm - NearMarginCm,
				Upload->NearWorldOriginCm.Z + float(BC.Z) * NearBrickCellCm - NearMarginCm);
			const FVector3f BMax(
				Upload->NearWorldOriginCm.X + float(BC.X + 1) * NearBrickCellCm + NearMarginCm,
				Upload->NearWorldOriginCm.Y + float(BC.Y + 1) * NearBrickCellCm + NearMarginCm,
				Upload->NearWorldOriginCm.Z + float(BC.Z + 1) * NearBrickCellCm + NearMarginCm);

			uint32 MaskLo = 0u;
			uint32 MaskHi = 0u;
			for (int32 li = 0; li < ActiveLightCount; ++li)
			{
				const FBrickGILightGPU& L = Upload->Lights[li];
				const uint32 LightType = uint32(L.Color_Type.W + 0.5f) & 3u;
				bool bTouches = (LightType == 0u);
				if (!bTouches)
				{
					const float Radius = FMath::Max(L.Position_Radius.W, 1.0f);
					const float Cx = FMath::Clamp(L.Position_Radius.X, BMin.X, BMax.X) - L.Position_Radius.X;
					const float Cy = FMath::Clamp(L.Position_Radius.Y, BMin.Y, BMax.Y) - L.Position_Radius.Y;
					const float Cz = FMath::Clamp(L.Position_Radius.Z, BMin.Z, BMax.Z) - L.Position_Radius.Z;
					bTouches = (Cx * Cx + Cy * Cy + Cz * Cz) <= (Radius * Radius);
				}
				if (bTouches)
				{
					if (li < 32) { MaskLo |= (1u << uint32(li)); }
					else         { MaskHi |= (1u << uint32(li - 32)); }
				}
			}
			NearLightMasks[b] = FUintVector2(MaskLo, MaskHi);
		}
		FRDGBufferRef NearMasksBuf = CreateStructuredBuffer(
			GraphBuilder, TEXT("BrickGI.NearBrickLightMasks"),
			sizeof(FUintVector2), NumNearLight,
			NearLightMasks.GetData(), NumNearLight * sizeof(FUintVector2));

		const bool bUseAsyncNearLighting = (CVarBrickGIAsyncComputeLighting.GetValueOnRenderThread() != 0) && GSupportsEfficientAsyncCompute;
		const ERDGPassFlags NearLightingFlags = bUseAsyncNearLighting ? ERDGPassFlags::AsyncCompute : ERDGPassFlags::Compute;

		FRDGBufferRef NearFacesBuf = GraphBuilder.CreateBuffer(
			FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), MaxNearFaces), TEXT("BrickGI.NearLightingFaces"));
		FRDGBufferRef NearCounterBuf = PersistentLightingFaceCounter;
		FRDGBufferRef NearIndirectBuf = GraphBuilder.CreateBuffer(
			FRDGBufferDesc::CreateIndirectDesc<FRHIDispatchIndirectParameters>(2), TEXT("BrickGI.NearLightingIndirectArgs"));

		{
			auto* Params = GraphBuilder.AllocParameters<FBrickCompactLightingFacesCS::FParameters>();
			Params->LightingBricks = GraphBuilder.CreateSRV(NearLightBricksBuf);
			Params->BrickMappingAtlas = BrickMappingAtlas;
			Params->BrickPageTableTex = BrickPageTableTex;
			Params->BrickVoxelBitMask = BrickVoxelBitMask;
			Params->RWLightingFaces = GraphBuilder.CreateUAV(NearFacesBuf);
			Params->RWLightingFaceCounter = GraphBuilder.CreateUAV(NearCounterBuf, PF_R32_UINT);
			Params->NumLightingBricks = NumNearLight;
			Params->MaxLightingFaces = MaxNearFaces;
			TShaderMapRef<FBrickCompactLightingFacesCS> CS(ShaderMap);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("NearCompactLightingFaces"), NearLightingFlags, CS, Params,
				FIntVector(2, 2, int32(NumNearLight * 2u)));
		}
		{
			auto* Params = GraphBuilder.AllocParameters<FBrickBuildIndirectArgsCS::FParameters>();
			Params->RWLightingFaceCounter = GraphBuilder.CreateUAV(NearCounterBuf, PF_R32_UINT);
			Params->RWIndirectDispatchArgs = GraphBuilder.CreateUAV(NearIndirectBuf, PF_R32_UINT);
			Params->MaxLightingFaces = MaxNearFaces;
			TShaderMapRef<FBrickBuildIndirectArgsCS> CS(ShaderMap);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("NearBuildIndirectArgs"), NearLightingFlags, CS, Params, FIntVector(1, 1, 1));
		}
		{
			FRDGBufferRef NearStagingBuf = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), MaxNearFaces), TEXT("BrickGI.NearLightingStaging"));
			const bool bUseVoxelRTHDDA = (CVarBrickGIHDDAOpt.GetValueOnRenderThread() != 0);
			const uint32 NumRadiosityRays = uint32(FMath::Clamp(CVarBrickGIRadiosityRays.GetValueOnRenderThread(), 4, 32));
			auto* Params = GraphBuilder.AllocParameters<FBrickUnifiedLightingCS::FParameters>();
			Params->IndirectArgs = NearIndirectBuf;
			Params->LightingFacesSRV = GraphBuilder.CreateSRV(NearFacesBuf);
			Params->LightingFaceCounterSRV = GraphBuilder.CreateSRV(NearCounterBuf, PF_R32_UINT);
			Params->SceneLights = GraphBuilder.CreateSRV(SharedLightsBuf);
			Params->LightingBrickLightMasks = GraphBuilder.CreateSRV(NearMasksBuf);
			Params->BrickGroupBitMask = GraphBuilder.CreateSRV(BrickGroupBitMask);
			Params->BrickTexture = BrickTexture;
			Params->BrickBitMask = BrickBitMask;
			Params->BrickVoxelBitMask = BrickVoxelBitMask;
			Params->BrickOpacityAtlas = BrickOpacityAtlas;
			Params->BrickMappingAtlas = BrickMappingAtlas;
			Params->BrickPageTableTex = BrickPageTableTex;
			Params->BrickVisFacesAlbedo = VisFacesAlbedo;
			Params->BrickVisFacesNormal = VisFacesNormal;
			Params->BrickVisFacesLightingPrev = VisFacesLighting;
			Params->SceneColorTex = GSystemTextures.GetBlackDummy(GraphBuilder);
			Params->SceneDepthTex = GSystemTextures.GetBlackDummy(GraphBuilder);
			Params->GBufferBTex = GSystemTextures.GetWhiteDummy(GraphBuilder);
			Params->RWLightingStagingOut = GraphBuilder.CreateUAV(NearStagingBuf);
			Params->WorldToClip = FMatrix44f(ViewInfo.ViewMatrices.GetWorldToClip());
			Params->ViewRectMinSize = FVector4f(float(ViewRect.Min.X), float(ViewRect.Min.Y), float(ViewRect.Width()), float(ViewRect.Height()));
			Params->InvDeviceZToWorldZTransform = FVector4f(ViewInfo.InvDeviceZToWorldZTransform);
			Params->CameraWorldPosCm = FVector3f(ViewInfo.ViewMatrices.GetViewOrigin());
			Params->PreExposure = ViewInfo.PreExposure;
			Params->HasSceneColorDirect = 0u;
			Params->HasGBufferB = 0u;
			Params->WorldOriginCm = Upload->WorldOriginCm;
			Params->VoxelSizeCm = Upload->VoxelSizeCm;
			Params->FaceWorldOriginCm = Upload->NearWorldOriginCm;
			Params->FaceVoxelSizeCm = Upload->NearVoxelSizeCm;
			Params->NearFaceWorldOriginCm = Upload->NearWorldOriginCm;
			Params->NearFaceVoxelSizeCm = Upload->NearVoxelSizeCm;
			Params->NearBrickStartIndex = 0xFFFFFFFFu;
			Params->SkyAmbientColor = SkyCol;
			Params->SkyIntensity = SkyIntensity;
			Params->View = ViewInfo.ViewUniformBuffer;
			SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, Params->SkyLightCubemap, Params->SkyLightCubemapSampler, Params->SkyLightCubemapMip, Params->SkyLightCubemapValid);
			Params->NumLightingBricks = NumNearLight;
			Params->MaxLightingFaces = MaxNearFaces;
			Params->NumLights = uint32(ActiveLightCount);
			Params->UsePerBrickLightMask = bUsePerBrickLightMask ? 1u : 0u;
			Params->StochasticDirectLights = (CVarBrickGIStochasticDirectLights.GetValueOnRenderThread() != 0) ? 1u : 0u;
			Params->EnableFoliageTranslucency = (CVarBrickGIFoliageTranslucency.GetValueOnRenderThread() != 0) ? 1u : 0u;
			Params->NumRadiosityRays = NumRadiosityRays;
			Params->EnableRadiosity = (CVarBrickGIRadiosity.GetValueOnRenderThread() != 0) ? 1u : 0u;
			Params->FrameIndex = uint32(Upload->FrameIndex);
			FBrickUnifiedLightingCS::FPermutationDomain Perm;
			Perm.Set<FBrickUnifiedLightingCS::FUseVoxelRTHDDADim>(bUseVoxelRTHDDA);
			Perm.Set<FBrickUnifiedLightingCS::FUse8RaysDim>(NumRadiosityRays == 8u);
			TShaderMapRef<FBrickUnifiedLightingCS> CS(ShaderMap, Perm);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("NearUnifiedLighting"), NearLightingFlags, CS, Params, NearIndirectBuf, sizeof(FRHIDispatchIndirectParameters));

			auto* ScatParams = GraphBuilder.AllocParameters<FBrickRadiosityScatterCS::FParameters>();
			ScatParams->IndirectArgs = NearIndirectBuf;
			ScatParams->LightingFacesSRV = GraphBuilder.CreateSRV(NearFacesBuf);
			ScatParams->LightingFaceCounterSRV = GraphBuilder.CreateSRV(NearCounterBuf, PF_R32_UINT);
			ScatParams->LightingStagingSRV = GraphBuilder.CreateSRV(NearStagingBuf);
			ScatParams->RWBrickVisFacesLightingOut = GraphBuilder.CreateUAV(VisFacesLighting);
			ScatParams->MaxLightingFaces = MaxNearFaces;
			TShaderMapRef<FBrickRadiosityScatterCS> ScatCS(ShaderMap);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("NearRadiosityScatter"), NearLightingFlags, ScatCS, ScatParams, NearIndirectBuf, 0);
		}
	}

	// ========================================================================
	// STAGE 3: SCREEN PROBE FINAL GATHER + TEMPORAL COMPOSITE
	// ========================================================================
	const uint64 T_FG0 = bCpuProf ? FPlatformTime::Cycles64() : 0;
	if (bCpuProf) { RT_LightCycles = T_FG0 - RT_Start - RT_VoxCycles; }
	RDG_EVENT_SCOPE(GraphBuilder, "BrickGI.FinalGather");

	// Spec 004: Octa supersedes L1SH; Spec 012: NeuralProbe (17D latent + Micro-KPCN) supersedes L1SH when Octa=0 & Adaptive=0.
	const bool bUseOcta = (CVarBrickGIOcta.GetValueOnRenderThread() != 0);
	const bool bUseOctaSHConv = bUseOcta && (CVarBrickGIOctaSHConv.GetValueOnRenderThread() != 0);
	const bool bUseOctaStochastic = bUseOcta && (CVarBrickGIOctaStochastic.GetValueOnRenderThread() != 0);
	const bool bUseAdaptiveProbes = (CVarBrickGIAdaptiveProbes.GetValueOnRenderThread() != 0);
	const bool bUseNeuralProbe = !bUseOcta && !bUseAdaptiveProbes && (CVarBrickGINeuralProbe.GetValueOnRenderThread() != 0);
	const bool bUseNeuralKPCN = bUseNeuralProbe && (CVarBrickGINeuralKPCN.GetValueOnRenderThread() != 0);
	const bool bUseL1SH = !bUseOcta && !bUseNeuralProbe && (CVarBrickGIL1SH.GetValueOnRenderThread() != 0);
	const bool bUseHalfRes = (CVarBrickGIHalfRes.GetValueOnRenderThread() != 0);
	const uint32 HalfResShift = bUseHalfRes ? 1u : 0u;
	const uint32 DebugView = uint32(FMath::Clamp(CVarBrickGIDebugView.GetValueOnRenderThread(), 0, 7));
	const uint32 ScreenTraceQuality = (CVarBrickGIScreenTraceQuality.GetValueOnRenderThread() != 0) ? 1u : 0u;
	const bool bUseSpecularGI = (CVarBrickGISpecularGI.GetValueOnRenderThread() != 0) && (DebugView == 0u);
	const bool bUseNeuralSpecular = bUseNeuralProbe && bUseSpecularGI && (CVarBrickGINeuralSpecular.GetValueOnRenderThread() != 0);
	const float SpecularIntensity = CVarBrickGISpecularIntensity.GetValueOnRenderThread();
	const float SpecularMaxRoughness = FMath::Clamp(CVarBrickGISpecularMaxRoughness.GetValueOnRenderThread(), 0.05f, 0.99f);
	const float NeuralMirrorMaxR = bUseNeuralSpecular
		? FMath::Clamp(CVarBrickGINeuralMirrorMaxRoughness.GetValueOnRenderThread(), 0.0f, SpecularMaxRoughness)
		: 0.0f;
	const bool bWillTraceSpecularHitDist = bUseSpecularGI && (!bUseNeuralSpecular || NeuralMirrorMaxR > 0.0f);
	const bool bUseMiniHZB = (CVarBrickGIMiniHZB.GetValueOnRenderThread() != 0) && bWillTraceSpecularHitDist;
	const bool bUseMirrorTemporalReuse = (CVarBrickGIMirrorTemporalReuse.GetValueOnRenderThread() != 0) && bWillTraceSpecularHitDist;
	const bool bUseTranslucencyVolume = (CVarBrickGITranslucencyVolumeGI.GetValueOnRenderThread() != 0) || (DebugView == 7u);
	const int32 RawNeuralRays = CVarBrickGIProbeRayCount.GetValueOnRenderThread();
	const int32 NeuralRayMode = (RawNeuralRays == 8) ? 2 : ((RawNeuralRays == 32) ? 0 : 1); // 0=32-Ray, 1=16-Ray(default), 2=8-Ray

	const FIntPoint ViewSize = ViewRect.Size();
	const FIntPoint GIMapSize = bUseHalfRes
		? FIntPoint(FMath::DivideAndRoundUp(ViewSize.X, 2), FMath::DivideAndRoundUp(ViewSize.Y, 2))
		: ViewSize;
	const FIntPoint ProbeGridSize(
		FMath::DivideAndRoundUp(ViewSize.X, BrickGIConstants::ScreenProbeTileSize),
		FMath::DivideAndRoundUp(ViewSize.Y, BrickGIConstants::ScreenProbeTileSize));
	const int32 AdaptiveRows = bUseAdaptiveProbes ? FMath::Max(1, FMath::DivideAndRoundUp(ProbeGridSize.Y, 4)) : 0;
	const FIntPoint ProbeAtlasGridSize(ProbeGridSize.X, ProbeGridSize.Y + AdaptiveRows);
	const uint32 NumUniformProbes = uint32(ProbeGridSize.X * ProbeGridSize.Y);
	const uint32 MaxAdaptiveProbes = uint32(ProbeGridSize.X * AdaptiveRows);

	const FIntPoint MipSize(FMath::Max(1, ProbeGridSize.X >> 1), FMath::Max(1, ProbeGridSize.Y >> 1));
	const FIntPoint ProbeAtlasSize = ProbeAtlasGridSize * BrickGIConstants::ScreenProbeOctDim;
	const FIntPoint SHExtent = bUseL1SH ? ProbeAtlasGridSize : FIntPoint(1, 1);
	const FIntPoint SHMipExtent = bUseL1SH ? MipSize : FIntPoint(1, 1);
	const FIntPoint ProbeDebugAtlasSize = (DebugView == 3u) ? ProbeAtlasSize : FIntPoint(1, 1);

	const ETextureCreateFlags TexFlags = TexCreate_ShaderResource | TexCreate_UAV;
	// Pack 4: Unified 64-bit ProbeGeoTex (PF_R32G32_UINT = RelPos 3xFP16 + Oct8-8 Normal) eliminates ProbeNormalState & ProbeNormalMip (-50% probe geo loads!)
	const FRDGTextureDesc ProbeGeoDesc      = FRDGTextureDesc::Create2D(ProbeAtlasGridSize, PF_R32G32_UINT,   FClearValueBinding::None, TexFlags);
	const FRDGTextureDesc ProbeStateDesc    = FRDGTextureDesc::Create2D(ProbeAtlasGridSize, PF_R8_UINT,       FClearValueBinding::None, TexFlags);
	const FRDGTextureDesc ProbeIrrDesc      = FRDGTextureDesc::Create2D(ProbeAtlasGridSize, PF_FloatR11G11B10, FClearValueBinding::None, TexFlags);
	const FRDGTextureDesc ProbeSHYDesc      = FRDGTextureDesc::Create2D(SHExtent,           PF_FloatRGBA,     FClearValueBinding::None, TexFlags);
	const FRDGTextureDesc ProbeSHChromaDesc = FRDGTextureDesc::Create2D(SHExtent,           PF_G16R16F,       FClearValueBinding::None, TexFlags);
	const FIntPoint NeuralLatentExtent      = bUseNeuralProbe ? (ProbeGridSize * 2) : FIntPoint(1, 1);
	const FIntPoint NeuralAuxExtent         = bUseNeuralProbe ? ProbeGridSize : FIntPoint(1, 1);
	const FRDGTextureDesc ProbeLatentDesc   = FRDGTextureDesc::Create2D(NeuralLatentExtent, PF_FloatRGBA,     FClearValueBinding::None, TexFlags);
	const FRDGTextureDesc ProbeLatentAuxDesc = FRDGTextureDesc::Create2D(NeuralAuxExtent,   PF_FloatRGBA,     FClearValueBinding::None, TexFlags);
	const FRDGTextureDesc ProbeRadDesc      = FRDGTextureDesc::Create2D(ProbeAtlasSize,     PF_FloatR11G11B10,FClearValueBinding::None, TexFlags);
	const FRDGTextureDesc ProbeDebugRadDesc = FRDGTextureDesc::Create2D(ProbeDebugAtlasSize, PF_FloatR11G11B10, FClearValueBinding::None, TexFlags);
	const FRDGTextureDesc MipIrrDesc        = FRDGTextureDesc::Create2D(MipSize,     PF_FloatR11G11B10, FClearValueBinding::None, TexFlags);
	const FRDGTextureDesc MipGeoDesc        = FRDGTextureDesc::Create2D(MipSize,     PF_R32G32_UINT,    FClearValueBinding::None, TexFlags);
	const FRDGTextureDesc MipSHYDesc        = FRDGTextureDesc::Create2D(SHMipExtent, PF_FloatRGBA,      FClearValueBinding::None, TexFlags);
	const FRDGTextureDesc MipSHChromaDesc   = FRDGTextureDesc::Create2D(SHMipExtent, PF_G16R16F,        FClearValueBinding::None, TexFlags);
	const FRDGTextureDesc HistoryColorDesc  = FRDGTextureDesc::Create2D(GIMapSize,   PF_FloatR11G11B10, FClearValueBinding::None, TexFlags);
	const FRDGTextureDesc HistoryDepthDesc  = FRDGTextureDesc::Create2D(GIMapSize,   PF_R16F,           FClearValueBinding::None, TexFlags);

	const bool bIntegrateDebugView  = (DebugView == 2u || DebugView == 5u || DebugView == 6u);
	const bool bUseCompactTraceList = !bUseOcta;
	const bool bUseFusedGenReproj   = !bUseAdaptiveProbes && !bUseOcta;
	const bool bUseFusedFilterMip   = !bUseAdaptiveProbes && !bUseOcta && !bIntegrateDebugView;
	const bool bNeedScalarFiltered  = !bUseNeuralProbe && (!bUseFusedFilterMip || !bUseL1SH);

	FRDGTextureRef ProbeGeo                = GraphBuilder.CreateTexture(ProbeGeoDesc,   TEXT("BrickGI.ProbeGeo"));
	FRDGTextureRef ProbeState              = bUseFusedGenReproj ? nullptr : GraphBuilder.CreateTexture(ProbeStateDesc, TEXT("BrickGI.ProbeState"));
	FRDGTextureRef ProbeIrradianceReproj   = bUseCompactTraceList ? nullptr : GraphBuilder.CreateTexture(ProbeIrrDesc, TEXT("BrickGI.ProbeIrradianceReproj"));
	FRDGTextureRef ProbeIrradiance         = bUseNeuralProbe ? nullptr : GraphBuilder.CreateTexture(ProbeIrrDesc, TEXT("BrickGI.ProbeIrradiance"));
	FRDGTextureRef ProbeIrradianceFiltered = bNeedScalarFiltered ? GraphBuilder.CreateTexture(ProbeIrrDesc, TEXT("BrickGI.ProbeIrradianceFiltered")) : nullptr;

	FRDGTextureRef ProbeSHReproj_Y      = (bUseL1SH && !bUseCompactTraceList) ? GraphBuilder.CreateTexture(ProbeSHYDesc,      TEXT("BrickGI.ProbeSHReproj_Y"))      : nullptr;
	FRDGTextureRef ProbeSHReproj_Chroma = (bUseL1SH && !bUseCompactTraceList) ? GraphBuilder.CreateTexture(ProbeSHChromaDesc, TEXT("BrickGI.ProbeSHReproj_Chroma")) : nullptr;
	FRDGTextureRef ProbeSH_Y            = bUseL1SH ? GraphBuilder.CreateTexture(ProbeSHYDesc,      TEXT("BrickGI.ProbeSH_Y"))            : nullptr;
	FRDGTextureRef ProbeSH_Chroma       = bUseL1SH ? GraphBuilder.CreateTexture(ProbeSHChromaDesc, TEXT("BrickGI.ProbeSH_Chroma"))       : nullptr;
	FRDGTextureRef ProbeSHFiltered_Y      = bUseL1SH ? GraphBuilder.CreateTexture(ProbeSHYDesc,      TEXT("BrickGI.ProbeSHFiltered_Y"))      : nullptr;
	FRDGTextureRef ProbeSHFiltered_Chroma = bUseL1SH ? GraphBuilder.CreateTexture(ProbeSHChromaDesc, TEXT("BrickGI.ProbeSHFiltered_Chroma")) : nullptr;
	FRDGTextureRef ProbeSHMip_Y           = bUseL1SH ? GraphBuilder.CreateTexture(MipSHYDesc,        TEXT("BrickGI.ProbeSHMip_Y"))           : nullptr;
	FRDGTextureRef ProbeSHMip_Chroma      = bUseL1SH ? GraphBuilder.CreateTexture(MipSHChromaDesc,   TEXT("BrickGI.ProbeSHMip_Chroma"))      : nullptr;

	// Spec 012: 2x2 cache-line-aligned 17D Neural Directional Latent + Probe-Space decoded Diffuse (RGB + TempDelta)
	FRDGTextureRef ProbeLatent            = bUseNeuralProbe ? GraphBuilder.CreateTexture(ProbeLatentDesc,    TEXT("BrickGI.ProbeLatent"))            : nullptr;
	FRDGTextureRef ProbeLatentAux         = bUseNeuralProbe ? GraphBuilder.CreateTexture(ProbeLatentAuxDesc, TEXT("BrickGI.ProbeLatentAux"))         : nullptr;
	FRDGTextureRef ProbeLatentFiltered    = (bUseNeuralProbe && bUseNeuralSpecular) ? GraphBuilder.CreateTexture(ProbeLatentDesc, TEXT("BrickGI.ProbeLatentFiltered")) : nullptr;
	FRDGTextureRef ProbeLatentAuxFiltered = bUseNeuralProbe ? GraphBuilder.CreateTexture(ProbeLatentAuxDesc, TEXT("BrickGI.ProbeLatentAuxFiltered")) : nullptr;
	FRDGTextureRef ProbeNeuralDiffuse     = bUseNeuralProbe ? GraphBuilder.CreateTexture(ProbeLatentAuxDesc, TEXT("BrickGI.ProbeNeuralDiffuse"))     : nullptr;

	FRDGTextureRef ProbeRadianceAtlas = (!bUseNeuralProbe && DebugView != 0u)
		? GraphBuilder.CreateTexture(ProbeDebugRadDesc, TEXT("BrickGI.ProbeRadianceAtlas"))
		: GSystemTextures.GetBlackDummy(GraphBuilder);
	if (!bUseNeuralProbe && DebugView == 3u)
	{
		AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(ProbeRadianceAtlas), FLinearColor::Black);
	}
	FRDGTextureRef ProbeIrradianceMip      = (bNeedScalarFiltered || bUseNeuralProbe) ? GraphBuilder.CreateTexture(MipIrrDesc, TEXT("BrickGI.ProbeIrradianceMip")) : nullptr;
	FRDGTextureRef ProbeGeoMip             = GraphBuilder.CreateTexture(MipGeoDesc,       TEXT("BrickGI.ProbeGeoMip"));
	FRDGTextureRef IndirectHistoryOut      = GraphBuilder.CreateTexture(HistoryColorDesc, TEXT("BrickGI.IndirectHistoryOut"));
	FRDGTextureRef IndirectHistoryDepthOut = GraphBuilder.CreateTexture(HistoryDepthDesc, TEXT("BrickGI.IndirectHistoryDepthOut"));
	FRDGTextureRef SpecularHistoryOut      = bUseSpecularGI ? GraphBuilder.CreateTexture(HistoryColorDesc, TEXT("BrickGI.SpecularHistoryOut")) : nullptr;

	// Spec 004 v2: world-space pre-convolved Irradiance Octahedron (6x6 + 1px border = 8x8 per probe).
	// OctaTemporal holds pure temporal history (extracted to PrevOcta); OctaFiltered feeds Integrate only!
	FRDGTextureRef OctaReproj   = bUseOcta ? GraphBuilder.CreateTexture(ProbeRadDesc, TEXT("BrickGI.OctaReproj"))   : nullptr;
	FRDGTextureRef OctaTemporal = bUseOcta ? GraphBuilder.CreateTexture(ProbeRadDesc, TEXT("BrickGI.OctaTemporal")) : nullptr;
	FRDGTextureRef OctaFiltered = bUseOcta ? GraphBuilder.CreateTexture(ProbeRadDesc, TEXT("BrickGI.OctaFiltered")) : nullptr;

	// Pack 10 P0: Per-view heap-stable temporal history (TSharedPtr prevents TMap rehash & mid-graph eviction from
	// invalidating raw &ViewHist->Prev* pointers queued into FRDGBuilder::ExtractedTextures!).
	const FBrickGIGraphPoolState* ActiveGraphState = GraphBuilder.Blackboard.Get<FBrickGIGraphPoolState>();
	const uint64 CurrentGraphId = ActiveGraphState ? ActiveGraphState->GraphId : 0;
	const void* ViewKey = InView.State ? static_cast<const void*>(InView.State) : static_cast<const void*>(InView.Family);
	if (GPUPool.ViewHistories.Num() > 8 && !GPUPool.ViewHistories.Contains(ViewKey))
	{
		GPUPool.ReleaseAllHistories(CurrentGraphId);
	}
	TSharedPtr<FBrickGIViewHistory>& ViewHistPtr = GPUPool.ViewHistories.FindOrAdd(ViewKey);
	if (!ViewHistPtr.IsValid())
	{
		ViewHistPtr = MakeShared<FBrickGIViewHistory>();
	}
	FBrickGIViewHistory& ViewHist = *ViewHistPtr;
	const bool bAlreadyExtractedThisGraph = (CurrentGraphId != 0 && ViewHist.LastExtractedGraphId == CurrentGraphId);

	const FVector CurCamOrigin  = ViewInfo.ViewMatrices.GetViewOrigin();
	const FVector CurCamForward = ViewInfo.GetViewDirection();
	const bool bCameraCutOrTeleport = ViewInfo.bCameraCut ||
		(ViewHist.bHasValidHistory &&
		 (FVector::DistSquared(CurCamOrigin, ViewHist.PrevCameraOrigin) > FMath::Square(300.0) ||
		  FVector::DotProduct(CurCamForward, ViewHist.PrevCameraForward) < 0.25));

	const bool bHistoryMatches = !bAlreadyExtractedThisGraph &&
		ViewHist.bHasValidHistory &&
		!bCameraCutOrTeleport &&
		ViewHist.LastViewSize == ViewSize &&
		ViewHist.LastGIMapSize == GIMapSize &&
		ViewHist.LastProbeGridSize == ProbeGridSize &&
		ViewHist.LastAtlasGridSize == ProbeAtlasGridSize &&
		ViewHist.bLastL1SH == bUseL1SH &&
		ViewHist.bLastOcta == bUseOcta &&
		ViewHist.bLastNeuralProbe == bUseNeuralProbe &&
		ViewHist.bLastAdaptiveProbes == bUseAdaptiveProbes &&
		ViewHist.PrevProbeGeo.IsValid() &&
		(bUseNeuralProbe || ViewHist.PrevProbeIrradiance.IsValid()) &&
		(!bUseL1SH || (ViewHist.PrevProbeSH_Y.IsValid() && ViewHist.PrevProbeSH_Chroma.IsValid())) &&
		(!bUseNeuralProbe || (ViewHist.PrevProbeLatent.IsValid() && ViewHist.PrevProbeLatentAux.IsValid())) &&
		(!bUseOcta || ViewHist.PrevOcta.IsValid()) &&
		ViewHist.PrevIndirectHistory.IsValid() &&
		ViewHist.PrevIndirectHistoryDepth.IsValid();

	FRDGTextureRef PrevProbeGeo  = bHistoryMatches ? GraphBuilder.RegisterExternalTexture(ViewHist.PrevProbeGeo)        : GraphBuilder.CreateTexture(ProbeGeoDesc,  TEXT("BrickGI.DummyPrevGeo"));
	FRDGTextureRef PrevProbeIrr  = bUseNeuralProbe ? nullptr : (bHistoryMatches ? GraphBuilder.RegisterExternalTexture(ViewHist.PrevProbeIrradiance) : GraphBuilder.CreateTexture(ProbeIrrDesc, TEXT("BrickGI.DummyPrevIrr")));
	FRDGTextureRef PrevProbeSH_Y      = !bUseL1SH ? nullptr : (bHistoryMatches ? GraphBuilder.RegisterExternalTexture(ViewHist.PrevProbeSH_Y)      : GraphBuilder.CreateTexture(ProbeSHYDesc,      TEXT("BrickGI.DummyPrevSH_Y")));
	FRDGTextureRef PrevProbeSH_Chroma = !bUseL1SH ? nullptr : (bHistoryMatches ? GraphBuilder.RegisterExternalTexture(ViewHist.PrevProbeSH_Chroma) : GraphBuilder.CreateTexture(ProbeSHChromaDesc, TEXT("BrickGI.DummyPrevSH_Chroma")));
	FRDGTextureRef PrevProbeLatent    = !bUseNeuralProbe ? nullptr : (bHistoryMatches ? GraphBuilder.RegisterExternalTexture(ViewHist.PrevProbeLatent)    : GraphBuilder.CreateTexture(ProbeLatentDesc,    TEXT("BrickGI.DummyPrevLatent")));
	FRDGTextureRef PrevProbeLatentAux = !bUseNeuralProbe ? nullptr : (bHistoryMatches ? GraphBuilder.RegisterExternalTexture(ViewHist.PrevProbeLatentAux) : GraphBuilder.CreateTexture(ProbeLatentAuxDesc, TEXT("BrickGI.DummyPrevLatentAux")));
	FRDGTextureRef PrevOcta = !bUseOcta ? nullptr : (bHistoryMatches ? GraphBuilder.RegisterExternalTexture(ViewHist.PrevOcta) : GraphBuilder.CreateTexture(ProbeRadDesc, TEXT("BrickGI.DummyPrevOcta")));
	FRDGTextureRef PrevIndirect      = bHistoryMatches ? GraphBuilder.RegisterExternalTexture(ViewHist.PrevIndirectHistory)      : GraphBuilder.CreateTexture(HistoryColorDesc, TEXT("BrickGI.DummyPrevIndir"));
	FRDGTextureRef PrevIndirectDepth = bHistoryMatches ? GraphBuilder.RegisterExternalTexture(ViewHist.PrevIndirectHistoryDepth) : GraphBuilder.CreateTexture(HistoryDepthDesc, TEXT("BrickGI.DummyPrevIndirDepth"));
	const bool bNeedSpecHistory      = bUseSpecularGI && (!bUseNeuralSpecular || bUseMirrorTemporalReuse);
	const bool bSpecHistoryValid     = bNeedSpecHistory && bHistoryMatches && ViewHist.bLastSpecularGI && ViewHist.PrevSpecularHistory.IsValid();
	FRDGTextureRef PrevSpecular      = !bNeedSpecHistory ? GSystemTextures.GetBlackDummy(GraphBuilder) : (bSpecHistoryValid ? GraphBuilder.RegisterExternalTexture(ViewHist.PrevSpecularHistory) : GraphBuilder.CreateTexture(HistoryColorDesc, TEXT("BrickGI.DummyPrevSpec")));

	if (bNeedSpecHistory && !bSpecHistoryValid)
	{
		AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(PrevSpecular), FLinearColor::Black);
	}

	if (!bHistoryMatches)
	{
		AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(PrevProbeGeo), FUintVector4(0u, 0u, 0u, 0u));
		if (!bUseNeuralProbe)
		{
			AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(PrevProbeIrr), FLinearColor::Black);
		}
		if (bUseL1SH)
		{
			AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(PrevProbeSH_Y),      FLinearColor::Transparent);
			AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(PrevProbeSH_Chroma), FLinearColor::Transparent);
		}
		if (bUseNeuralProbe)
		{
			AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(PrevProbeLatent),    FLinearColor::Transparent);
			AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(PrevProbeLatentAux), FLinearColor::Transparent);
		}
		if (bUseOcta)
		{
			AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(PrevOcta), FLinearColor::Black);
		}
		AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(PrevIndirect),      FLinearColor::Black);
		AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(PrevIndirectDepth), FLinearColor::Transparent);
	}

	FRDGTextureRef SafeGBufferA = GBufferATex ? GBufferATex : GSystemTextures.GetBlackDummy(GraphBuilder);
	FRDGTextureRef SafeGBufferB = GBufferBTex ? GBufferBTex : GSystemTextures.GetWhiteDummy(GraphBuilder);
	FRDGTextureRef SafeGBufferC = GBufferCTex ? GBufferCTex : GSystemTextures.GetWhiteDummy(GraphBuilder);

	// Pack 4: Compute LWC double-precision ClipToCamRelWorld & ClipToPrevClip once on CPU!
	const FMatrix ClipToWorldD     = ViewInfo.ViewMatrices.GetClipToWorld();
	const FMatrix WorldToClipD     = ViewInfo.ViewMatrices.GetWorldToClip();
	const FMatrix PrevWorldToClipD = bHistoryMatches ? ViewHist.PrevWorldToClip : WorldToClipD;
	FMatrix ClipToCamRelD = ClipToWorldD;
	for (int32 Row = 0; Row < 4; ++Row)
	{
		const double W = ClipToWorldD.M[Row][3];
		ClipToCamRelD.M[Row][0] -= W * CurCamOrigin.X;
		ClipToCamRelD.M[Row][1] -= W * CurCamOrigin.Y;
		ClipToCamRelD.M[Row][2] -= W * CurCamOrigin.Z;
	}
	const FMatrix44f ClipToWorld(ClipToWorldD);
	const FMatrix44f ClipToCamRelWorld(ClipToCamRelD);
	const FMatrix44f ClipToPrevClip(ClipToWorldD * PrevWorldToClipD);
	const FMatrix44f WorldToClip(WorldToClipD);
	const FMatrix44f WorldToPrevClip(PrevWorldToClipD);
	const FVector3f CurCamWorldPosCm(CurCamOrigin);
	const FVector3f PrevCamWorldPosCm = bHistoryMatches ? FVector3f(ViewHist.PrevCameraOrigin) : CurCamWorldPosCm;
	const FVector4f ViewRectMinSize(float(ViewRect.Min.X), float(ViewRect.Min.Y), float(ViewSize.X), float(ViewSize.Y));
	const float InvViewW = 1.0f / float(FMath::Max(ViewSize.X, 1));
	const float InvViewH = 1.0f / float(FMath::Max(ViewSize.Y, 1));
	const FVector4f PixelToNDCScaleBias(
		2.0f * InvViewW,
		-2.0f * InvViewH,
		(1.0f - 2.0f * float(ViewRect.Min.X)) * InvViewW - 1.0f,
		1.0f - (1.0f - 2.0f * float(ViewRect.Min.Y)) * InvViewH);
	const FVector4f InvZTransform = FVector4f(ViewInfo.InvDeviceZToWorldZTransform);
	const uint32 QuarterRate = (CVarBrickGIQuarterRate.GetValueOnRenderThread() != 0 && bHistoryMatches && DebugView != 6u) ? 1u : 0u;
	const bool bUseVoxelRTHDDAFinal = (CVarBrickGIHDDAOpt.GetValueOnRenderThread() != 0);
	const uint32 ViewFrameIdx = ViewHist.RenderFrameCounter++;

	// Precompute ScreenTrace & TraceFastPath flags upfront so Pack 5 direct persistent indirect dispatch can skip 2 passes + 2 barriers!
	const bool bScreenDepthValid = SceneDepthTex && SceneDepthTex->HasBeenProduced() &&
		!EnumHasAnyFlags(SceneDepthTex->Desc.Flags, TexCreate_Memoryless);
	const bool bCanCurrentScreenTrace = (CVarBrickGIScreenTrace.GetValueOnRenderThread() != 0) &&
		bAllowScreenDirectRescue &&
		(DebugView != 6u) &&
		bScreenDepthValid &&
		SceneColorTarget && SceneColorTarget->HasBeenProduced() &&
		!EnumHasAnyFlags(SceneColorTarget->Desc.Flags, TexCreate_Memoryless);
	const bool bCanPrevTBDRScreenTrace = (CVarBrickGIScreenTrace.GetValueOnRenderThread() != 0) &&
		!bAllowScreenDirectRescue &&
		(DebugView != 6u) &&
		bHistoryMatches &&
		bScreenDepthValid &&
		ViewHist.PrevSceneColor.IsValid() &&
		ViewHist.PrevSceneColor->GetDesc().Extent == SceneColorTarget->Desc.Extent;
	const uint32 ScreenTraceMode = bCanCurrentScreenTrace ? 1u : (bCanPrevTBDRScreenTrace ? 2u : 0u);
	const bool bUseUniform = !bUseL1SH && !bUseOcta && (CVarBrickGIUniformSampling.GetValueOnRenderThread() != 0);
	const bool bUseHalfRays = !bUseOcta && !bUseUniform && (CVarBrickGIHalfProbeRays.GetValueOnRenderThread() != 0);
	const bool bTraceFastPath = bUseVoxelRTHDDAFinal && bUseCompactTraceList && !bUseOcta && !bUseUniform &&
		(DebugView == 0u) && (ScreenTraceQuality == 0u) && (ScreenTraceMode <= 1u);
	const bool bUseDirectTraceIndirect = bUseFusedGenReproj && bUseFusedFilterMip && bTraceFastPath;

	FRDGTextureRef ScreenTraceColorTex = bCanCurrentScreenTrace
		? SceneColorTarget
		: (bCanPrevTBDRScreenTrace ? GraphBuilder.RegisterExternalTexture(ViewHist.PrevSceneColor, TEXT("BrickGI.PrevSceneColor")) : GSystemTextures.GetBlackDummy(GraphBuilder));

	uint64 AdaptiveBufferBytes = 0;
	const uint32 MaxActiveTraceProbes = FMath::Max<uint32>(NumUniformProbes + MaxAdaptiveProbes, 1u);

	if (bUseNeuralProbe)
	{
		// Record at most one view per upload. With no free slot we keep the
		// ordinary trace shaders and skip both the atomics and the buffer clear.
		const uint32 FeedbackMode = FMath::Clamp(CVarBrickGIHitFeedback.GetValueOnRenderThread(), 0, 2);
		const bool bTraceMirrors = bUseNeuralSpecular && !bIntegrateDebugView &&
			CVarBrickGINeuralMirrorMaxRoughness.GetValueOnRenderThread() > 0.0f;
		FHitReadback* HitSlot = nullptr;
		FRDGBufferRef HitFeedbackBuffer = nullptr;
		FRDGBufferUAVRef HitFeedbackUAV = nullptr;
		// Scene captures can process the world's mutations before the main view.
		// Keep feedback ownership independent of that one-time work.
		const bool bMainSample = bMatchingWorldUpload && !ViewInfo.bIsSceneCapture &&
			LastFeedbackUploadFrame != Upload->FrameIndex;
		if (bMainSample)
		{
			LastFeedbackUploadFrame = Upload->FrameIndex;
		}
		const uint32 FeedbackInterval = FMath::Clamp(CVarBrickGIHitFeedbackInterval.GetValueOnRenderThread(), 1, 8);
		const uint32 FeedbackWindow = ViewFrameIdx / FeedbackInterval;
		// Pack 10 P1: Full 8-phase de-phasing (QuarterRate period 4 x Deadline period 2) so all 8 probe sub-phases
		// are sampled with exact 12.5% uniformity for every FeedbackInterval in 1..8!
		uint32 FeedbackTargetOffset = 0u;
		if (FeedbackInterval == 2u)
		{
			FeedbackTargetOffset = ((FeedbackWindow >> 1u) ^ (FeedbackWindow >> 2u)) & 1u;
		}
		else if (FeedbackInterval == 4u)
		{
			FeedbackTargetOffset = (FeedbackWindow & 3u) ^ ((FeedbackWindow >> 2u) & 1u);
		}
		else if (FeedbackInterval == 6u)
		{
			FeedbackTargetOffset = (FeedbackWindow >> 2u) & 1u;
		}
		else if (FeedbackInterval == 8u)
		{
			FeedbackTargetOffset = FeedbackWindow & 7u;
		}
		const bool bFeedbackFrame = (ViewFrameIdx % FeedbackInterval) == FeedbackTargetOffset;
		if (bMainSample && (FeedbackMode == 2 || (FeedbackMode == 1 && bTraceMirrors)) && bFeedbackFrame)
		{
			for (FHitReadback& Slot : HitReadbacks)
			{
				if (!Slot.bInFlight)
				{
					HitSlot = &Slot;
					HitFeedbackBuffer = GraphBuilder.CreateBuffer(
						FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), FeedbackMode * FBrickGIHitFeedback::NumWords),
						TEXT("BrickGI.HitFeedback"));
					HitFeedbackUAV = GraphBuilder.CreateUAV(HitFeedbackBuffer, PF_R32_UINT);
					AddClearUAVPass(GraphBuilder, HitFeedbackUAV, 0u);
					break;
				}
			}
			if (!HitSlot && CVarBrickGIPack7Stats.GetValueOnRenderThread() != 0)
			{
				UE_LOG(LogMobileBrickGI, Display, TEXT("Pack7Hits skipped=busy"));
			}
		}
		const bool bDiffuseFeedback = HitSlot && FeedbackMode == 2;
		if (CVarBrickGIPack7Stats.GetValueOnRenderThread() != 0)
		{
			UE_LOG(LogMobileBrickGI, Display, TEXT("[Pack7.View] frame=%llu capture=%d history=%d feedback=%d"),
				Upload->FrameIndex, int32(ViewInfo.bIsSceneCapture), int32(bHistoryMatches), int32(HitSlot != nullptr));
		}

		// ====================================================================
		// Spec 012: Probe-Space Micro-KPCN Denoiser & Neural Directional Latent Probes
		//   1. GenerateAndReprojectNeuralProbesCS (7 UAVs)
		//   1. GenerateAndReprojectNeuralProbesCS (Telescoping IndirectArgs + Counter: 0 Clear, 0 Setup!)
		//   2. TraceNeuralScreenProbesCS (32-lane SIMD: 1x32 / 2x16 / 4x8 + Model A Temporal Gate)
		//   3. NeuralKPCNFilterAndMipmapCS (10x10 LDS + Model B Dual-Kernel KPCN + Probe-Space Model C Diffuse + 2x2 Mip + Reset)
		//   4. IntegrateNeuralScreenProbesCS (3x3 LDS Fast Diffuse + On-Demand Zero-RT Model C Specular)
		// ====================================================================
		// Full rate, cuts, resizes and first frames retain the configured full-coverage ray count.
		const uint32 NeuralAdaptiveMode = QuarterRate != 0u
			? uint32(FMath::Clamp(CVarBrickGINeuralAdaptiveBudget.GetValueOnRenderThread(), 0, 3)) : 0u;
		const uint32 NeuralBudgetPercent = NeuralAdaptiveMode >= 2u
			? uint32(FMath::Clamp(CVarBrickGINeuralBudgetPercent.GetValueOnRenderThread(), 100, 125)) : 100u;
		const int32 BaseRayMode = NeuralAdaptiveMode != 0u ? 2 : NeuralRayMode;
		const uint32 EffectiveBaseRays = 32u >> BaseRayMode;
		const uint32 NeuralProbesPerGroup = 32u / EffectiveBaseRays;
		FRDGBufferRef ActiveTraceMetaBuf = GraphBuilder.CreateBuffer(
			FRDGBufferDesc::CreateStructuredDesc(sizeof(uint32), MaxActiveTraceProbes),
			TEXT("BrickGI.NeuralActiveTraceMeta"));
		FRDGBufferRef ActiveTraceLatentBuf = GraphBuilder.CreateBuffer(
			FRDGBufferDesc::CreateStructuredDesc(sizeof(FBrickGIActiveTraceLatentGPU), MaxActiveTraceProbes),
			TEXT("BrickGI.NeuralActiveTraceLatent"));

		// 3A+3B: Fused Neural Probe Generate + Reproject + Telescoping IndirectArgs Compaction (0 Clear, 0 Setup!)
		{
			auto* Params = GraphBuilder.AllocParameters<FGenerateAndReprojectNeuralProbesCS::FParameters>();
			Params->SceneDepthTex = SceneDepthTex;
			Params->GBufferATex = SafeGBufferA;
			Params->PrevProbeGeoTex = PrevProbeGeo;
			Params->PrevProbeLatentTex = PrevProbeLatent;
			Params->PrevProbeLatentAuxTex = PrevProbeLatentAux;
			Params->RWProbeGeo = GraphBuilder.CreateUAV(ProbeGeo);
			Params->RWProbeLatent = GraphBuilder.CreateUAV(ProbeLatent);
			Params->RWProbeLatentAux = GraphBuilder.CreateUAV(ProbeLatentAux);
			Params->RWActiveTraceMeta = GraphBuilder.CreateUAV(ActiveTraceMetaBuf);
			Params->RWActiveTraceLatent = GraphBuilder.CreateUAV(ActiveTraceLatentBuf);
			Params->RWActiveTraceCounter = GraphBuilder.CreateUAV(PersistentNeuralTraceCounter, PF_R32_UINT);
			Params->RWTraceIndirectArgs = GraphBuilder.CreateUAV(PersistentTraceIndirectArgs, PF_R32_UINT);
			Params->ClipToCamRelWorld = ClipToCamRelWorld;
			Params->ClipToPrevClip = ClipToPrevClip;
			Params->ViewRectMinSize = ViewRectMinSize;
			Params->PixelToNDCScaleBias = PixelToNDCScaleBias;
			Params->InvDeviceZToWorldZTransform = InvZTransform;
			Params->CameraWorldPosCm = CurCamWorldPosCm;
			Params->PrevCameraWorldPosCm = PrevCamWorldPosCm;
			Params->ProbeGridSize = ProbeGridSize;
			Params->NormalDecodeMode = NormalDecodeMode;
			Params->FrameIndex = ViewFrameIdx;
			Params->QuarterRate = QuarterRate;
			Params->MaxActiveTraceProbes = MaxActiveTraceProbes;
			Params->ProbesPerGroupParam = NeuralProbesPerGroup;
			Params->NeuralAdaptiveMode = NeuralAdaptiveMode;
			Params->NeuralBudgetPercent = NeuralBudgetPercent;
			Params->DepthBudgetTilt = (CVarBrickGINeuralDepthBudgetTilt.GetValueOnRenderThread() != 0) ? 1u : 0u;
			Params->LightChangeBurstSphere = (Upload->LightChangeBurstFrames > 0u) ? Upload->LightChangeBurstSphere : FVector4f::Zero();
			FGenerateAndReprojectNeuralProbesCS::FPermutationDomain Perm;
			Perm.Set<FGenerateAndReprojectNeuralProbesCS::FAdaptiveBudgetDim>(NeuralAdaptiveMode != 0u);
			Perm.Set<FGenerateAndReprojectNeuralProbesCS::FNormalDecodeModeDim>(FMath::Clamp<int32>(int32(NormalDecodeMode), 0, 2));
			TShaderMapRef<FGenerateAndReprojectNeuralProbesCS> CS(ShaderMap, Perm);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("GenerateAndReprojectNeuralProbes"), CS, Params,
				FIntVector(FMath::DivideAndRoundUp(ProbeGridSize.X, 8), FMath::DivideAndRoundUp(ProbeGridSize.Y, 8), 1));
		}

		// 3C: Trace Neural Screen Probes (32-lane SIMD packed + 17D SH9/SH4 projection + Model A Temporal Gate MLP)
		// Mode 3 keeps the two queue counts but appends both sets of groups to indirect dispatch 0.
		const bool bFusedTrace = NeuralAdaptiveMode == 3u;
		const uint32 NumTraceDispatches = NeuralAdaptiveMode == 2u ? 2u : 1u;
		for (uint32 QueueIndex = 0; QueueIndex < NumTraceDispatches; ++QueueIndex)
		{
			auto* Params = GraphBuilder.AllocParameters<FTraceNeuralScreenProbesCS::FParameters>();
			Params->TraceQueueIndex = QueueIndex;
			if (bDiffuseFeedback)
			{
				Params->RWBrickHitFeedback = HitFeedbackUAV;
			}
			Params->IndirectArgs = PersistentTraceIndirectArgs;
			Params->ProbeGeoTex = ProbeGeo;
			Params->ActiveTraceMetaSRV = GraphBuilder.CreateSRV(ActiveTraceMetaBuf);
			Params->ActiveTraceLatentSRV = GraphBuilder.CreateSRV(ActiveTraceLatentBuf);
			Params->ActiveTraceCounterSRV = GraphBuilder.CreateSRV(PersistentNeuralTraceCounter, PF_R32_UINT);
			Params->SceneColorTex = ScreenTraceColorTex;
			Params->SceneDepthTex = (ScreenTraceMode != 0u) ? SceneDepthTex : GSystemTextures.GetBlackDummy(GraphBuilder);
			Params->GBufferCTex = SafeGBufferC;
			Params->PrevIndirectHistoryTex = PrevIndirect;
			Params->PrevIndirectHistoryDepthTex = PrevIndirectDepth;
			Params->BrickGroupBitMask = GraphBuilder.CreateSRV(BrickGroupBitMask);
			Params->BrickTexture = BrickTexture;
			Params->NearBrickGroupBitMask = GraphBuilder.CreateSRV(NearBrickGroupBitMask);
			Params->NearBrickTexture = NearBrickTexture;
			Params->BrickBitMask = BrickBitMask;
			Params->BrickVoxelBitMask = BrickVoxelBitMask;
			Params->BrickOpacityAtlas = BrickOpacityAtlas;
			Params->BrickMappingAtlas = BrickMappingAtlas;
			Params->BrickPageTableTex = BrickPageTableTex;
			Params->BrickVisFacesLighting = VisFacesLighting;
			Params->RWProbeLatent = GraphBuilder.CreateUAV(ProbeLatent);
			Params->RWProbeLatentAux = GraphBuilder.CreateUAV(ProbeLatentAux);
			Params->ProbeGridSize = ProbeGridSize;
			Params->WorldToClip = WorldToClip;
			Params->WorldToPrevClip = WorldToPrevClip;
			Params->ViewRectMinSize = ViewRectMinSize;
			Params->InvDeviceZToWorldZTransform = InvZTransform;
			Params->CameraWorldPosCm = CurCamWorldPosCm;
			Params->GIMapSize = GIMapSize;
			Params->HalfResShift = HalfResShift;
			Params->HasGBufferC = GBufferCTex ? 1u : 0u;
			Params->HasScreenTrace = (ScreenTraceMode == 1u) ? 1u : 0u;
			Params->UseNeuralKPCN = bUseNeuralKPCN ? 1u : 0u;
			Params->UseGuidedSampling = (CVarBrickGINeuralGuidedSampling.GetValueOnRenderThread() != 0) ? 1u : 0u;
			Params->MaxActiveTraceProbes = MaxActiveTraceProbes;
			Params->PreExposure = ViewInfo.PreExposure;
			Params->WorldOriginCm = Upload->WorldOriginCm;
			Params->VoxelSizeCm = Upload->VoxelSizeCm;
			Params->NearWorldOriginCm = Upload->NearWorldOriginCm;
			Params->NearVoxelSizeCm = Upload->NearVoxelSizeCm;
			Params->HasNearCascade = (bNeedNearCascade && Upload->TotalActiveNearBricks > 0) ? (1u | ((CVarBrickGICascadeDither.GetValueOnRenderThread() != 0) ? 2u : 0u)) : 0u;
			Params->SkyAmbientColor = SkyCol;
			Params->SkyIntensity = SkyIntensity;
			Params->View = ViewInfo.ViewUniformBuffer;
			SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, Params->SkyLightCubemap, Params->SkyLightCubemapSampler, Params->SkyLightCubemapMip, Params->SkyLightCubemapValid);
			Params->FrameIndex = ViewFrameIdx;
			Params->QuarterRate = QuarterRate;
			FTraceNeuralScreenProbesCS::FPermutationDomain Perm;
			Perm.Set<FTraceNeuralScreenProbesCS::FRayModeDim>(bFusedTrace ? 3 : (QueueIndex == 0u ? BaseRayMode : 1));
			Perm.Set<FTraceNeuralScreenProbesCS::FHitFeedbackDim>(bDiffuseFeedback);
			TShaderMapRef<FTraceNeuralScreenProbesCS> CS(ShaderMap, Perm);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("TraceNeuralScreenProbes%s", bFusedTrace ? TEXT("_Fused") : (QueueIndex == 0u ? TEXT("") : TEXT("_N16"))),
				CS, Params, PersistentTraceIndirectArgs, QueueIndex * 2u * sizeof(FRHIDispatchIndirectParameters));
		}
		QueuePack7NeuralStats(GraphBuilder, PersistentNeuralTraceCounter, NeuralAdaptiveMode, EffectiveBaseRays, NeuralBudgetPercent);

		// 3D: Probe-Space Micro-KPCN (Model B) + Probe-Space Model C Diffuse Decode + 2x2 Mip + Persistent Reset
		{
			auto* Params = GraphBuilder.AllocParameters<FNeuralKPCNFilterAndMipmapCS::FParameters>();
			Params->ProbeGeoTex = ProbeGeo;
			Params->ProbeLatentTex = ProbeLatent;
			Params->ProbeLatentAuxTex = ProbeLatentAux;
			Params->RWProbeLatent = bUseNeuralSpecular ? GraphBuilder.CreateUAV(ProbeLatentFiltered) : nullptr;
			Params->RWProbeLatentAux = GraphBuilder.CreateUAV(ProbeLatentAuxFiltered);
			Params->RWProbeNeuralDiffuse = GraphBuilder.CreateUAV(ProbeNeuralDiffuse);
			Params->RWProbeGeoMip = GraphBuilder.CreateUAV(ProbeGeoMip);
			Params->RWProbeIrradianceMip = GraphBuilder.CreateUAV(ProbeIrradianceMip);
			Params->RWTraceIndirectArgs = GraphBuilder.CreateUAV(PersistentTraceIndirectArgs, PF_R32_UINT);
			Params->RWActiveTraceCounter = GraphBuilder.CreateUAV(PersistentNeuralTraceCounter, PF_R32_UINT);
			Params->ProbeGridSize = ProbeGridSize;
			// Reprojected histories blend several ray counts. Use the conservative
			// base rate for KPCN. Each Trace permutation uses its actual rate for Model A.
			Params->InvProbeRayCount = 1.0f / float(EffectiveBaseRays);
			FNeuralKPCNFilterAndMipmapCS::FPermutationDomain Perm;
			Perm.Set<FNeuralKPCNFilterAndMipmapCS::FUseKPCNDim>(bUseNeuralKPCN);
			Perm.Set<FNeuralKPCNFilterAndMipmapCS::FUseSpecularGIDim>(bUseNeuralSpecular);
			TShaderMapRef<FNeuralKPCNFilterAndMipmapCS> CS(ShaderMap, Perm);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("NeuralKPCNFilterAndMipmap"), CS, Params,
				FIntVector(FMath::DivideAndRoundUp(ProbeGridSize.X, 8), FMath::DivideAndRoundUp(ProbeGridSize.Y, 8), 1));
		}

		// 3E+3F: Integrate Neural Screen Probes (3x3 LDS Fast Directional Diffuse + On-Demand Zero-RT Model C Specular + Mirror Tile Compaction)
		if (!bIntegrateDebugView)
		{
			const FVector2f InvGIMapSize(1.0f / float(FMath::Max(GIMapSize.X, 1)), 1.0f / float(FMath::Max(GIMapSize.Y, 1)));
			const uint32 MirrorTileCountX = FMath::DivideAndRoundUp(GIMapSize.X, 8);
			const uint32 MirrorTileCountY = FMath::DivideAndRoundUp(GIMapSize.Y, 8);
			const uint32 MaxMirrorTiles   = FMath::Max<uint32>(MirrorTileCountX * MirrorTileCountY, 1u);
			FRDGBufferRef MirrorTileListBuf = bUseNeuralSpecular
				? GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), MaxMirrorTiles), TEXT("BrickGI.NeuralMirrorTileList"))
				: nullptr;

			{
				const bool bUseShortRangeAO = (CVarBrickGIShortRangeAO.GetValueOnRenderThread() != 0);
				auto* Params = GraphBuilder.AllocParameters<FIntegrateNeuralScreenProbesCS::FParameters>();
				Params->SceneDepthTex = SceneDepthTex;
				Params->GBufferATex = SafeGBufferA;
				Params->GBufferBTex = bUseNeuralSpecular ? SafeGBufferB : nullptr;
				Params->GBufferCTex = bUseShortRangeAO ? SafeGBufferC : nullptr;
				Params->ProbeGeoTex = ProbeGeo;
				Params->ProbeNeuralDiffuseTex = ProbeNeuralDiffuse;
				Params->ProbeLatentTex = bUseNeuralSpecular ? ProbeLatentFiltered : nullptr;
				Params->ProbeLatentAuxTex = ProbeLatentAuxFiltered;
				Params->ProbeGeoMipTex = ProbeGeoMip;
				Params->ProbeIrradianceMipTex = ProbeIrradianceMip;
				Params->PrevIndirectHistoryTex = PrevIndirect;
				Params->PrevIndirectHistoryDepthTex = PrevIndirectDepth;
				Params->RWIndirectHistoryOut = GraphBuilder.CreateUAV(IndirectHistoryOut);
				Params->RWIndirectHistoryDepthOut = GraphBuilder.CreateUAV(IndirectHistoryDepthOut);
				Params->RWSpecularHistoryOut = bUseNeuralSpecular ? GraphBuilder.CreateUAV(SpecularHistoryOut) : nullptr;
				Params->RWTraceIndirectArgs = bUseNeuralSpecular ? GraphBuilder.CreateUAV(PersistentTraceIndirectArgs, PF_R32_UINT) : nullptr;
				Params->RWMirrorTileList = bUseNeuralSpecular ? GraphBuilder.CreateUAV(MirrorTileListBuf, PF_R32_UINT) : nullptr;
				Params->LinearClampSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
				Params->ClipToCamRelWorld = ClipToCamRelWorld;
				Params->ClipToPrevClip = ClipToPrevClip;
				Params->ViewRectMinSize = ViewRectMinSize;
				Params->PixelToNDCScaleBias = PixelToNDCScaleBias;
				Params->InvDeviceZToWorldZTransform = InvZTransform;
				Params->ProbeGridSize = ProbeGridSize;
				Params->GIMapSize = GIMapSize;
				Params->InvGIMapSize = InvGIMapSize;
				Params->HalfResShift = HalfResShift;
				Params->NormalDecodeMode = NormalDecodeMode;
				Params->HasGBufferB = GBufferBTex ? 1u : 0u;
				Params->HasGBufferC = (bUseShortRangeAO && GBufferCTex) ? 1u : 0u;
				Params->SkyAmbientColor = SkyCol;
				Params->SkyIntensity = SkyIntensity;
				Params->View = ViewInfo.ViewUniformBuffer;
				SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, Params->SkyLightCubemap, Params->SkyLightCubemapSampler, Params->SkyLightCubemapMip, Params->SkyLightCubemapValid);
				Params->IndirectIntensity = CVarBrickGIIndirectIntensity.GetValueOnRenderThread();
				Params->TemporalAlpha = CVarBrickGITemporalAlpha.GetValueOnRenderThread();
				Params->SpecularMaxRoughness = SpecularMaxRoughness;
				Params->NeuralMirrorMaxRoughness = NeuralMirrorMaxR;
				Params->MaxMirrorTiles = MaxMirrorTiles;
				Params->FrameIndex = ViewFrameIdx;
				Params->ShortRangeAORadius = FMath::Clamp(CVarBrickGIShortRangeAORadius.GetValueOnRenderThread(), 10.0f, 300.0f);
				Params->ShortRangeAOIntensity = FMath::Clamp(CVarBrickGIShortRangeAOIntensity.GetValueOnRenderThread(), 0.0f, 2.0f);
				// Spec 021 (Pack 14): Analytical NPC capsule indirect shadows (camera-relative space, 0 extra SRVs)
				const bool bUseCapsules = (CVarBrickGICapsuleShadows.GetValueOnRenderThread() != 0) && Upload && !Upload->ShadowCapsules.IsEmpty();
				const uint32 NumCapsules = bUseCapsules ? FMath::Min<uint32>(uint32(Upload->ShadowCapsules.Num() / 2), uint32(BrickGIConstants::MaxShadowCapsules)) : 0u;
				Params->NumShadowCapsules = NumCapsules;
				Params->CapsuleShadowStrength = bUseCapsules ? FMath::Clamp(CVarBrickGICapsuleShadowStrength.GetValueOnRenderThread(), 0.0f, 1.5f) : 0.0f;
				const FVector3f CamOriginWorld(ViewInfo.ViewMatrices.GetViewOrigin());
				for (uint32 c = 0u; c < NumCapsules; ++c)
				{
					const FVector4f& W0 = Upload->ShadowCapsules[c * 2u];
					const FVector4f& W1 = Upload->ShadowCapsules[c * 2u + 1u];
					Params->CapsuleShadowData[c * 2u]      = FVector4f(W0.X - CamOriginWorld.X, W0.Y - CamOriginWorld.Y, W0.Z - CamOriginWorld.Z, W0.W);
					Params->CapsuleShadowData[c * 2u + 1u] = FVector4f(W1.X - CamOriginWorld.X, W1.Y - CamOriginWorld.Y, W1.Z - CamOriginWorld.Z, W1.W);
				}
				FIntegrateNeuralScreenProbesCS::FPermutationDomain Perm;
				Perm.Set<FIntegrateNeuralScreenProbesCS::FNormalDecodeModeDim>(FMath::Clamp<int32>(int32(NormalDecodeMode), 0, 2));
				Perm.Set<FIntegrateNeuralScreenProbesCS::FUseSpecularGIDim>(bUseNeuralSpecular);
				Perm.Set<FIntegrateNeuralScreenProbesCS::FUseShortRangeAODim>(bUseShortRangeAO);
				TShaderMapRef<FIntegrateNeuralScreenProbesCS> CS(ShaderMap, Perm);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("IntegrateNeuralScreenProbes"), CS, Params,
					FIntVector(MirrorTileCountX, MirrorTileCountY, 1));
			}

			// 3F.5 (Spec 012.5 + Pack 9/10 Mini-HZB & Virtual Checkerboard): Compact Indirect Hybrid Mirror Specular
			if (bUseNeuralSpecular && NeuralMirrorMaxR > 0.0f)
			{
				const FIntPoint MiniMip0Size(FMath::Max(1, FMath::DivideAndRoundUp(GIMapSize.X, 2)), FMath::Max(1, FMath::DivideAndRoundUp(GIMapSize.Y, 2)));
				const FIntPoint MiniMip1Size(FMath::Max(1, FMath::DivideAndRoundUp(MiniMip0Size.X, 2)), FMath::Max(1, FMath::DivideAndRoundUp(MiniMip0Size.Y, 2)));
				FRDGTextureRef MiniHZBMip1Tex = GSystemTextures.GetBlackDummy(GraphBuilder);
				if (bUseMiniHZB && ScreenTraceMode == 1u)
				{
					FRDGTextureRef MiniMip1 = GraphBuilder.CreateTexture(FRDGTextureDesc::Create2D(MiniMip1Size, PF_R16F, FClearValueBinding::None, TexFlags), TEXT("BrickGI.MiniHZBMip1"));
					auto* HZBParams = GraphBuilder.AllocParameters<FBuildBrickGIMiniHZBCS::FParameters>();
					HZBParams->HalfResLinearDepthTex = IndirectHistoryDepthOut;
					HZBParams->RWMiniHZBMip1 = GraphBuilder.CreateUAV(MiniMip1);
					HZBParams->GIMapSize = GIMapSize;
					HZBParams->Mip1Size = MiniMip1Size;
					TShaderMapRef<FBuildBrickGIMiniHZBCS> HZBCS(ShaderMap);
					FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BuildBrickGIMiniHZB"), HZBCS, HZBParams,
						FIntVector(FMath::DivideAndRoundUp(MiniMip0Size.X, 8), FMath::DivideAndRoundUp(MiniMip0Size.Y, 8), 1));
					MiniHZBMip1Tex = MiniMip1;
				}

				auto* Params = GraphBuilder.AllocParameters<FTraceNeuralMirrorSpecCS::FParameters>();
				Params->IndirectArgs = PersistentTraceIndirectArgs;
				Params->MirrorTileListSRV = GraphBuilder.CreateSRV(MirrorTileListBuf, PF_R32_UINT);
				Params->SceneColorTex = ScreenTraceColorTex;
				Params->SceneDepthTex = SceneDepthTex;
				Params->GBufferATex = SafeGBufferA;
				Params->GBufferBTex = SafeGBufferB;
				Params->GBufferCTex = SafeGBufferC;
				Params->ProbeGeoTex = ProbeGeo;
				Params->ProbeLatentTex = ProbeLatentFiltered;
				Params->ProbeLatentAuxTex = ProbeLatentAuxFiltered;
				Params->PrevIndirectHistoryTex = PrevIndirect;
				Params->PrevIndirectHistoryDepthTex = PrevIndirectDepth;
				Params->HalfResLinearDepthTex = IndirectHistoryDepthOut;
				Params->MiniHZBMip1Tex = MiniHZBMip1Tex;
				Params->PrevSpecularHistoryTex = PrevSpecular;
				Params->BrickGroupBitMask = GraphBuilder.CreateSRV(BrickGroupBitMask);
				Params->BrickTexture = BrickTexture;
				Params->NearBrickGroupBitMask = GraphBuilder.CreateSRV(NearBrickGroupBitMask);
				Params->NearBrickTexture = NearBrickTexture;
				Params->BrickBitMask = BrickBitMask;
				Params->BrickVoxelBitMask = BrickVoxelBitMask;
				Params->BrickOpacityAtlas = BrickOpacityAtlas;
				Params->BrickMappingAtlas = BrickMappingAtlas;
				Params->BrickPageTableTex = BrickPageTableTex;
				Params->BrickVisFacesLighting = VisFacesLighting;
				Params->RWSpecularHistoryOut = GraphBuilder.CreateUAV(SpecularHistoryOut);
				Params->LinearClampSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
				Params->ClipToCamRelWorld = ClipToCamRelWorld;
				Params->WorldToClip = WorldToClip;
				Params->WorldToPrevClip = WorldToPrevClip;
				Params->ViewRectMinSize = ViewRectMinSize;
				Params->PixelToNDCScaleBias = PixelToNDCScaleBias;
				Params->InvDeviceZToWorldZTransform = InvZTransform;
				Params->CameraWorldPosCm = CurCamWorldPosCm;
				Params->ProbeGridSize = ProbeGridSize;
				Params->GIMapSize = GIMapSize;
				Params->MiniHZBMip1Size = MiniMip1Size;
				Params->HalfResShift = HalfResShift;
				Params->NormalDecodeMode = NormalDecodeMode;
				Params->HasGBufferB = GBufferBTex ? 1u : 0u;
				Params->HasGBufferC = GBufferCTex ? 1u : 0u;
				Params->HasScreenTrace = (ScreenTraceMode == 1u) ? 1u : 0u;
				Params->HasMiniHZB = (bUseMiniHZB && ScreenTraceMode == 1u) ? 1u : 0u;
				Params->UseMirrorTemporalReuse = bUseMirrorTemporalReuse ? 1u : 0u;
				Params->HasPrevSpecularHistory = (bUseMirrorTemporalReuse && bSpecHistoryValid) ? 1u : 0u;
				Params->FrameIndex = ViewFrameIdx;
				Params->PreExposure = ViewInfo.PreExposure;
				Params->WorldOriginCm = Upload->WorldOriginCm;
				Params->VoxelSizeCm = Upload->VoxelSizeCm;
				Params->NearWorldOriginCm = Upload->NearWorldOriginCm;
				Params->NearVoxelSizeCm = Upload->NearVoxelSizeCm;
				Params->HasNearCascade = (bNeedNearCascade && Upload->TotalActiveNearBricks > 0) ? (1u | ((CVarBrickGICascadeDither.GetValueOnRenderThread() != 0) ? 2u : 0u)) : 0u;
				Params->SkyAmbientColor = SkyCol;
				Params->SkyIntensity = SkyIntensity;
				Params->NeuralMirrorMaxRoughness = NeuralMirrorMaxR;
				Params->SpecularSkyScale = SpecularSkyScale;
				Params->View = ViewInfo.ViewUniformBuffer;
				SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, Params->SkyLightCubemap, Params->SkyLightCubemapSampler, Params->SkyLightCubemapMip, Params->SkyLightCubemapValid);
				FTraceNeuralMirrorSpecCS::FPermutationDomain Perm;
				Perm.Set<FTraceNeuralMirrorSpecCS::FHitFeedbackDim>(HitSlot != nullptr);
				if (HitSlot)
				{
					Params->RWBrickHitFeedback = HitFeedbackUAV;
					// Pack 10 P1: Parity-aligned 4-slot rotation ({0,3} on even frames, {1,2} on odd frames) so all 4
					// 2x2 mirror quad slots contribute equally (25% each) even with checkerboard trace enabled!
					const uint32 FrameParity = ViewFrameIdx & 1u;
					const uint32 ParityIdx = ViewHist.MirrorFeedbackParityCount[FrameParity]++;
					Params->HitFeedbackPhase = (FrameParity == 0u) ? ((ParityIdx & 1u) ? 3u : 0u) : ((ParityIdx & 1u) ? 2u : 1u);
				}
				Perm.Set<FTraceNeuralMirrorSpecCS::FNormalDecodeModeDim>(FMath::Clamp<int32>(int32(NormalDecodeMode), 0, 2));
				TShaderMapRef<FTraceNeuralMirrorSpecCS> CS(ShaderMap, Perm);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("TraceNeuralMirrorSpec"), CS, Params,
					PersistentTraceIndirectArgs, sizeof(FRHIDispatchIndirectParameters));
			}
		}
		else
		{
			// Voxel 6-Face / Heatmap DebugView (2, 5, 6): reuse legacy debug integrate seamlessly
			const FVector2f InvGIMapSize(1.0f / float(FMath::Max(GIMapSize.X, 1)), 1.0f / float(FMath::Max(GIMapSize.Y, 1)));
			auto* Params = GraphBuilder.AllocParameters<FIntegrateScreenProbesCS::FParameters>();
			Params->SceneDepthTex = SceneDepthTex;
			Params->GBufferATex = SafeGBufferA;
			Params->ProbeGeoTex = ProbeGeo;
			Params->ProbeIrradianceTex = ProbeNeuralDiffuse;
			Params->ProbeIrradianceMipTex = ProbeIrradianceMip;
			Params->ProbeGeoMipTex = ProbeGeoMip;
			Params->TileAdaptiveHeaderSRV = GraphBuilder.CreateSRV(ZeroUintBuffer, PF_R32_UINT);
			Params->TileAdaptiveIndicesSRV = Params->TileAdaptiveHeaderSRV;
			Params->BrickTexture = BrickTexture;
			Params->BrickMappingAtlas = BrickMappingAtlas;
			Params->BrickPageTableTex = BrickPageTableTex;
			Params->BrickVisFacesLighting = VisFacesLighting;
			Params->BrickVisFacesNormal = VisFacesNormal;
			Params->PrevIndirectHistoryTex = PrevIndirect;
			Params->PrevIndirectHistoryDepthTex = PrevIndirectDepth;
			Params->RWIndirectHistoryOut = GraphBuilder.CreateUAV(IndirectHistoryOut);
			Params->RWIndirectHistoryDepthOut = GraphBuilder.CreateUAV(IndirectHistoryDepthOut);
			Params->ClipToCamRelWorld = ClipToCamRelWorld;
			Params->ClipToPrevClip = ClipToPrevClip;
			Params->ViewRectMinSize = ViewRectMinSize;
			Params->PixelToNDCScaleBias = PixelToNDCScaleBias;
			Params->InvDeviceZToWorldZTransform = InvZTransform;
			Params->CameraWorldPosCm = CurCamWorldPosCm;
			Params->ProbeGridSize = ProbeGridSize;
			Params->ProbeAtlasGridSize = ProbeAtlasGridSize;
			Params->GIMapSize = GIMapSize;
			Params->InvGIMapSize = InvGIMapSize;
			Params->HalfResShift = HalfResShift;
			Params->WorldOriginCm = Upload->WorldOriginCm;
			Params->VoxelSizeCm = Upload->VoxelSizeCm;
			Params->SkyAmbientColor = SkyCol;
			Params->SkyIntensity = SkyIntensity;
			Params->View = ViewInfo.ViewUniformBuffer;
			SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, Params->SkyLightCubemap, Params->SkyLightCubemapSampler, Params->SkyLightCubemapMip, Params->SkyLightCubemapValid);
			Params->NormalDecodeMode = NormalDecodeMode;
			Params->DebugViewMode = DebugView;
			Params->FrameIndex = ViewFrameIdx;
			Params->IndirectIntensity = CVarBrickGIIndirectIntensity.GetValueOnRenderThread();
			Params->TemporalAlpha = CVarBrickGITemporalAlpha.GetValueOnRenderThread();
			Params->ShortRangeAORadius = 60.0f;
			Params->ShortRangeAOIntensity = 0.0f;
			Params->LinearClampSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
			FIntegrateScreenProbesCS::FPermutationDomain Perm;
			Perm.Set<FIntegrateScreenProbesCS::FUseL1SHDim>(false);
			Perm.Set<FIntegrateScreenProbesCS::FUseOctaDim>(false);
			Perm.Set<FIntegrateScreenProbesCS::FUseOctaStochasticDim>(false);
			Perm.Set<FIntegrateScreenProbesCS::FUseAdaptiveProbesDim>(false);
			Perm.Set<FIntegrateScreenProbesCS::FUseDebugViewDim>(true);
			Perm.Set<FIntegrateScreenProbesCS::FNormalDecodeModeDim>(0);
			Perm.Set<FIntegrateScreenProbesCS::FUseShortRangeAODim>(false);
			TShaderMapRef<FIntegrateScreenProbesCS> CS(ShaderMap, Perm);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("IntegrateNeuralDebugView"), CS, Params,
				FIntVector(FMath::DivideAndRoundUp(GIMapSize.X, 8), FMath::DivideAndRoundUp(GIMapSize.Y, 8), 1));
		}
		// Timestamp the rendered view, not the latest GT upload. A render can
		// legitimately share its upload with the preceding view family.
		if (bMatchingWorldUpload && !ViewInfo.bIsSceneCapture && ViewInfo.IsPrimarySceneView() && DebugView <= 1u)
		{
			QueuePack7Response(GraphBuilder, IndirectHistoryOut, InView.Family->FrameCounter, ShaderMap);
		}
		if (HitSlot)
		{
			HitSlot->World = ViewWorld;
			HitSlot->FrameIndex = Upload->FrameIndex;
			HitSlot->ResetGen = Upload->ResetGen;
			HitSlot->MaxAllocationGen = Upload->HitMaxAllocationGen;
			HitSlot->Mode = FeedbackMode;
			HitSlot->Enqueue(GraphBuilder, HitFeedbackBuffer, FeedbackMode * FBrickGIHitFeedback::NumWords * sizeof(uint32),
				TEXT("BrickGI.HitReadback"));
		}
	}
	else
	{
	// 3A+3B: Screen Probe Generation, Adaptive Spawn (optional), History Reprojection & Active-Probe Compaction
	FRDGBufferRef AdaptiveProbeCountBuf = nullptr;
	FRDGBufferRef AdaptiveProbeScreenPosBuf = nullptr;
	FRDGBufferRef TileAdaptiveHeaderBuf = nullptr;
	FRDGBufferRef TileAdaptiveIndicesBuf = nullptr;
	FRDGBufferRef ProbeIndirectArgsBuf = nullptr;
	FRDGBufferSRVRef AdaptiveProbeCountSRV = nullptr;
	FRDGBufferSRVRef AdaptiveProbeScreenPosSRV = nullptr;
	FRDGBufferSRVRef TileAdaptiveHeaderSRV = nullptr;
	FRDGBufferSRVRef TileAdaptiveIndicesSRV = nullptr;

	// Pack 3: Ultra-compact 16-byte uint4 active-probe items (4x smaller than 64B struct!)
	FRDGBufferRef ActiveTraceItemsBuf = GraphBuilder.CreateBuffer(
		FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector4), bUseCompactTraceList ? MaxActiveTraceProbes : 1u),
		TEXT("BrickGI.ActiveTraceItems"));
	FRDGBufferRef ActiveTraceCounterBuf = nullptr;
	FRDGBufferRef TraceIndirectArgsBuf = nullptr;
	if (bUseDirectTraceIndirect)
	{
		// Pack 5: GenReproj atomics write directly into PersistentTraceIndirectArgs[0] and FilterAndMipmap resets it to 0
		// -> eliminates ClearBuffer(ActiveTraceCounter) + SetupTraceProbeIndirectArgsCS (2 passes + 2 GPU barriers/frame)!
		ActiveTraceCounterBuf = PersistentTraceIndirectArgs;
		TraceIndirectArgsBuf  = PersistentTraceIndirectArgs;
	}
	else
	{
		ActiveTraceCounterBuf = GraphBuilder.CreateBuffer(
			FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), 1),
			TEXT("BrickGI.ActiveTraceCounter"));
		TraceIndirectArgsBuf = bUseCompactTraceList
			? GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateIndirectDesc<FRHIDispatchIndirectParameters>(1), TEXT("BrickGI.TraceIndirectArgs"))
			: nullptr;
		AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(ActiveTraceCounterBuf, PF_R32_UINT), 0u);
	}

	if (bUseFusedGenReproj)
	{
		// Persistent 4-byte pooled zero SRV eliminates per-frame DummyZeroBuf allocation + AddClearUAVPass!
		AdaptiveProbeCountSRV     = GraphBuilder.CreateSRV(ZeroUintBuffer, PF_R32_UINT);
		AdaptiveProbeScreenPosSRV = AdaptiveProbeCountSRV;

		// Fused Generate + Reproject + Compaction (Pack 4+5: single 64-bit ProbeGeoTex + PixelToNDCScaleBias + DirectIndirect!)
		auto* Params = GraphBuilder.AllocParameters<FGenerateAndReprojectScreenProbesCS::FParameters>();
		Params->SceneDepthTex = SceneDepthTex;
		Params->GBufferATex = SafeGBufferA;
		Params->PrevProbeGeoTex = PrevProbeGeo;
		Params->PrevProbeIrradianceTex = PrevProbeIrr;
		Params->PrevProbeSH_YTex = PrevProbeSH_Y;
		Params->PrevProbeSH_ChromaTex = PrevProbeSH_Chroma;
		Params->RWProbeGeo = GraphBuilder.CreateUAV(ProbeGeo);
		Params->RWProbeIrradiance = GraphBuilder.CreateUAV(ProbeIrradiance);
		Params->RWProbeSH_Y = bUseL1SH ? GraphBuilder.CreateUAV(ProbeSH_Y) : nullptr;
		Params->RWProbeSH_Chroma = bUseL1SH ? GraphBuilder.CreateUAV(ProbeSH_Chroma) : nullptr;
		Params->RWActiveTraceItems = GraphBuilder.CreateUAV(ActiveTraceItemsBuf);
		Params->RWActiveTraceCounter = GraphBuilder.CreateUAV(ActiveTraceCounterBuf, PF_R32_UINT);
		Params->ClipToCamRelWorld = ClipToCamRelWorld;
		Params->ClipToPrevClip = ClipToPrevClip;
		Params->ViewRectMinSize = ViewRectMinSize;
		Params->PixelToNDCScaleBias = PixelToNDCScaleBias;
		Params->InvDeviceZToWorldZTransform = InvZTransform;
		Params->CameraWorldPosCm = CurCamWorldPosCm;
		Params->PrevCameraWorldPosCm = PrevCamWorldPosCm;
		Params->ProbeGridSize = ProbeGridSize;
		Params->NormalDecodeMode = NormalDecodeMode;
		Params->FrameIndex = ViewFrameIdx;
		Params->QuarterRate = QuarterRate;
		Params->MaxActiveTraceProbes = MaxActiveTraceProbes;
		Params->UseDirectTraceIndirect = bUseDirectTraceIndirect ? 1u : 0u;
		FGenerateAndReprojectScreenProbesCS::FPermutationDomain Perm;
		Perm.Set<FGenerateAndReprojectScreenProbesCS::FUseL1SHDim>(bUseL1SH);
		Perm.Set<FGenerateAndReprojectScreenProbesCS::FNormalDecodeModeDim>(FMath::Clamp<int32>(int32(NormalDecodeMode), 0, 2));
		TShaderMapRef<FGenerateAndReprojectScreenProbesCS> CS(ShaderMap, Perm);
		FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("GenerateAndReprojectScreenProbes"), CS, Params,
			FIntVector(FMath::DivideAndRoundUp(ProbeGridSize.X, 8), FMath::DivideAndRoundUp(ProbeGridSize.Y, 8), 1));
	}
	else
	{
		// 3A. Generate Screen Probes (16x16 tiles, 2x2 group 1/4 active, stable sub-tile anchors)
		{
			auto* Params = GraphBuilder.AllocParameters<FGenerateScreenProbesCS::FParameters>();
			Params->SceneDepthTex = SceneDepthTex;
			Params->GBufferATex = SafeGBufferA;
			Params->RWProbeGeo = GraphBuilder.CreateUAV(ProbeGeo);
			Params->RWProbeState = GraphBuilder.CreateUAV(ProbeState);
			Params->ClipToWorld = ClipToWorld;
			Params->ViewRectMinSize = ViewRectMinSize;
			Params->InvDeviceZToWorldZTransform = InvZTransform;
			Params->CameraWorldPosCm = CurCamWorldPosCm;
			Params->ProbeGridSize = ProbeGridSize;
			Params->NormalDecodeMode = NormalDecodeMode;
			Params->FrameIndex = ViewFrameIdx;
			Params->QuarterRate = QuarterRate;
			TShaderMapRef<FGenerateScreenProbesCS> CS(ShaderMap);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("GenerateScreenProbes"), CS, Params,
				FIntVector(FMath::DivideAndRoundUp(ProbeGridSize.X, 8), FMath::DivideAndRoundUp(ProbeGridSize.Y, 8), 1));
		}

		// 3A.5 (Spec 005). Mobile-friendly Lumen Adaptive Screen Probes (1D Buffer atomics, +25% slots, <= 6 UAVs)
		if (bUseAdaptiveProbes)
		{
			AdaptiveProbeCountBuf     = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), 1), TEXT("BrickGI.AdaptiveProbeCount"));
			AdaptiveProbeScreenPosBuf = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), FMath::Max<uint32>(MaxAdaptiveProbes, 1u)), TEXT("BrickGI.AdaptiveProbeScreenPos"));
			TileAdaptiveHeaderBuf     = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), FMath::Max<uint32>(NumUniformProbes, 1u)), TEXT("BrickGI.TileAdaptiveHeader"));
			TileAdaptiveIndicesBuf    = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), FMath::Max<uint32>(NumUniformProbes * 4u, 1u)), TEXT("BrickGI.TileAdaptiveIndices"));
			FRDGBufferRef AdaptiveMarkMaskBuf = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), FMath::Max<uint32>(NumUniformProbes, 1u)), TEXT("BrickGI.AdaptiveMarkMask"));
			ProbeIndirectArgsBuf      = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateIndirectDesc<FRHIDispatchIndirectParameters>(2), TEXT("BrickGI.ProbeIndirectArgs"));

			AdaptiveBufferBytes =
				sizeof(uint32) * (1 + FMath::Max<uint32>(MaxAdaptiveProbes, 1u) + FMath::Max<uint32>(NumUniformProbes, 1u) * 6u) +
				sizeof(FRHIDispatchIndirectParameters) * 2;

			AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(AdaptiveProbeCountBuf, PF_R32_UINT), 0u);
			AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(TileAdaptiveHeaderBuf, PF_R32_UINT), 0u);

			{
				auto* Params = GraphBuilder.AllocParameters<FAdaptiveProbeMarkCS::FParameters>();
				Params->SceneDepthTex = SceneDepthTex;
				Params->GBufferATex = SafeGBufferA;
				Params->ProbeGeoTex = ProbeGeo;
				Params->RWAdaptiveMarkMask = GraphBuilder.CreateUAV(AdaptiveMarkMaskBuf, PF_R32_UINT);
				Params->ClipToWorld = ClipToWorld;
				Params->ViewRectMinSize = ViewRectMinSize;
				Params->InvDeviceZToWorldZTransform = InvZTransform;
				Params->CameraWorldPosCm = CurCamWorldPosCm;
				Params->ProbeGridSize = ProbeGridSize;
				Params->NormalDecodeMode = NormalDecodeMode;
				TShaderMapRef<FAdaptiveProbeMarkCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("AdaptiveProbeMark"), CS, Params,
					FIntVector(FMath::DivideAndRoundUp(ProbeGridSize.X * 2, 8), FMath::DivideAndRoundUp(ProbeGridSize.Y * 2, 8), 1));
			}

			{
				auto* Params = GraphBuilder.AllocParameters<FAdaptiveProbeSpawnCS::FParameters>();
				Params->SceneDepthTex = SceneDepthTex;
				Params->GBufferATex = SafeGBufferA;
				Params->AdaptiveMarkMaskSRV = GraphBuilder.CreateSRV(AdaptiveMarkMaskBuf, PF_R32_UINT);
				Params->RWProbeGeo = GraphBuilder.CreateUAV(ProbeGeo);
				Params->RWProbeState = GraphBuilder.CreateUAV(ProbeState);
				Params->RWAdaptiveProbeCount = GraphBuilder.CreateUAV(AdaptiveProbeCountBuf, PF_R32_UINT);
				Params->RWAdaptiveProbeScreenPos = GraphBuilder.CreateUAV(AdaptiveProbeScreenPosBuf, PF_R32_UINT);
				Params->RWTileAdaptiveHeader = GraphBuilder.CreateUAV(TileAdaptiveHeaderBuf, PF_R32_UINT);
				Params->RWTileAdaptiveIndices = GraphBuilder.CreateUAV(TileAdaptiveIndicesBuf, PF_R32_UINT);
				Params->ClipToWorld = ClipToWorld;
				Params->ViewRectMinSize = ViewRectMinSize;
				Params->InvDeviceZToWorldZTransform = InvZTransform;
				Params->CameraWorldPosCm = CurCamWorldPosCm;
				Params->ProbeGridSize = ProbeGridSize;
				Params->MaxAdaptiveProbes = MaxAdaptiveProbes;
				Params->NormalDecodeMode = NormalDecodeMode;
				TShaderMapRef<FAdaptiveProbeSpawnCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("AdaptiveProbeSpawn"), CS, Params,
					FIntVector(FMath::DivideAndRoundUp(ProbeGridSize.X, 8), FMath::DivideAndRoundUp(ProbeGridSize.Y, 8), 1));
			}

			{
				auto* Params = GraphBuilder.AllocParameters<FBrickGISetupAdaptiveProbeIndirectArgsCS::FParameters>();
				Params->AdaptiveProbeCountSRV = GraphBuilder.CreateSRV(AdaptiveProbeCountBuf, PF_R32_UINT);
				Params->RWProbeIndirectArgs = GraphBuilder.CreateUAV(ProbeIndirectArgsBuf, PF_R32_UINT);
				Params->ProbeGridSize = ProbeGridSize;
				Params->MaxAdaptiveProbes = MaxAdaptiveProbes;
				TShaderMapRef<FBrickGISetupAdaptiveProbeIndirectArgsCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("SetupAdaptiveProbeIndirectArgs"), CS, Params, FIntVector(1, 1, 1));
			}

			AdaptiveProbeCountSRV     = GraphBuilder.CreateSRV(AdaptiveProbeCountBuf, PF_R32_UINT);
			AdaptiveProbeScreenPosSRV = GraphBuilder.CreateSRV(AdaptiveProbeScreenPosBuf, PF_R32_UINT);
			TileAdaptiveHeaderSRV     = GraphBuilder.CreateSRV(TileAdaptiveHeaderBuf, PF_R32_UINT);
			TileAdaptiveIndicesSRV    = GraphBuilder.CreateSRV(TileAdaptiveIndicesBuf, PF_R32_UINT);
		}
		else
		{
			AdaptiveProbeCountSRV     = GraphBuilder.CreateSRV(ZeroUintBuffer, PF_R32_UINT);
			AdaptiveProbeScreenPosSRV = AdaptiveProbeCountSRV;
		}

		// 3B. Reproject History Screen Probes -> Current Frame
		{
			FRDGTextureRef ProbeStateReproj = GraphBuilder.CreateTexture(ProbeStateDesc, TEXT("BrickGI.ProbeStateReproj"));
			auto* Params = GraphBuilder.AllocParameters<FReprojectScreenProbesCS::FParameters>();
			Params->IndirectArgs = bUseAdaptiveProbes ? ProbeIndirectArgsBuf : nullptr;
			Params->ProbeGeoTex = ProbeGeo;
			Params->ProbeStateTex = ProbeState;
			Params->PrevProbeGeoTex = PrevProbeGeo;
			Params->PrevProbeIrradianceTex = PrevProbeIrr;
			Params->PrevProbeSH_YTex = PrevProbeSH_Y;
			Params->PrevProbeSH_ChromaTex = PrevProbeSH_Chroma;
			Params->AdaptiveProbeCountSRV = AdaptiveProbeCountSRV;
			Params->RWProbeState = GraphBuilder.CreateUAV(ProbeStateReproj);
			Params->RWProbeIrradiance = GraphBuilder.CreateUAV(bUseCompactTraceList ? ProbeIrradiance : ProbeIrradianceReproj);
			Params->RWProbeSH_Y = bUseL1SH ? GraphBuilder.CreateUAV(bUseCompactTraceList ? ProbeSH_Y : ProbeSHReproj_Y) : nullptr;
			Params->RWProbeSH_Chroma = bUseL1SH ? GraphBuilder.CreateUAV(bUseCompactTraceList ? ProbeSH_Chroma : ProbeSHReproj_Chroma) : nullptr;
			Params->RWActiveTraceItems = GraphBuilder.CreateUAV(ActiveTraceItemsBuf);
			Params->RWActiveTraceCounter = GraphBuilder.CreateUAV(ActiveTraceCounterBuf, PF_R32_UINT);
			Params->WorldToPrevClip = WorldToPrevClip;
			Params->ViewRectMinSize = ViewRectMinSize;
			Params->CameraWorldPosCm = CurCamWorldPosCm;
			Params->PrevCameraWorldPosCm = PrevCamWorldPosCm;
			Params->ProbeGridSize = ProbeGridSize;
			Params->ProbeAtlasGridSize = ProbeAtlasGridSize;
			Params->MaxAdaptiveProbes = MaxAdaptiveProbes;
			Params->UseCompactTraceList = bUseCompactTraceList ? 1u : 0u;
			Params->MaxActiveTraceProbes = MaxActiveTraceProbes;
			FReprojectScreenProbesCS::FPermutationDomain Perm;
			Perm.Set<FReprojectScreenProbesCS::FUseL1SHDim>(bUseL1SH);
			TShaderMapRef<FReprojectScreenProbesCS> CS(ShaderMap, Perm);
			if (bUseAdaptiveProbes)
			{
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("ReprojectScreenProbes"), CS, Params,
					ProbeIndirectArgsBuf, sizeof(FRHIDispatchIndirectParameters));
			}
			else
			{
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("ReprojectScreenProbes"), CS, Params,
					FIntVector(FMath::DivideAndRoundUp(ProbeGridSize.X, 8), FMath::DivideAndRoundUp(ProbeGridSize.Y, 8), 1));
			}
			ProbeState = ProbeStateReproj;
		}
	}

	if (bUseCompactTraceList && !bUseDirectTraceIndirect)
	{
		auto* Params = GraphBuilder.AllocParameters<FBrickGISetupTraceIndirectArgsCS::FParameters>();
		Params->ActiveTraceCounterSRV = GraphBuilder.CreateSRV(ActiveTraceCounterBuf, PF_R32_UINT);
		Params->RWTraceIndirectArgs = GraphBuilder.CreateUAV(TraceIndirectArgsBuf, PF_R32_UINT);
		Params->MaxActiveTraceProbes = MaxActiveTraceProbes;
		TShaderMapRef<FBrickGISetupTraceIndirectArgsCS> CS(ShaderMap);
		FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("SetupTraceProbeIndirectArgs"), CS, Params, FIntVector(1, 1, 1));
	}

	// 3B.5 (Spec 004). Direction-level history reprojection: previous frame atlas -> current probes (1 UAV)
	if (bUseOcta)
	{
		auto* Params = GraphBuilder.AllocParameters<FOctaReprojectCS::FParameters>();
		Params->IndirectArgs = bUseAdaptiveProbes ? ProbeIndirectArgsBuf : nullptr;
		Params->ProbeGeoTex = ProbeGeo;
		Params->PrevProbeGeoTex = PrevProbeGeo;
		Params->PrevOctaTex = PrevOcta;
		Params->AdaptiveProbeCountSRV = AdaptiveProbeCountSRV;
		Params->RWOctaReproj = GraphBuilder.CreateUAV(OctaReproj);
		Params->WorldToPrevClip = WorldToPrevClip;
		Params->ViewRectMinSize = ViewRectMinSize;
		Params->CameraWorldPosCm = CurCamWorldPosCm;
		Params->PrevCameraWorldPosCm = PrevCamWorldPosCm;
		Params->ProbeGridSize = ProbeGridSize;
		Params->ProbeAtlasGridSize = ProbeAtlasGridSize;
		Params->MaxAdaptiveProbes = MaxAdaptiveProbes;
		TShaderMapRef<FOctaReprojectCS> CS(ShaderMap);
		if (bUseAdaptiveProbes)
		{
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("OctaReproject"), CS, Params, ProbeIndirectArgsBuf, 0);
		}
		else
		{
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("OctaReproject"), CS, Params, FIntVector(ProbeGridSize.X, ProbeGridSize.Y, 1));
		}
	}

	// 3C. Trace Active & Disoccluded Screen Probes via ScreenTrace + 5-Level 64-bit HDDA
	{
		FRDGTextureRef SafeProbeState = ProbeState;
		if (!bTraceFastPath && !SafeProbeState)
		{
			SafeProbeState = GraphBuilder.CreateTexture(
				FRDGTextureDesc::Create2D(FIntPoint(1, 1), PF_R8_UINT, FClearValueBinding::None, TexFlags),
				TEXT("BrickGI.DummyProbeState"));
			AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(SafeProbeState), FUintVector4(0u, 0u, 0u, 0u));
		}

		auto* Params = GraphBuilder.AllocParameters<FTraceScreenProbesHDDACS::FParameters>();
		Params->IndirectArgs = bUseCompactTraceList ? TraceIndirectArgsBuf : (bUseAdaptiveProbes ? ProbeIndirectArgsBuf : nullptr);
		Params->ProbeGeoTex = ProbeGeo;
		Params->ProbeStateTex = bTraceFastPath ? nullptr : SafeProbeState;
		Params->ProbeIrradianceReprojTex = bTraceFastPath ? nullptr : (bUseCompactTraceList ? GSystemTextures.GetBlackDummy(GraphBuilder) : ProbeIrradianceReproj);
		Params->OctaReprojTex = bUseOcta ? OctaReproj : nullptr;
		Params->ProbeSHReproj_YTex = (bTraceFastPath || !bUseL1SH) ? nullptr : (!bUseCompactTraceList ? ProbeSHReproj_Y : GSystemTextures.GetBlackDummy(GraphBuilder));
		Params->ProbeSHReproj_ChromaTex = (bTraceFastPath || !bUseL1SH) ? nullptr : (!bUseCompactTraceList ? ProbeSHReproj_Chroma : GSystemTextures.GetBlackDummy(GraphBuilder));
		Params->AdaptiveProbeCountSRV = bTraceFastPath ? nullptr : AdaptiveProbeCountSRV;
		Params->ActiveTraceItemsSRV = GraphBuilder.CreateSRV(ActiveTraceItemsBuf);
		Params->ActiveTraceCounterSRV = bTraceFastPath ? nullptr : GraphBuilder.CreateSRV(ActiveTraceCounterBuf, PF_R32_UINT);
		Params->SceneColorTex = ScreenTraceColorTex;
		Params->SceneDepthTex = (ScreenTraceMode != 0u) ? SceneDepthTex : GSystemTextures.GetBlackDummy(GraphBuilder);
		Params->GBufferCTex = SafeGBufferC;
		Params->PrevIndirectHistoryTex = PrevIndirect;
		Params->PrevIndirectHistoryDepthTex = PrevIndirectDepth;
		Params->BrickGroupBitMask = GraphBuilder.CreateSRV(BrickGroupBitMask);
		Params->BrickTexture = BrickTexture;
		Params->BrickBitMask = BrickBitMask;
		Params->BrickVoxelBitMask = BrickVoxelBitMask;
		Params->BrickOpacityAtlas = BrickOpacityAtlas;
		Params->BrickMappingAtlas = BrickMappingAtlas;
		Params->BrickPageTableTex = BrickPageTableTex;
		Params->BrickVisFacesLighting = VisFacesLighting;
		Params->RWProbeRadianceAtlas = bTraceFastPath ? nullptr : GraphBuilder.CreateUAV(ProbeRadianceAtlas);
		Params->RWProbeIrradiance = GraphBuilder.CreateUAV(ProbeIrradiance);
		Params->RWOctaTemporal = bUseOcta ? GraphBuilder.CreateUAV(OctaTemporal) : nullptr;
		Params->RWProbeSH_Y = bUseL1SH ? GraphBuilder.CreateUAV(ProbeSH_Y) : nullptr;
		Params->RWProbeSH_Chroma = bUseL1SH ? GraphBuilder.CreateUAV(ProbeSH_Chroma) : nullptr;
		Params->ProbeGridSize = ProbeGridSize;
		Params->ProbeAtlasGridSize = ProbeAtlasGridSize;
		Params->MaxAdaptiveProbes = MaxAdaptiveProbes;
		Params->WorldToClip = WorldToClip;
		Params->WorldToPrevClip = WorldToPrevClip;
		Params->ViewRectMinSize = ViewRectMinSize;
		Params->InvDeviceZToWorldZTransform = InvZTransform;
		Params->CameraWorldPosCm = CurCamWorldPosCm;
		Params->GIMapSize = GIMapSize;
		Params->HalfResShift = HalfResShift;
		Params->HasGBufferC = GBufferCTex ? 1u : 0u;
		Params->HasScreenTrace = ScreenTraceMode;
		Params->ScreenTraceQuality = ScreenTraceQuality;
		Params->UseCompactTraceList = bUseCompactTraceList ? 1u : 0u;
		Params->MaxActiveTraceProbes = MaxActiveTraceProbes;
		Params->PreExposure = ViewInfo.PreExposure;
		Params->WorldOriginCm = Upload->WorldOriginCm;
		Params->VoxelSizeCm = Upload->VoxelSizeCm;
		Params->SkyAmbientColor = SkyCol;
		Params->SkyIntensity = SkyIntensity;
		Params->View = ViewInfo.ViewUniformBuffer;
		SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, Params->SkyLightCubemap, Params->SkyLightCubemapSampler, Params->SkyLightCubemapMip, Params->SkyLightCubemapValid);
		Params->FrameIndex = ViewFrameIdx;
		Params->DebugViewMode = DebugView;
		Params->OctaTemporalAlpha = FMath::Clamp(CVarBrickGIOctaTemporalAlpha.GetValueOnRenderThread(), 0.0f, 1.0f);
		FTraceScreenProbesHDDACS::FPermutationDomain Perm;
		Perm.Set<FTraceScreenProbesHDDACS::FUseVoxelRTHDDADim>(bUseVoxelRTHDDAFinal);
		Perm.Set<FTraceScreenProbesHDDACS::FUseOctaDim>(bUseOcta);
		Perm.Set<FTraceScreenProbesHDDACS::FUseOctaSHConvDim>(bUseOctaSHConv);
		Perm.Set<FTraceScreenProbesHDDACS::FUseUniformDim>(bUseUniform);
		Perm.Set<FTraceScreenProbesHDDACS::FUseL1SHDim>(bUseL1SH);
		Perm.Set<FTraceScreenProbesHDDACS::FUseHalfRaysDim>(bUseHalfRays);
		Perm.Set<FTraceScreenProbesHDDACS::FUseTraceFastPathDim>(bTraceFastPath);
		TShaderMapRef<FTraceScreenProbesHDDACS> CS(ShaderMap, Perm);
		if (bUseCompactTraceList)
		{
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("TraceScreenProbesHDDA"), CS, Params, TraceIndirectArgsBuf, 0);
		}
		else if (bUseAdaptiveProbes)
		{
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("TraceScreenProbesHDDA"), CS, Params, ProbeIndirectArgsBuf, 0);
		}
		else
		{
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("TraceScreenProbesHDDA"), CS, Params,
				FIntVector(ProbeGridSize.X, ProbeGridSize.Y, 1));
		}
	}

	// 3C.4 (Spec 004 v2). Pure 3x3 spatial bilateral filter on world-space Irradiance Octahedron (feeds Integrate only; never fed back to PrevOcta!)
	if (bUseOcta)
	{
		auto* Params = GraphBuilder.AllocParameters<FOctaFilterCS::FParameters>();
		Params->IndirectArgs = bUseAdaptiveProbes ? ProbeIndirectArgsBuf : nullptr;
		Params->ProbeGeoTex = ProbeGeo;
		Params->OctaTemporalTex = OctaTemporal;
		Params->AdaptiveProbeCountSRV = AdaptiveProbeCountSRV;
		Params->AdaptiveProbeScreenPosSRV = AdaptiveProbeScreenPosSRV;
		Params->RWOctaFiltered = GraphBuilder.CreateUAV(OctaFiltered);
		Params->ProbeGridSize = ProbeGridSize;
		Params->ProbeAtlasGridSize = ProbeAtlasGridSize;
		Params->ViewRectMinSize = ViewRectMinSize;
		Params->MaxAdaptiveProbes = MaxAdaptiveProbes;
		TShaderMapRef<FOctaFilterCS> CS(ShaderMap);
		if (bUseAdaptiveProbes)
		{
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("OctaFilter"), CS, Params, ProbeIndirectArgsBuf, 0);
		}
		else
		{
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("OctaFilter"), CS, Params, FIntVector(ProbeGridSize.X, ProbeGridSize.Y, 1));
		}
	}

	// 3C.5+3D: Spatial Bilateral Filter + Screen Probe Mipmap (fused via 8x8 LDS when non-Adaptive & non-Octa & DebugView!=6)
	if (bUseFusedFilterMip)
	{
		auto* Params = GraphBuilder.AllocParameters<FFilterAndMipmapScreenProbesCS::FParameters>();
		Params->ProbeGeoTex = ProbeGeo;
		Params->ProbeIrradianceTex = bUseL1SH ? nullptr : ProbeIrradiance;
		Params->ProbeSH_YTex = bUseL1SH ? ProbeSH_Y : nullptr;
		Params->ProbeSH_ChromaTex = bUseL1SH ? ProbeSH_Chroma : nullptr;
		Params->RWProbeIrradianceFiltered = bUseL1SH ? nullptr : GraphBuilder.CreateUAV(ProbeIrradianceFiltered);
		Params->RWProbeSHFiltered_Y = bUseL1SH ? GraphBuilder.CreateUAV(ProbeSHFiltered_Y) : nullptr;
		Params->RWProbeSHFiltered_Chroma = bUseL1SH ? GraphBuilder.CreateUAV(ProbeSHFiltered_Chroma) : nullptr;
		Params->RWProbeIrradianceMip = bUseL1SH ? nullptr : GraphBuilder.CreateUAV(ProbeIrradianceMip);
		Params->RWProbeGeoMip = GraphBuilder.CreateUAV(ProbeGeoMip);
		Params->RWProbeSHMip_Y = bUseL1SH ? GraphBuilder.CreateUAV(ProbeSHMip_Y) : nullptr;
		Params->RWProbeSHMip_Chroma = bUseL1SH ? GraphBuilder.CreateUAV(ProbeSHMip_Chroma) : nullptr;
		Params->RWTraceIndirectArgs = GraphBuilder.CreateUAV(PersistentTraceIndirectArgs, PF_R32_UINT);
		Params->ProbeGridSize = ProbeGridSize;
		FFilterAndMipmapScreenProbesCS::FPermutationDomain Perm;
		Perm.Set<FFilterAndMipmapScreenProbesCS::FUseL1SHDim>(bUseL1SH);
		TShaderMapRef<FFilterAndMipmapScreenProbesCS> CS(ShaderMap, Perm);
		FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("FilterAndMipmapScreenProbes"), CS, Params,
			FIntVector(FMath::DivideAndRoundUp(ProbeGridSize.X, 8), FMath::DivideAndRoundUp(ProbeGridSize.Y, 8), 1));
	}
	else
	{
		// 3C.5. Spatial Bilateral Filter on Probe Grid (feeds downstream Mipmap & Integrate only)
		{
			auto* Params = GraphBuilder.AllocParameters<FFilterScreenProbesCS::FParameters>();
			Params->IndirectArgs = bUseAdaptiveProbes ? ProbeIndirectArgsBuf : nullptr;
			Params->ProbeGeoTex = ProbeGeo;
			Params->ProbeIrradianceTex = ProbeIrradiance;
			Params->ProbeSH_YTex = bUseL1SH ? ProbeSH_Y : nullptr;
			Params->ProbeSH_ChromaTex = bUseL1SH ? ProbeSH_Chroma : nullptr;
			Params->AdaptiveProbeCountSRV = AdaptiveProbeCountSRV;
			Params->AdaptiveProbeScreenPosSRV = AdaptiveProbeScreenPosSRV;
			Params->RWProbeIrradianceFiltered = GraphBuilder.CreateUAV(ProbeIrradianceFiltered);
			Params->RWProbeSHFiltered_Y = bUseL1SH ? GraphBuilder.CreateUAV(ProbeSHFiltered_Y) : nullptr;
			Params->RWProbeSHFiltered_Chroma = bUseL1SH ? GraphBuilder.CreateUAV(ProbeSHFiltered_Chroma) : nullptr;
			Params->ProbeGridSize = ProbeGridSize;
			Params->ProbeAtlasGridSize = ProbeAtlasGridSize;
			Params->ViewRectMinSize = ViewRectMinSize;
			Params->MaxAdaptiveProbes = MaxAdaptiveProbes;
			FFilterScreenProbesCS::FPermutationDomain Perm;
			Perm.Set<FFilterScreenProbesCS::FUseL1SHDim>(bUseL1SH);
			TShaderMapRef<FFilterScreenProbesCS> CS(ShaderMap, Perm);
			if (bUseAdaptiveProbes)
			{
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("FilterScreenProbes"), CS, Params,
					ProbeIndirectArgsBuf, sizeof(FRHIDispatchIndirectParameters));
			}
			else
			{
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("FilterScreenProbes"), CS, Params,
					FIntVector(FMath::DivideAndRoundUp(ProbeGridSize.X, 8), FMath::DivideAndRoundUp(ProbeGridSize.Y, 8), 1));
			}
		}

		// 3D. Build Screen Probe Mipmap for Hole Fallback (SIGGRAPH 2024 p.28)
		{
			auto* Params = GraphBuilder.AllocParameters<FBuildScreenProbeMipmapCS::FParameters>();
			Params->ProbeGeoTex = ProbeGeo;
			Params->ProbeIrradianceTex = ProbeIrradianceFiltered;
			Params->ProbeSH_YTex = bUseL1SH ? ProbeSHFiltered_Y : nullptr;
			Params->ProbeSH_ChromaTex = bUseL1SH ? ProbeSHFiltered_Chroma : nullptr;
			Params->RWProbeIrradianceMip = GraphBuilder.CreateUAV(ProbeIrradianceMip);
			Params->RWProbeGeoMip = GraphBuilder.CreateUAV(ProbeGeoMip);
			Params->RWProbeSHMip_Y = bUseL1SH ? GraphBuilder.CreateUAV(ProbeSHMip_Y) : nullptr;
			Params->RWProbeSHMip_Chroma = bUseL1SH ? GraphBuilder.CreateUAV(ProbeSHMip_Chroma) : nullptr;
			Params->ProbeGridSize = ProbeGridSize;
			FBuildScreenProbeMipmapCS::FPermutationDomain Perm;
			Perm.Set<FBuildScreenProbeMipmapCS::FUseL1SHDim>(bUseL1SH);
			TShaderMapRef<FBuildScreenProbeMipmapCS> CS(ShaderMap, Perm);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BuildScreenProbeMipmap"), CS, Params,
				FIntVector(FMath::DivideAndRoundUp(MipSize.X, 8), FMath::DivideAndRoundUp(MipSize.Y, 8), 1));
		}
	}

	// 3E+3F Fused: Integrate Screen Probes + Temporal Denoise -> R11G11B10F Color + R16F Depth (eliminates IndirectDiffuse DRAM round-trip)
	{
		const FVector2f InvGIMapSize(1.0f / float(FMath::Max(GIMapSize.X, 1)), 1.0f / float(FMath::Max(GIMapSize.Y, 1)));
		auto* Params = GraphBuilder.AllocParameters<FIntegrateScreenProbesCS::FParameters>();
		Params->SceneDepthTex = SceneDepthTex;
		Params->GBufferATex = SafeGBufferA;
		Params->ProbeGeoTex = ProbeGeo;
		Params->ProbeIrradianceTex = bNeedScalarFiltered ? ProbeIrradianceFiltered : nullptr;
		Params->ProbeIrradianceMipTex = bNeedScalarFiltered ? ProbeIrradianceMip : nullptr;
		Params->OctaFilteredTex = bUseOcta ? OctaFiltered : nullptr;
		Params->ProbeGeoMipTex = ProbeGeoMip;
		Params->ProbeSH_YTex = bUseL1SH ? ProbeSHFiltered_Y : nullptr;
		Params->ProbeSH_ChromaTex = bUseL1SH ? ProbeSHFiltered_Chroma : nullptr;
		Params->ProbeSHMip_YTex = bUseL1SH ? ProbeSHMip_Y : nullptr;
		Params->ProbeSHMip_ChromaTex = bUseL1SH ? ProbeSHMip_Chroma : nullptr;
		Params->TileAdaptiveHeaderSRV = TileAdaptiveHeaderSRV;
		Params->TileAdaptiveIndicesSRV = TileAdaptiveIndicesSRV;
		Params->AdaptiveProbeScreenPosSRV = bUseAdaptiveProbes ? AdaptiveProbeScreenPosSRV : nullptr;
		Params->BrickTexture = bIntegrateDebugView ? BrickTexture : nullptr;
		Params->BrickMappingAtlas = bIntegrateDebugView ? BrickMappingAtlas : nullptr;
		Params->BrickPageTableTex = bIntegrateDebugView ? BrickPageTableTex : nullptr;
		Params->BrickVisFacesLighting = bIntegrateDebugView ? VisFacesLighting : nullptr;
		Params->BrickVisFacesNormal = bIntegrateDebugView ? VisFacesNormal : nullptr;
		const bool bUseShortRangeAO = !bIntegrateDebugView && !bUseOcta && (CVarBrickGIShortRangeAO.GetValueOnRenderThread() != 0);
		Params->PrevIndirectHistoryTex = PrevIndirect;
		Params->PrevIndirectHistoryDepthTex = PrevIndirectDepth;
		Params->GBufferCTex = bUseShortRangeAO ? SafeGBufferC : nullptr;
		Params->RWIndirectHistoryOut = GraphBuilder.CreateUAV(IndirectHistoryOut);
		Params->RWIndirectHistoryDepthOut = GraphBuilder.CreateUAV(IndirectHistoryDepthOut);
		Params->ClipToCamRelWorld = ClipToCamRelWorld;
		Params->ClipToPrevClip = ClipToPrevClip;
		Params->ViewRectMinSize = ViewRectMinSize;
		Params->PixelToNDCScaleBias = PixelToNDCScaleBias;
		Params->InvDeviceZToWorldZTransform = InvZTransform;
		Params->CameraWorldPosCm = CurCamWorldPosCm;
		Params->ProbeGridSize = ProbeGridSize;
		Params->ProbeAtlasGridSize = ProbeAtlasGridSize;
		Params->GIMapSize = GIMapSize;
		Params->InvGIMapSize = InvGIMapSize;
		Params->HalfResShift = HalfResShift;
		Params->WorldOriginCm = Upload->WorldOriginCm;
		Params->VoxelSizeCm = Upload->VoxelSizeCm;
		Params->SkyAmbientColor = SkyCol;
		Params->SkyIntensity = SkyIntensity;
		Params->View = ViewInfo.ViewUniformBuffer;
		SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, Params->SkyLightCubemap, Params->SkyLightCubemapSampler, Params->SkyLightCubemapMip, Params->SkyLightCubemapValid);
		Params->NormalDecodeMode = NormalDecodeMode;
		Params->HasGBufferC = (bUseShortRangeAO && GBufferCTex) ? 1u : 0u;
		Params->DebugViewMode = DebugView;
		Params->FrameIndex = ViewFrameIdx;
		Params->IndirectIntensity = CVarBrickGIIndirectIntensity.GetValueOnRenderThread();
		Params->TemporalAlpha = CVarBrickGITemporalAlpha.GetValueOnRenderThread();
		Params->ShortRangeAORadius = FMath::Clamp(CVarBrickGIShortRangeAORadius.GetValueOnRenderThread(), 10.0f, 300.0f);
		Params->ShortRangeAOIntensity = FMath::Clamp(CVarBrickGIShortRangeAOIntensity.GetValueOnRenderThread(), 0.0f, 2.0f);
		FIntegrateScreenProbesCS::FPermutationDomain Perm;
		Perm.Set<FIntegrateScreenProbesCS::FUseL1SHDim>(bUseL1SH);
		Perm.Set<FIntegrateScreenProbesCS::FUseOctaDim>(bUseOcta);
		Perm.Set<FIntegrateScreenProbesCS::FUseOctaStochasticDim>(bUseOctaStochastic);
		Perm.Set<FIntegrateScreenProbesCS::FUseAdaptiveProbesDim>(bUseAdaptiveProbes);
		Perm.Set<FIntegrateScreenProbesCS::FUseDebugViewDim>(bIntegrateDebugView);
		Perm.Set<FIntegrateScreenProbesCS::FNormalDecodeModeDim>(bIntegrateDebugView ? 0 : FMath::Clamp<int32>(int32(NormalDecodeMode), 0, 2));
		Perm.Set<FIntegrateScreenProbesCS::FUseShortRangeAODim>(bUseShortRangeAO);
		Params->LinearClampSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		TShaderMapRef<FIntegrateScreenProbesCS> CS(ShaderMap, Perm);
		FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("IntegrateAndDenoiseScreenProbes"), CS, Params,
			FIntVector(FMath::DivideAndRoundUp(GIMapSize.X, 8), FMath::DivideAndRoundUp(GIMapSize.Y, 8), 1));
	}
	} // end legacy (!bUseNeuralProbe)

	// 3F.5 (Spec 011 + Pack 9/10 Mini-HZB & Virtual Reprojection): Half-Res Dynamic Glossy Specular GI
	if (bUseSpecularGI && !bUseNeuralSpecular)
	{
		const FIntPoint MiniMip0Size(FMath::Max(1, FMath::DivideAndRoundUp(GIMapSize.X, 2)), FMath::Max(1, FMath::DivideAndRoundUp(GIMapSize.Y, 2)));
		const FIntPoint MiniMip1Size(FMath::Max(1, FMath::DivideAndRoundUp(MiniMip0Size.X, 2)), FMath::Max(1, FMath::DivideAndRoundUp(MiniMip0Size.Y, 2)));
		FRDGTextureRef MiniHZBMip1Tex = GSystemTextures.GetBlackDummy(GraphBuilder);
		if (bUseMiniHZB && ScreenTraceMode != 0u)
		{
			FRDGTextureRef MiniMip1 = GraphBuilder.CreateTexture(FRDGTextureDesc::Create2D(MiniMip1Size, PF_R16F, FClearValueBinding::None, TexFlags), TEXT("BrickGI.MiniHZBMip1"));
			auto* HZBParams = GraphBuilder.AllocParameters<FBuildBrickGIMiniHZBCS::FParameters>();
			HZBParams->HalfResLinearDepthTex = IndirectHistoryDepthOut;
			HZBParams->RWMiniHZBMip1 = GraphBuilder.CreateUAV(MiniMip1);
			HZBParams->GIMapSize = GIMapSize;
			HZBParams->Mip1Size = MiniMip1Size;
			TShaderMapRef<FBuildBrickGIMiniHZBCS> HZBCS(ShaderMap);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BuildBrickGIMiniHZB"), HZBCS, HZBParams,
				FIntVector(FMath::DivideAndRoundUp(MiniMip0Size.X, 8), FMath::DivideAndRoundUp(MiniMip0Size.Y, 8), 1));
			MiniHZBMip1Tex = MiniMip1;
		}

		auto* Params = GraphBuilder.AllocParameters<FTraceBrickGISpecularCS::FParameters>();
		Params->SceneColorTex = ScreenTraceColorTex;
		Params->SceneDepthTex = SceneDepthTex;
		Params->GBufferATex = SafeGBufferA;
		Params->GBufferBTex = SafeGBufferB;
		Params->GBufferCTex = SafeGBufferC;
		Params->PrevIndirectHistoryTex = PrevIndirect;
		Params->PrevSpecularHistoryTex = PrevSpecular;
		Params->PrevIndirectHistoryDepthTex = PrevIndirectDepth;
		Params->HalfResLinearDepthTex = IndirectHistoryDepthOut;
		Params->MiniHZBMip1Tex = MiniHZBMip1Tex;
		Params->BrickGroupBitMask = GraphBuilder.CreateSRV(BrickGroupBitMask);
		Params->BrickTexture = BrickTexture;
		Params->BrickBitMask = BrickBitMask;
		Params->BrickVoxelBitMask = BrickVoxelBitMask;
		Params->BrickOpacityAtlas = BrickOpacityAtlas;
		Params->BrickMappingAtlas = BrickMappingAtlas;
		Params->BrickPageTableTex = BrickPageTableTex;
		Params->BrickVisFacesLighting = VisFacesLighting;
		Params->RWSpecularHistoryOut = GraphBuilder.CreateUAV(SpecularHistoryOut);
		Params->LinearClampSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		Params->ClipToWorld = ClipToWorld;
		Params->WorldToClip = WorldToClip;
		Params->WorldToPrevClip = WorldToPrevClip;
		Params->ViewRectMinSize = ViewRectMinSize;
		Params->InvDeviceZToWorldZTransform = InvZTransform;
		Params->CameraWorldPosCm = FVector3f(ViewInfo.ViewMatrices.GetViewOrigin());
		Params->GIMapSize = GIMapSize;
		Params->MiniHZBMip1Size = MiniMip1Size;
		Params->HalfResShift = HalfResShift;
		Params->NormalDecodeMode = NormalDecodeMode;
		Params->HasGBufferB = GBufferBTex ? 1u : 0u;
		Params->HasGBufferC = GBufferCTex ? 1u : 0u;
		Params->HasScreenTrace = ScreenTraceMode;
		Params->ScreenTraceQuality = ScreenTraceQuality;
		Params->HasMiniHZB = (bUseMiniHZB && ScreenTraceMode != 0u) ? 1u : 0u;
		Params->UseVirtualReprojection = bUseMirrorTemporalReuse ? 1u : 0u;
		Params->FrameIndex = ViewFrameIdx;
		Params->PreExposure = ViewInfo.PreExposure;
		Params->SpecularMaxRoughness = SpecularMaxRoughness;
		Params->TemporalAlpha = CVarBrickGITemporalAlpha.GetValueOnRenderThread();
		Params->WorldOriginCm = Upload->WorldOriginCm;
		Params->VoxelSizeCm = Upload->VoxelSizeCm;
		Params->SkyAmbientColor = SkyCol;
		Params->SkyIntensity = SkyIntensity;
		Params->SpecularSkyScale = SpecularSkyScale;
		Params->View = ViewInfo.ViewUniformBuffer;
		SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, Params->SkyLightCubemap, Params->SkyLightCubemapSampler, Params->SkyLightCubemapMip, Params->SkyLightCubemapValid);
		FTraceBrickGISpecularCS::FPermutationDomain SpecPerm;
		SpecPerm.Set<FTraceBrickGISpecularCS::FUseVoxelRTHDDADim>(bUseVoxelRTHDDAFinal);
		TShaderMapRef<FTraceBrickGISpecularCS> CS(ShaderMap, SpecPerm);
		FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("TraceBrickGISpecular"), CS, Params,
			FIntVector(FMath::DivideAndRoundUp(GIMapSize.X, 8), FMath::DivideAndRoundUp(GIMapSize.Y, 8), 1));
	}

	// 3F.8 (Spec 016 / Pack 9, on-demand): 64 KB (32x32x16 R11G11B10F) Volumetric Fog & Translucency GI 3D Volume
	FRDGTextureRef TranslucencyVolumeOut = nullptr;
	FVector3f TranslucencyVolumeMinCm = FVector3f::ZeroVector;
	FVector3f TranslucencyVolumeInvSizeCm = FVector3f::ZeroVector;
	if (bUseTranslucencyVolume)
	{
		const float HalfExtentCm = FMath::Clamp(CVarBrickGITranslucencyVolumeExtentCm.GetValueOnRenderThread(), 400.0f, 6400.0f);
		const FVector3f CellSizeCm((HalfExtentCm * 2.0f) / 32.0f, (HalfExtentCm * 2.0f) / 32.0f, HalfExtentCm / 16.0f);
		const FIntVector3 CamCell(
			FMath::FloorToInt(float(CurCamOrigin.X) / CellSizeCm.X),
			FMath::FloorToInt(float(CurCamOrigin.Y) / CellSizeCm.Y),
			FMath::FloorToInt(float(CurCamOrigin.Z) / CellSizeCm.Z));
		TranslucencyVolumeMinCm = FVector3f(
			float(CamCell.X - 16) * CellSizeCm.X,
			float(CamCell.Y - 16) * CellSizeCm.Y,
			float(CamCell.Z - 8)  * CellSizeCm.Z);
		TranslucencyVolumeInvSizeCm = FVector3f(
			1.0f / (CellSizeCm.X * 32.0f),
			1.0f / (CellSizeCm.Y * 32.0f),
			1.0f / (CellSizeCm.Z * 16.0f));

		const FRDGTextureDesc VolDesc = FRDGTextureDesc::Create3D(
			FIntVector(32, 32, 16), PF_FloatR11G11B10, FClearValueBinding::None, TexFlags);
		TranslucencyVolumeOut = GraphBuilder.CreateTexture(VolDesc, TEXT("BrickGI.TranslucencyVolume"));

		const bool bHasPrevVol = ViewHist.bHasTranslucencyVolume && ViewHist.PrevTranslucencyVolume.IsValid() &&
			FMath::IsNearlyEqual(ViewHist.LastTranslucencyVolumeExtentCm, HalfExtentCm);
		FRDGTextureRef PrevVolTex = bHasPrevVol
			? GraphBuilder.RegisterExternalTexture(ViewHist.PrevTranslucencyVolume)
			: GraphBuilder.CreateTexture(VolDesc, TEXT("BrickGI.DummyPrevTranslucencyVol"));
		if (!bHasPrevVol)
		{
			AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(PrevVolTex), FLinearColor::Black);
		}

		auto* VolParams = GraphBuilder.AllocParameters<FBuildBrickGITranslucencyVolumeCS::FParameters>();
		VolParams->BrickGroupBitMask = GraphBuilder.CreateSRV(BrickGroupBitMask);
		VolParams->BrickTexture = BrickTexture;
		VolParams->BrickBitMask = BrickBitMask;
		VolParams->BrickVoxelBitMask = BrickVoxelBitMask;
		VolParams->BrickOpacityAtlas = BrickOpacityAtlas;
		VolParams->BrickMappingAtlas = BrickMappingAtlas;
		VolParams->BrickPageTableTex = BrickPageTableTex;
		VolParams->BrickVisFacesLighting = VisFacesLighting;
		VolParams->PrevTranslucencyVolumeTex = PrevVolTex;
		VolParams->RWTranslucencyVolumeOut = GraphBuilder.CreateUAV(TranslucencyVolumeOut);
		VolParams->WorldOriginCm = Upload->WorldOriginCm;
		VolParams->VoxelSizeCm = Upload->VoxelSizeCm;
		VolParams->VolumeMinCm = TranslucencyVolumeMinCm;
		VolParams->VolumeCellSizeCm = CellSizeCm;
		VolParams->PrevVolumeCellShift = bHasPrevVol ? (CamCell - ViewHist.LastTranslucencyVolumeCell) : FIntVector3::ZeroValue;
		VolParams->HasPrevVolume = bHasPrevVol ? 1u : 0u;
		VolParams->SkyAmbientColor = SkyCol;
		VolParams->SkyIntensity = SkyIntensity;
		VolParams->FrameIndex = ViewFrameIdx;
		VolParams->View = ViewInfo.ViewUniformBuffer;
		SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, VolParams->SkyLightCubemap, VolParams->SkyLightCubemapSampler, VolParams->SkyLightCubemapMip, VolParams->SkyLightCubemapValid);

		FBuildBrickGITranslucencyVolumeCS::FPermutationDomain VolPerm;
		VolPerm.Set<FBuildBrickGITranslucencyVolumeCS::FUseVoxelRTHDDADim>(bUseVoxelRTHDDAFinal);
		TShaderMapRef<FBuildBrickGITranslucencyVolumeCS> VolCS(ShaderMap, VolPerm);
		FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BuildBrickGITranslucencyVolume"), VolCS, VolParams, FIntVector(8, 8, 4));

		// Promote to external immediately so the pooled render target handle is non-null and matched to current bounds
		// (QueueTextureExtraction only populates its output pointer at GraphBuilder.Execute(), which left Frame 1 null and Frame N mismatched!).
		const TRefCountPtr<IPooledRenderTarget>& ExtractedVol = GraphBuilder.ConvertToExternalTexture(TranslucencyVolumeOut);
		GraphBuilder.SetTextureAccessFinal(TranslucencyVolumeOut, ERHIAccess::SRVMask);
		ViewHist.PrevTranslucencyVolume = ExtractedVol;
		ViewHist.LastTranslucencyVolumeCell = CamCell;
		ViewHist.LastTranslucencyVolumeExtentCm = HalfExtentCm;
		ViewHist.bHasTranslucencyVolume = true;
		{
			FScopeLock Lock(&DataLock);
			LatestTranslucencyVolume = ExtractedVol;
			LatestTranslucencyVolumeMinCm = TranslucencyVolumeMinCm;
			LatestTranslucencyVolumeInvSizeCm = TranslucencyVolumeInvSizeCm;
		}
	}
	else if (ViewHist.bHasTranslucencyVolume)
	{
		ViewHist.PrevTranslucencyVolume.SafeRelease();
		ViewHist.bHasTranslucencyVolume = false;
		{
			FScopeLock Lock(&DataLock);
			LatestTranslucencyVolume.SafeRelease();
		}
	}

	// Queue per-view history extractions for next frame (skip if this exact ViewKey already queued extractions in this FRDGBuilder!)
	if (!bAlreadyExtractedThisGraph)
	{
		ViewHist.LastExtractedGraphId = CurrentGraphId;
		GraphBuilder.QueueTextureExtraction(ProbeGeo, &ViewHist.PrevProbeGeo);
		if (DebugView != 6u)
		{
			if (!bUseNeuralProbe)
			{
				GraphBuilder.QueueTextureExtraction(ProbeIrradiance, &ViewHist.PrevProbeIrradiance);
			}
			else
			{
				ViewHist.PrevProbeIrradiance.SafeRelease();
			}
			if (bUseL1SH)
			{
				GraphBuilder.QueueTextureExtraction(ProbeSH_Y,      &ViewHist.PrevProbeSH_Y);
				GraphBuilder.QueueTextureExtraction(ProbeSH_Chroma, &ViewHist.PrevProbeSH_Chroma);
			}
			if (bUseNeuralProbe)
			{
				// Extract pure temporal history ProbeLatent/Aux (NEVER ProbeLatentFiltered -> prevents infinite IIR blur!)
				GraphBuilder.QueueTextureExtraction(ProbeLatent,    &ViewHist.PrevProbeLatent);
				GraphBuilder.QueueTextureExtraction(ProbeLatentAux, &ViewHist.PrevProbeLatentAux);
			}
		}
		if (!bUseNeuralProbe)
		{
			ViewHist.PrevProbeLatent.SafeRelease();
			ViewHist.PrevProbeLatentAux.SafeRelease();
		}
		GraphBuilder.QueueTextureExtraction(IndirectHistoryOut,      &ViewHist.PrevIndirectHistory);
		GraphBuilder.QueueTextureExtraction(IndirectHistoryDepthOut, &ViewHist.PrevIndirectHistoryDepth);
		if (bNeedSpecHistory)
		{
			GraphBuilder.QueueTextureExtraction(SpecularHistoryOut, &ViewHist.PrevSpecularHistory);
		}
		else
		{
			ViewHist.PrevSpecularHistory.SafeRelease();
		}
		if (bUseOcta && DebugView != 6u)
		{
			// Extract pure temporal history OctaTemporal (NEVER OctaFiltered -> prevents infinite IIR spatial diffusion!)
			GraphBuilder.QueueTextureExtraction(OctaTemporal, &ViewHist.PrevOcta);
		}

		ViewHist.LastViewSize = ViewSize;
		ViewHist.LastGIMapSize = GIMapSize;
		ViewHist.LastProbeGridSize = ProbeGridSize;
		ViewHist.LastAtlasGridSize = ProbeAtlasGridSize;
		ViewHist.bLastL1SH = bUseL1SH;
		ViewHist.bLastOcta = bUseOcta;
		ViewHist.bLastNeuralProbe = bUseNeuralProbe;
		ViewHist.bLastAdaptiveProbes = bUseAdaptiveProbes;
		ViewHist.bLastSpecularGI = bNeedSpecHistory;
		ViewHist.PrevWorldToClip = WorldToClipD;
		ViewHist.PrevCameraOrigin = CurCamOrigin;
		ViewHist.PrevCameraForward = CurCamForward;
		ViewHist.bHasValidHistory = true;
	}

	GPUPool.LastViewSize = ViewSize;
	GPUPool.LastProbeGridSize = ProbeAtlasGridSize;
	uint64 ScreenProbeBytes =
		CalcTexBytes(ProbeGeoDesc) + (bUseFusedGenReproj ? 0 : CalcTexBytes(ProbeStateDesc)) +
		(bUseNeuralProbe ? 0 : CalcTexBytes(ProbeIrrDesc) * (bUseCompactTraceList ? 1 : 2)) +
		((!bUseNeuralProbe && DebugView != 0u) ? CalcTexBytes(ProbeDebugRadDesc) : 0) +
		CalcTexBytes(HistoryColorDesc) + CalcTexBytes(HistoryDepthDesc) + AdaptiveBufferBytes;
	if (bUseSpecularGI)
	{
		ScreenProbeBytes += CalcTexBytes(HistoryColorDesc);
	}
	if (bUseTranslucencyVolume)
	{
		ScreenProbeBytes += 32ull * 32ull * 16ull * 4ull; // 64 KB R11G11B10F 3D Volume
	}
	if (bUseL1SH)
	{
		const uint64 SHPairBytes = CalcTexBytes(ProbeSHYDesc) + CalcTexBytes(ProbeSHChromaDesc);
		const uint64 SHMipPairBytes = CalcTexBytes(MipSHYDesc) + CalcTexBytes(MipSHChromaDesc);
		ScreenProbeBytes += SHPairBytes * (bUseCompactTraceList ? 2 : 3) + SHMipPairBytes;
	}
	if (bUseNeuralProbe)
	{
		// Temporal ProbeLatent + Aux + transient FilteredAux + ProbeNeuralDiffuse (+ ProbeLatentFiltered only when NeuralSpecular=1) + Mip
		ScreenProbeBytes += CalcTexBytes(ProbeLatentDesc) * (bUseNeuralSpecular ? 2 : 1) +
			CalcTexBytes(ProbeLatentAuxDesc) * 3 + CalcTexBytes(MipIrrDesc) + CalcTexBytes(MipGeoDesc);
	}
	if (bUseOcta)
	{
		// Raw atlas is already counted above (ProbeRadDesc); Octa adds PrevOcta + OctaTemporal + transient(OctaReproj aliased with OctaFiltered) = 3x ProbeRadDesc.
		ScreenProbeBytes += CalcTexBytes(ProbeRadDesc) * 3;
	}
	GPUPool.MemoryStats.ScreenProbeAtlasBytes = ScreenProbeBytes;

	OutComp.SceneDepthTex = SceneDepthTex;
	OutComp.SafeGBufferA = SafeGBufferA;
	OutComp.SafeGBufferB = SafeGBufferB;
	OutComp.SafeGBufferC = SafeGBufferC;
	OutComp.SpecularHistoryOut = SpecularHistoryOut;
	OutComp.ProbeRadianceAtlas = ProbeRadianceAtlas;
	OutComp.IndirectHistoryOut = IndirectHistoryOut;
	OutComp.IndirectHistoryDepthOut = IndirectHistoryDepthOut;
	OutComp.OctaFiltered = OctaFiltered;
	OutComp.ProbeSHFiltered_Y = ProbeSHFiltered_Y;
	OutComp.ProbeSHFiltered_Chroma = ProbeSHFiltered_Chroma;
	OutComp.TranslucencyVolumeOut = TranslucencyVolumeOut;
	OutComp.TranslucencyVolumeMinCm = TranslucencyVolumeMinCm;
	OutComp.TranslucencyVolumeInvSizeCm = TranslucencyVolumeInvSizeCm;
	OutComp.bHasTranslucencyVolume = (TranslucencyVolumeOut != nullptr);
	OutComp.ClipToWorld = ClipToWorld;
	OutComp.ClipToCamRelWorld = ClipToCamRelWorld;
	OutComp.ViewRectMinSize = ViewRectMinSize;
	OutComp.PixelToNDCScaleBias = PixelToNDCScaleBias;
	OutComp.InvZTransform = InvZTransform;
	OutComp.CameraWorldPosCm = FVector3f(ViewInfo.ViewMatrices.GetViewOrigin());
	OutComp.ViewRect = ViewRect;
	OutComp.ProbeGridSize = ProbeGridSize;
	OutComp.ProbeAtlasGridSize = ProbeAtlasGridSize;
	OutComp.GIMapSize = GIMapSize;
	const bool bCompactMobileGBuffer = (FeatureLevel == ERHIFeatureLevel::ES3_1) &&
		(GBufferATex != nullptr) &&
		MobileUsesGBufferCustomData(ViewInfo.GetShaderPlatform()) &&
		!MobileUsesExtendedGBuffer(ViewInfo.GetShaderPlatform());
	OutComp.NormalDecodeMode = NormalDecodeMode;
	OutComp.HasCompactMobileGBuffer = bCompactMobileGBuffer ? 1u : 0u;
	OutComp.HasGBufferB = GBufferBTex ? 1u : 0u;
	OutComp.HasGBufferC = GBufferCTex ? 1u : 0u;
	OutComp.DebugView = DebugView;
	OutComp.PreExposure = ViewInfo.PreExposure;
	OutComp.SpecularIntensity = SpecularIntensity;
	OutComp.SpecularMaxRoughness = SpecularMaxRoughness;
	OutComp.bUseHalfRes = bUseHalfRes;
	OutComp.bUseL1SH = bUseL1SH;
	OutComp.bUseOcta = bUseOcta;
	OutComp.bUseSpecularGI = bUseSpecularGI;
	OutComp.bValid = true;
	if (bCpuProf)
	{
		const uint64 RT_End = FPlatformTime::Cycles64();
		RT_FGCycles = RT_End - T_FG0;
		static uint32 RTProfN = 0;
		static double AccRT = 0.0, AccVox = 0.0, AccLit = 0.0, AccFG = 0.0, MaxRT = 0.0;
		const double TotMs = FPlatformTime::ToMilliseconds64(RT_End - RT_Start);
		AccRT  += TotMs;
		AccVox += FPlatformTime::ToMilliseconds64(RT_VoxCycles);
		AccLit += FPlatformTime::ToMilliseconds64(RT_LightCycles);
		AccFG  += FPlatformTime::ToMilliseconds64(RT_FGCycles);
		MaxRT   = FMath::Max(MaxRT, TotMs);
		if (++RTProfN >= 40)
		{
			const double Inv = 1.0 / double(RTProfN);
			UE_LOG(LogMobileBrickGI, Display, TEXT("BRICKGI_RT_PROF n=%u total=%.3f (max=%.3f) voxSetup=%.3f lightAndInit=%.3f fgSetup=%.3f ms"),
				RTProfN, AccRT * Inv, MaxRT, AccVox * Inv, AccLit * Inv, AccFG * Inv);
			RTProfN = 0; AccRT = AccVox = AccLit = AccFG = MaxRT = 0.0;
		}
	}
	return OutComp;
}

BEGIN_SHADER_PARAMETER_STRUCT(FBrickGITileSplitCompositePassParameters, )
	SHADER_PARAMETER_STRUCT_INCLUDE(FBrickGICompositePS::FParameters, PS)
	SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint32>, MatteTileListSRV)
	SHADER_PARAMETER_RDG_BUFFER_SRV(Buffer<uint32>, GlossyTileListSRV)
	RDG_BUFFER_ACCESS(IndirectDrawArgs, ERHIAccess::IndirectArgs)
END_SHADER_PARAMETER_STRUCT()

void FBrickGIViewExtension::AddBrickGICompositePass(
	FRDGBuilder& GraphBuilder,
	const FViewInfo& ViewInfo,
	FRDGTextureRef SceneColorTarget,
	const FPendingCompositeData& Data,
	const FRenderTargetBindingSlots* OverrideRenderTargets)
{
	if (!Data.bValid || !SceneColorTarget)
	{
		return;
	}

	FGlobalShaderMap* ShaderMap = GetGlobalShaderMap(ViewInfo.GetFeatureLevel());
	if (!ShaderMap)
	{
		return;
	}

	// 3G. Composite into SceneColorTarget (hardware additive blend when DebugView==0 -> zero SceneColorCopy!)
	const bool bUseAdditiveBlend = (Data.DebugView == 0u);
	const bool bUseDebugView = (Data.DebugView != 0u);
	const bool bUseSpecular = Data.bUseSpecularGI && !bUseDebugView;
	const FIntRect ViewRect = Data.ViewRect;

	// Spec 016 (Pack 9) Option 1: 2x2 Quad-Shared LDS Compute Composite (-75% half-res depth fetches, skips sky & matte EnvBRDF)
	const bool bCanComputeComposite = !OverrideRenderTargets &&
		bUseAdditiveBlend &&
		(CVarBrickGIComputeComposite.GetValueOnRenderThread() != 0) &&
		EnumHasAnyFlags(SceneColorTarget->Desc.Flags, TexCreate_UAV) &&
		(SceneColorTarget->Desc.Format == PF_FloatRGBA ||
		 (ViewInfo.GetFeatureLevel() >= ERHIFeatureLevel::SM6 && SceneColorTarget->Desc.Format == PF_FloatR11G11B10));

	if (bCanComputeComposite)
	{
		auto* CSParams = GraphBuilder.AllocParameters<FBrickGIComposite2x2CS::FParameters>();
		CSParams->SceneDepthTex = Data.SceneDepthTex;
		CSParams->GBufferATex = Data.SafeGBufferA;
		CSParams->GBufferBTex = Data.SafeGBufferB;
		CSParams->GBufferCTex = Data.SafeGBufferC;
		CSParams->SpecularHistoryTex = bUseSpecular ? Data.SpecularHistoryOut : nullptr;
		CSParams->PrevIndirectHistoryTex = Data.IndirectHistoryOut;
		CSParams->PrevIndirectHistoryDepthTex = Data.IndirectHistoryDepthOut;
		CSParams->RWSceneColorOut = GraphBuilder.CreateUAV(SceneColorTarget);
		CSParams->ClipToCamRelWorld = Data.ClipToCamRelWorld;
		CSParams->ViewRectMinSize = Data.ViewRectMinSize;
		CSParams->PixelToNDCScaleBias = Data.PixelToNDCScaleBias;
		CSParams->InvDeviceZToWorldZTransform = Data.InvZTransform;
		CSParams->GIMapSize = Data.GIMapSize;
		CSParams->NormalDecodeMode = Data.NormalDecodeMode;
		CSParams->HasCompactMobileGBuffer = Data.HasCompactMobileGBuffer;
		CSParams->HasGBufferB = Data.HasGBufferB;
		CSParams->HasGBufferC = Data.HasGBufferC;
		CSParams->PreExposure = Data.PreExposure;
		CSParams->PreExposureOverPi = Data.PreExposure * (1.0f / UE_PI);
		CSParams->SpecularIntensity = Data.SpecularIntensity;
		CSParams->SpecularMaxRoughness = Data.SpecularMaxRoughness;

		FBrickGIComposite2x2CS::FPermutationDomain CSPerm;
		CSPerm.Set<FBrickGIComposite2x2CS::FUseHalfResDim>(Data.bUseHalfRes);
		CSPerm.Set<FBrickGIComposite2x2CS::FUseSpecularGIDim>(bUseSpecular);
		TShaderMapRef<FBrickGIComposite2x2CS> CS(ShaderMap, CSPerm);
		const FIntPoint ViewSize = ViewRect.Size();
		FComputeShaderUtils::AddPass(
			GraphBuilder,
			RDG_EVENT_NAME("BrickGIComposite_2x2CS"),
			CS,
			CSParams,
			FIntVector(FMath::DivideAndRoundUp(ViewSize.X, 16), FMath::DivideAndRoundUp(ViewSize.Y, 16), 1));
		return;
	}

	FRDGTextureRef SceneColorSrc = GSystemTextures.GetBlackDummy(GraphBuilder);
	if (!bUseAdditiveBlend)
	{
		const FRDGTextureDesc CopyDesc = FRDGTextureDesc::Create2D(
			SceneColorTarget->Desc.Extent,
			SceneColorTarget->Desc.Format,
			FClearValueBinding::None,
			TexCreate_ShaderResource | TexCreate_RenderTargetable);
		FRDGTextureRef SceneColorCopy = GraphBuilder.CreateTexture(CopyDesc, TEXT("BrickGI.SceneColorCopy"));
		AddCopyTexturePass(GraphBuilder, SceneColorTarget, SceneColorCopy);
		SceneColorSrc = SceneColorCopy;
	}

	const FVector2f InvGIMapSize(1.0f / float(FMath::Max(Data.GIMapSize.X, 1)), 1.0f / float(FMath::Max(Data.GIMapSize.Y, 1)));
	FRDGTextureRef SafeVolTex = nullptr;
	if (bUseDebugView)
	{
		if (Data.bHasTranslucencyVolume && Data.TranslucencyVolumeOut)
		{
			SafeVolTex = Data.TranslucencyVolumeOut;
		}
		else
		{
			SafeVolTex = GraphBuilder.CreateTexture(
				FRDGTextureDesc::Create3D(FIntVector(1, 1, 1), PF_FloatR11G11B10, FClearValueBinding::None, TexCreate_ShaderResource | TexCreate_UAV),
				TEXT("BrickGI.DummyTranslucencyVol"));
			AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(SafeVolTex), FLinearColor::Black);
		}
	}

	auto FillCommonPSParams = [&](FBrickGICompositePS::FParameters& OutPS, bool bBindSpecular)
	{
		OutPS.SceneColorTex = bUseDebugView ? SceneColorSrc : nullptr;
		OutPS.SceneDepthTex = Data.SceneDepthTex;
		OutPS.GBufferATex = Data.SafeGBufferA;
		OutPS.GBufferBTex = Data.SafeGBufferB;
		OutPS.GBufferCTex = Data.SafeGBufferC;
		OutPS.SpecularHistoryTex = bBindSpecular ? Data.SpecularHistoryOut : nullptr;
		OutPS.ProbeRadianceAtlasTex = bUseDebugView ? Data.ProbeRadianceAtlas : nullptr;
		OutPS.PrevIndirectHistoryTex = Data.IndirectHistoryOut;
		OutPS.PrevIndirectHistoryDepthTex = Data.IndirectHistoryDepthOut;
		OutPS.TranslucencyVolumeTex = bUseDebugView ? SafeVolTex : nullptr;
		OutPS.LinearClampSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		OutPS.ClipToWorld = Data.ClipToWorld;
		OutPS.ClipToCamRelWorld = Data.ClipToCamRelWorld;
		OutPS.ViewRectMinSize = Data.ViewRectMinSize;
		OutPS.PixelToNDCScaleBias = Data.PixelToNDCScaleBias;
		OutPS.InvDeviceZToWorldZTransform = Data.InvZTransform;
		OutPS.CameraWorldPosCm = Data.CameraWorldPosCm;
		OutPS.TranslucencyVolumeMinCm = Data.TranslucencyVolumeMinCm;
		OutPS.TranslucencyVolumeInvSizeCm = Data.TranslucencyVolumeInvSizeCm;
		OutPS.HasTranslucencyVolume = Data.bHasTranslucencyVolume ? 1u : 0u;
		OutPS.ProbeGridSize = Data.ProbeGridSize;
		OutPS.GIMapSize = Data.GIMapSize;
		OutPS.InvGIMapSize = InvGIMapSize;
		OutPS.NormalDecodeMode = Data.NormalDecodeMode;
		OutPS.HasCompactMobileGBuffer = Data.HasCompactMobileGBuffer;
		OutPS.HasGBufferB = Data.HasGBufferB;
		OutPS.HasGBufferC = Data.HasGBufferC;
		OutPS.DebugViewMode = Data.DebugView;
		OutPS.PreExposure = Data.PreExposure;
		OutPS.PreExposureOverPi = Data.PreExposure * (1.0f / UE_PI);
		OutPS.SpecularIntensity = Data.SpecularIntensity;
		OutPS.SpecularMaxRoughness = Data.SpecularMaxRoughness;
	};

	auto BindCompositeRenderTargets = [&](FRenderTargetBindingSlots& OutTargets) -> bool
	{
		if (OverrideRenderTargets)
		{
			OutTargets = *OverrideRenderTargets;
			return bUseAdditiveBlend &&
				OverrideRenderTargets->DepthStencil.GetTexture() != nullptr &&
				OverrideRenderTargets->DepthStencil.GetDepthStencilAccess().IsUsingDepth() &&
				CVarBrickGICompositeSkyCull.GetValueOnRenderThread() != 0;
		}
		OutTargets[0] = FRenderTargetBinding(SceneColorTarget, ERenderTargetLoadAction::ELoad);
		const bool bCanStandaloneSkyCull = bUseAdditiveBlend &&
			CVarBrickGICompositeSkyCull.GetValueOnRenderThread() != 0 &&
			Data.SceneDepthTex != nullptr &&
			EnumHasAnyFlags(Data.SceneDepthTex->Desc.Flags, TexCreate_DepthStencilTargetable) &&
			Data.SceneDepthTex->Desc.Extent == SceneColorTarget->Desc.Extent;
		if (bCanStandaloneSkyCull)
		{
			OutTargets.DepthStencil = FDepthStencilBinding(
				Data.SceneDepthTex,
				ERenderTargetLoadAction::ELoad,
				ERenderTargetLoadAction::ENoAction,
				FExclusiveDepthStencil::DepthRead_StencilNop);
			return true;
		}
		return false;
	};

	// Spec 016 (Pack 9) Option 2: Single-RenderPass Glossy-Tile Split PS (100% TBDR / ES3.1 / SM6 safe!)
	// Splits 16x16 screen tiles into Matte (low-register DiffuseOnly PS, 2x AGX occupancy) and Glossy (Specular PS),
	// skipping sky-only tiles completely — all inside ONE Raster RenderPass (zero RT load/store bounce!).
	const bool bUseTileSplitPS = bUseAdditiveBlend && bUseSpecular &&
		(CVarBrickGICompositeTileSplit.GetValueOnRenderThread() != 0);

	if (bUseTileSplitPS)
	{
		const FIntPoint ViewSize = ViewRect.Size();
		const FIntPoint TileGridSize(FMath::DivideAndRoundUp(ViewSize.X, 16), FMath::DivideAndRoundUp(ViewSize.Y, 16));
		const uint32 MaxTiles = FMath::Max<uint32>(uint32(TileGridSize.X * TileGridSize.Y), 1u);

		FRDGBufferRef MatteTileListBuf  = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), MaxTiles), TEXT("BrickGI.CompMatteTiles"));
		FRDGBufferRef GlossyTileListBuf = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), MaxTiles), TEXT("BrickGI.CompGlossyTiles"));
		FRDGBufferRef DrawArgsBuf       = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateIndirectDesc<FRHIDrawIndirectParameters>(2), TEXT("BrickGI.CompTileDrawArgs"));

		AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(DrawArgsBuf, PF_R32_UINT), 0u);
		{
			auto* ClassParams = GraphBuilder.AllocParameters<FBrickGIClassifyCompositeTilesCS::FParameters>();
			ClassParams->SceneDepthTex = Data.SceneDepthTex;
			ClassParams->GBufferBTex = Data.SafeGBufferB;
			ClassParams->RWMatteTileList = GraphBuilder.CreateUAV(MatteTileListBuf, PF_R32_UINT);
			ClassParams->RWGlossyTileList = GraphBuilder.CreateUAV(GlossyTileListBuf, PF_R32_UINT);
			ClassParams->RWCompositeDrawArgs = GraphBuilder.CreateUAV(DrawArgsBuf, PF_R32_UINT);
			ClassParams->ViewRectMinSize = Data.ViewRectMinSize;
			ClassParams->TileGridSize = TileGridSize;
			ClassParams->HasGBufferB = Data.HasGBufferB;
			ClassParams->SpecularMaxRoughness = Data.SpecularMaxRoughness;
			TShaderMapRef<FBrickGIClassifyCompositeTilesCS> ClassCS(ShaderMap);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("ClassifyCompositeTiles"), ClassCS, ClassParams,
				FIntVector(TileGridSize.X, TileGridSize.Y, 1));
		}

		auto* SplitParams = GraphBuilder.AllocParameters<FBrickGITileSplitCompositePassParameters>();
		FillCommonPSParams(SplitParams->PS, true);
		const bool bSkyCull = BindCompositeRenderTargets(SplitParams->PS.RenderTargets);
		SplitParams->MatteTileListSRV  = GraphBuilder.CreateSRV(MatteTileListBuf, PF_R32_UINT);
		SplitParams->GlossyTileListSRV = GraphBuilder.CreateSRV(GlossyTileListBuf, PF_R32_UINT);
		SplitParams->IndirectDrawArgs  = DrawArgsBuf;

		TShaderMapRef<FBrickGICompositeTileVS> TileVS(ShaderMap);
		FBrickGICompositePS::FPermutationDomain MattePerm;
		MattePerm.Set<FBrickGICompositePS::FUseHalfResDim>(Data.bUseHalfRes);
		MattePerm.Set<FBrickGICompositePS::FUseFastPathDim>(Data.bUseHalfRes && (CVarBrickGICompositeFastPath.GetValueOnRenderThread() != 0));
		MattePerm.Set<FBrickGICompositePS::FUseSpecularGIDim>(false);
		MattePerm.Set<FBrickGICompositePS::FUseDebugViewDim>(false);
		TShaderMapRef<FBrickGICompositePS> MattePS(ShaderMap, MattePerm);

		FBrickGICompositePS::FPermutationDomain GlossyPerm = MattePerm;
		GlossyPerm.Set<FBrickGICompositePS::FUseSpecularGIDim>(true);
		TShaderMapRef<FBrickGICompositePS> GlossyPS(ShaderMap, GlossyPerm);

		const FVector4f ViewRectMinSize = Data.ViewRectMinSize;
		GraphBuilder.AddPass(
			RDG_EVENT_NAME("BrickGIComposite_TileSplit%s", bSkyCull ? TEXT("_SkyCull") : TEXT("")),
			SplitParams,
			ERDGPassFlags::Raster,
			[TileVS, MattePS, GlossyPS, SplitParams, ViewRect, ViewRectMinSize, bSkyCull](FRHICommandList& RHICmdList)
			{
				SplitParams->IndirectDrawArgs->MarkResourceAsUsed();
				FRHIBuffer* DrawArgsRHI = SplitParams->IndirectDrawArgs->GetIndirectRHICallBuffer();

				FGraphicsPipelineStateInitializer GraphicsPSOInit;
				RHICmdList.ApplyCachedRenderTargets(GraphicsPSOInit);
				GraphicsPSOInit.BlendState = TStaticBlendState<CW_RGB, BO_Add, BF_One, BF_One>::GetRHI();
				GraphicsPSOInit.RasterizerState = TStaticRasterizerState<>::GetRHI();
				GraphicsPSOInit.DepthStencilState = bSkyCull
					? TStaticDepthStencilState<false, CF_DepthFarther>::GetRHI()
					: TStaticDepthStencilState<false, CF_Always>::GetRHI();
				GraphicsPSOInit.BoundShaderState.VertexDeclarationRHI = GEmptyVertexDeclaration.VertexDeclarationRHI;
				GraphicsPSOInit.BoundShaderState.VertexShaderRHI = TileVS.GetVertexShader();
				GraphicsPSOInit.PrimitiveType = PT_TriangleList;

				RHICmdList.SetViewport(float(ViewRect.Min.X), float(ViewRect.Min.Y), 0.0f, float(ViewRect.Max.X), float(ViewRect.Max.Y), 1.0f);

				// Draw 1: Matte tiles -> slim low-register DiffuseOnly PS
				GraphicsPSOInit.BoundShaderState.PixelShaderRHI = MattePS.GetPixelShader();
				SetGraphicsPipelineState(RHICmdList, GraphicsPSOInit, 0);
				FBrickGICompositeTileVS::FParameters MatteVSParams;
				MatteVSParams.CompositeTileListSRV = SplitParams->MatteTileListSRV;
				MatteVSParams.ViewRectMinSize = ViewRectMinSize;
				SetShaderParameters(RHICmdList, TileVS, TileVS.GetVertexShader(), MatteVSParams);
				SetShaderParameters(RHICmdList, MattePS, MattePS.GetPixelShader(), SplitParams->PS);
				RHICmdList.DrawPrimitiveIndirect(DrawArgsRHI, 0);

				// Draw 2: Glossy tiles -> Specular+Diffuse PS (0 instances on matte scenes!)
				GraphicsPSOInit.BoundShaderState.PixelShaderRHI = GlossyPS.GetPixelShader();
				SetGraphicsPipelineState(RHICmdList, GraphicsPSOInit, 0);
				FBrickGICompositeTileVS::FParameters GlossyVSParams;
				GlossyVSParams.CompositeTileListSRV = SplitParams->GlossyTileListSRV;
				GlossyVSParams.ViewRectMinSize = ViewRectMinSize;
				SetShaderParameters(RHICmdList, TileVS, TileVS.GetVertexShader(), GlossyVSParams);
				SetShaderParameters(RHICmdList, GlossyPS, GlossyPS.GetPixelShader(), SplitParams->PS);
				RHICmdList.DrawPrimitiveIndirect(DrawArgsRHI, sizeof(FRHIDrawIndirectParameters));
			});
		return;
	}

	auto* Params = GraphBuilder.AllocParameters<FBrickGICompositePS::FParameters>();
	FillCommonPSParams(*Params, bUseSpecular);
	const bool bSkyCull = BindCompositeRenderTargets(Params->RenderTargets);

	TShaderMapRef<FBrickGICompositeVS> VS(ShaderMap);
	FBrickGICompositePS::FPermutationDomain CompPerm;
	CompPerm.Set<FBrickGICompositePS::FUseHalfResDim>(Data.bUseHalfRes);
	CompPerm.Set<FBrickGICompositePS::FUseFastPathDim>(Data.bUseHalfRes && (CVarBrickGICompositeFastPath.GetValueOnRenderThread() != 0));
	CompPerm.Set<FBrickGICompositePS::FUseSpecularGIDim>(bUseSpecular);
	CompPerm.Set<FBrickGICompositePS::FUseDebugViewDim>(bUseDebugView);
	TShaderMapRef<FBrickGICompositePS> PS(ShaderMap, CompPerm);

	GraphBuilder.AddPass(
		RDG_EVENT_NAME("BrickGIComposite%s", bSkyCull ? TEXT("_SkyCull") : TEXT("")),
		Params,
		ERDGPassFlags::Raster,
		[VS, PS, Params, ViewRect, bUseAdditiveBlend, bSkyCull](FRHICommandList& RHICmdList)
		{
			FGraphicsPipelineStateInitializer GraphicsPSOInit;
			RHICmdList.ApplyCachedRenderTargets(GraphicsPSOInit);
			GraphicsPSOInit.BlendState = bUseAdditiveBlend
				? TStaticBlendState<CW_RGB, BO_Add, BF_One, BF_One>::GetRHI()
				: TStaticBlendState<>::GetRHI();
			GraphicsPSOInit.RasterizerState = TStaticRasterizerState<>::GetRHI();
			GraphicsPSOInit.DepthStencilState = bSkyCull
				? TStaticDepthStencilState<false, CF_DepthFarther>::GetRHI()
				: TStaticDepthStencilState<false, CF_Always>::GetRHI();
			GraphicsPSOInit.BoundShaderState.VertexDeclarationRHI = GEmptyVertexDeclaration.VertexDeclarationRHI;
			GraphicsPSOInit.BoundShaderState.VertexShaderRHI = VS.GetVertexShader();
			GraphicsPSOInit.BoundShaderState.PixelShaderRHI = PS.GetPixelShader();
			GraphicsPSOInit.PrimitiveType = PT_TriangleList;
			SetGraphicsPipelineState(RHICmdList, GraphicsPSOInit, 0);

			RHICmdList.SetViewport(float(ViewRect.Min.X), float(ViewRect.Min.Y), 0.0f, float(ViewRect.Max.X), float(ViewRect.Max.Y), 1.0f);
			SetShaderParameters(RHICmdList, PS, PS.GetPixelShader(), *Params);
			RHICmdList.DrawPrimitive(0, 1, 1);
		});
}
