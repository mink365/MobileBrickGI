#include "BrickGIViewExtension.h"
#include "MobileBrickGI.h"
#include "BrickGIShaders.h"
#include "BrickHwVoxelizer.h"
#include "RenderGraphBuilder.h"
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
#if defined(__has_include) && __has_include("MobileTileCompositeHook.h")
#define BRICKGI_HAS_MOBILE_TILE_HOOK 1
#include "MobileTileCompositeHook.h"
#else
#define BRICKGI_HAS_MOBILE_TILE_HOOK 0
#endif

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
	GPUPool.ReleaseAll();
}

void FBrickGIViewExtension::SubmitWorldUpload(const UWorld* World, const TSharedPtr<FBrickGIFrameUpload>& Upload)
{
	FScopeLock Lock(&DataLock);
	WorldUploads.Add(World, Upload);
	ActiveUpload = Upload;

	if (Upload.IsValid())
	{
		const bool bHasMutation = Upload->bResetAll ||
			Upload->Reprojection.bNeedsReprojection ||
			!Upload->BricksToClear.IsEmpty() ||
			!Upload->BricksToVoxelize.IsEmpty();
		if (bHasMutation)
		{
			TArray<TSharedPtr<FBrickGIFrameUpload>>& Queue = PendingWorldMutations.FindOrAdd(World);
			if (Upload->bResetAll)
			{
				Queue.Reset();
			}
			Queue.Add(Upload);
		}
	}
}

void FBrickGIViewExtension::UnregisterWorldUpload(const UWorld* World)
{
	FScopeLock Lock(&DataLock);
	WorldUploads.Remove(World);
	PendingWorldMutations.Remove(World);
	PendingHwVoxRetryBricks.Remove(World);
	PendingPageReclaims.Remove(World);
	if (WorldUploads.IsEmpty())
	{
		ActiveUpload.Reset();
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
					if (FBrickGIViewHistory* ViewHist = GPUPool.ViewHistories.Find(ViewKey))
					{
						GraphBuilder.QueueTextureExtraction(FinalSceneColor, &ViewHist->PrevSceneColor);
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

	const uint32 DebugView = uint32(FMath::Clamp(CVarBrickGIDebugView.GetValueOnRenderThread(), 0, 6));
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

FBrickGIViewExtension::FPoolRDGTextures FBrickGIViewExtension::AcquirePoolTextures(FRDGBuilder& GraphBuilder, bool bForceClear, bool bNeedLegacyHDDA, int32 PoolPreset)
{
	FPoolRDGTextures Out;
	const bool bHasValidPool = GPUPool.bInitialized &&
		(!bNeedLegacyHDDA || GPUPool.bHasLegacyHDDA) &&
		(GPUPool.LastPoolPreset == PoolPreset) &&
		GPUPool.BrickGroupBitMask.IsValid() &&
		GPUPool.BrickTexture.IsValid() &&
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
		GPUPool.PersistentNeuralTraceCounter.IsValid();

	if (bHasValidPool && !bForceClear)
	{
		Out.BrickGroupBitMask           = GraphBuilder.RegisterExternalBuffer(GPUPool.BrickGroupBitMask,  TEXT("BrickGI.BrickGroupBitMask"));
		Out.BrickTexture                = GraphBuilder.RegisterExternalTexture(GPUPool.BrickTexture,      TEXT("BrickGI.BrickTexture"));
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
	Out.BrickBitMask                = GraphBuilder.CreateTexture(BrickMaskDesc,    TEXT("BrickGI.BrickBitMask"));
	Out.BrickVoxelBitMask           = GraphBuilder.CreateTexture(VoxelBitMaskDesc, TEXT("BrickGI.BrickVoxelBitMask"));
	Out.BrickOpacityAtlas           = GraphBuilder.CreateTexture(OpacityDesc,      TEXT("BrickGI.BrickOpacityAtlas"));
	Out.BrickMappingAtlas           = GraphBuilder.CreateTexture(MappingDesc,      TEXT("BrickGI.BrickMappingAtlas"));
	Out.BrickPageTableTex           = GraphBuilder.CreateTexture(PageTableTexDesc, TEXT("BrickGI.BrickPageTableTex"));
	Out.VisFacesAlbedo              = GraphBuilder.CreateTexture(VisU32Desc,    TEXT("BrickGI.VisFacesAlbedoAtlas"));
	Out.VisFacesNormal              = GraphBuilder.CreateTexture(VisU16Desc,    TEXT("BrickGI.VisFacesNormalAtlas"));
	Out.VisFacesLighting            = GraphBuilder.CreateTexture(VisHDRDesc,    TEXT("BrickGI.VisFacesLightingAtlas"));
	Out.ZeroUintBuffer              = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), 1), TEXT("BrickGI.ZeroUintBuffer"));
	Out.PersistentTraceIndirectArgs  = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateIndirectDesc<FRHIDispatchIndirectParameters>(2), TEXT("BrickGI.PersistentTraceIndirectArgs"));
	Out.PersistentNeuralTraceCounter = GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), 1), TEXT("BrickGI.PersistentNeuralTraceCounter"));

	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.BrickGroupBitMask), 0u);
	AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(Out.BrickTexture),      uint32(BrickGIConstants::InvalidAtlasBias));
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

	GraphBuilder.QueueBufferExtraction(Out.BrickGroupBitMask,           &GPUPool.BrickGroupBitMask);
	GraphBuilder.QueueTextureExtraction(Out.BrickTexture,               &GPUPool.BrickTexture);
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
	GPUPool.LastPoolPreset = PoolPreset;
	GPUPool.ReleaseAllHistories();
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
	FPendingCompositeData OutComp;
	if (!SceneColorTarget || !SceneDepthTex)
	{
		return OutComp;
	}

	TSharedPtr<FBrickGIFrameUpload> Upload;
	TArray<TSharedPtr<FBrickGIFrameUpload>> QueuedMutations;
	const UWorld* ViewWorld = InView.Family && InView.Family->Scene ? InView.Family->Scene->GetWorld() : nullptr;
	{
		FScopeLock Lock(&DataLock);
		if (ViewWorld)
		{
			if (const TSharedPtr<FBrickGIFrameUpload>* Found = WorldUploads.Find(ViewWorld))
			{
				Upload = *Found;
			}
			if (TArray<TSharedPtr<FBrickGIFrameUpload>>* FoundQueue = PendingWorldMutations.Find(ViewWorld))
			{
				QueuedMutations = MoveTemp(*FoundQueue);
				FoundQueue->Reset();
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
		// Re-queue mutations so they are never lost if a tiny view ran before the main viewport!
		if (ViewWorld && !QueuedMutations.IsEmpty())
		{
			FScopeLock Lock(&DataLock);
			TArray<TSharedPtr<FBrickGIFrameUpload>>& Queue = PendingWorldMutations.FindOrAdd(ViewWorld);
			QueuedMutations.Append(Queue);
			Queue = MoveTemp(QueuedMutations);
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
	}
	if (ViewWorld != nullptr)
	{
		LastPoolWorld = ViewWorld;
	}

	const bool bNeedLegacyHDDA = (CVarBrickGIHDDAOpt.GetValueOnRenderThread() == 0);
	const uint32 WriteLegacyMasks = bNeedLegacyHDDA ? 1u : 0u;
	const int32 PoolPreset = FMath::Clamp(CVarBrickGIPoolPreset.GetValueOnRenderThread(), 0, 1);
	// Acquire persistent texture pool (15.56 MB Standard / 8.31 MB Mobile Low when HDDAOpt=1)
	const FPoolRDGTextures PoolTex = AcquirePoolTextures(GraphBuilder, bForceReset, bNeedLegacyHDDA, PoolPreset);
	FRDGBufferRef  BrickGroupBitMask           = PoolTex.BrickGroupBitMask;
	FRDGTextureRef BrickTexture                = PoolTex.BrickTexture;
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

	const FVector3f SkyCol(Upload->SkyAmbientColor.R, Upload->SkyAmbientColor.G, Upload->SkyAmbientColor.B);
	const float SkyIntensity = CVarBrickGISkyIntensity.GetValueOnRenderThread();
	const float SpecularSkyScale = FMath::Max(0.0f, CVarBrickGISpecularSkyScale.GetValueOnRenderThread());

	// Pack 6 P0-3: Non-blocking poll of any completed GPU PageCursor readbacks
	PollPageCursorReadbacks();

	// ========================================================================
	// STAGE 1: BRICKLIZER (FIFO queue drain: ZERO dropped bricks even during GT>RT hitches!)
	// ========================================================================
	TArray<FBrickGIDispatchBrickGPU> NewlyVoxelizedForLighting;
	for (const TSharedPtr<FBrickGIFrameUpload>& Mut : QueuedMutations)
	{
		if (!Mut.IsValid())
		{
			continue;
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
				TShaderMapRef<FBrickReprojectTextureCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("ReprojectBrickTexture"), CS, Params,
					FIntVector(BrickGIConstants::WorldBricksXY / 4, BrickGIConstants::WorldBricksXY / 4, BrickGIConstants::WorldBricksZ / 4));
			}
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickReprojectGroupMaskCS::FParameters>();
				Params->SrcBrickGroupBitMask = GraphBuilder.CreateSRV(BrickGroupBitMask);
				Params->DstBrickGroupBitMask = GraphBuilder.CreateUAV(TmpGroupMask);
				Params->BrickShift = Mut->Reprojection.BrickShift;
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

			TShaderMapRef<FBrickClearCS> CS(ShaderMap);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("ClearBricks"), CS, Params,
				FIntVector(FMath::DivideAndRoundUp(Mut->BricksToClear.Num(), 64), 1, 1));
		}

		// 1C. Incremental Voxelization (Spec 006 3-Axis HW Raster OR Compute Triangle-AABB) + FixHoles + VisFaceCompact
		const FScene* RenderScene = (ViewInfo.Family && ViewInfo.Family->Scene) ? ViewInfo.Family->Scene->GetRenderScene() : nullptr;
		const bool bRunHwVox = Mut->bHwVoxelize && (RenderScene != nullptr);
		if (!Mut->BricksToVoxelize.IsEmpty() && !Mut->BrickPageTable.IsEmpty() && (bRunHwVox || !Mut->VoxelizerTriangles.IsEmpty()))
		{
			RDG_EVENT_SCOPE(GraphBuilder, "BrickGI.VoxelizeAndCompact");

			const uint32 NumBricks = uint32(Mut->BricksToVoxelize.Num());
			const uint32 TotalTempFaces = NumBricks * 512u * 6u;

			FRDGBufferRef DispatchBuf = CreateStructuredBuffer(
				GraphBuilder, TEXT("BrickGI.DispatchBricks"),
				sizeof(FBrickGIDispatchBrickGPU), NumBricks,
				Mut->BricksToVoxelize.GetData(), NumBricks * sizeof(FBrickGIDispatchBrickGPU));

			FRDGBufferRef PageTableBuf = CreateStructuredBuffer(
				GraphBuilder, TEXT("BrickGI.BrickPageTable"),
				sizeof(uint32), Mut->BrickPageTable.Num(),
				Mut->BrickPageTable.GetData(), Mut->BrickPageTable.Num() * sizeof(uint32));

			// Pack 4: Compact 8-byte FTempVoxelFace (6x smaller than 48B float4x3 -> -83% dynamic voxelization DRAM!)
			FRDGBufferRef TempFacesA = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), TotalTempFaces), TEXT("BrickGI.TempFacesA"));
			FRDGBufferRef TempFacesB = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), TotalTempFaces), TEXT("BrickGI.TempFacesB"));
			FRDGBufferRef PageCursorBuf = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateStructuredDesc(sizeof(uint32), NumBricks), TEXT("BrickGI.PageCursor"));

			// Pack 6 P0-4: Per-subblock 64-bit TempBrickSolidMask (64 B/brick) lets Resolve/FixHoles/VisFaceCompact skip ~85-90% empty voxels!
			const bool bUseTempSolidMask = bRunHwVox && !bNeedLegacyHDDA;
			FRDGBufferRef TempBrickSolidMaskBuf = nullptr;
			if (bRunHwVox)
			{
				TempBrickSolidMaskBuf = GraphBuilder.CreateBuffer(
					FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), FMath::Max(NumBricks * 8u, 1u)),
					TEXT("BrickGI.TempBrickSolidMask"));
				TArray<FIntVector3> FallbackGlobalBricks;
				AddBrickHwVoxelizationPass(
					GraphBuilder,
					RenderScene,
					ViewInfo,
					Mut->BricksToVoxelize,
					Mut->WorldOriginCm,
					Mut->VoxelSizeCm,
					TempFacesA,
					TempBrickSolidMaskBuf,
					bUseTempSolidMask,
					&FallbackGlobalBricks);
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

			// FixHoles + eliminate interior occluded faces (including cross-brick boundary seams!)
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickFixHolesCS::FParameters>();
				Params->DispatchBricks = GraphBuilder.CreateSRV(DispatchBuf);
				Params->TempBrickFacesIn = GraphBuilder.CreateSRV(TempFacesA);
				Params->TempBrickSolidMask = GraphBuilder.CreateSRV(TempBrickSolidMaskBuf);
				Params->BrickTexture = BrickTexture;
				Params->BrickVoxelBitMask = BrickVoxelBitMask;
				Params->RWTempBrickFacesOut = GraphBuilder.CreateUAV(TempFacesB);
				Params->NumDispatchBricks = NumBricks;
				Params->HasTempSolidMask = bUseTempSolidMask ? 1u : 0u;
				TShaderMapRef<FBrickFixHolesCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("FixHoles"), CS, Params,
					FIntVector(2, 2, int32(NumBricks * 2u)));
			}

			// Prepare BrickTexture, per-brick PageTableTex & BitMasks (6 UAVs -> ES3.1 safe)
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
				Params->NumDispatchBricks = NumBricks;
				Params->WriteLegacyMasks = WriteLegacyMasks;
				TShaderMapRef<FBrickPrepareCompactCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("PrepareCompact"), CS, Params,
					FIntVector(FMath::DivideAndRoundUp(int32(NumBricks), 64), 1, 1));
			}

			// VisFaceCompact into 8x8 pre-allocated pages + fused 64-bit Leaf VoxelBitMask (Pack 4: 7 UAVs <= 8 ES3.1 limit!)
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickVisFaceCompactCS::FParameters>();
				Params->DispatchBricks = GraphBuilder.CreateSRV(DispatchBuf);
				Params->TempBrickFaces = GraphBuilder.CreateSRV(TempFacesB);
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
				TShaderMapRef<FBrickVisFaceCompactCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("VisFaceCompact"), CS, Params,
					FIntVector(2, 2, int32(NumBricks * 2u)));
			}

			// Pack 6 P0-3: Enqueue non-blocking GPU readback of PageCursorBuf to reclaim unused tail VisFace pages!
			if (ViewWorld && CVarBrickGIReclaimVisFacePages.GetValueOnRenderThread() != 0 &&
				Mut->BricksToVoxelizeMeta.Num() == int32(NumBricks))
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
						AddEnqueueCopyPass(GraphBuilder, Slot.Readback.Get(), PageCursorBuf, NumBricks * sizeof(uint32));
						break;
					}
				}
			}

			// Legacy BrickBitMask builder ONLY when HDDAOpt=0 (production HDDAOpt=1 already fused BrickVoxelBitMask into VisFaceCompact!)
			if (bNeedLegacyHDDA)
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickBuildBitMasksCS::FParameters>();
				Params->DispatchBricks = GraphBuilder.CreateSRV(DispatchBuf);
				Params->TempBrickFaces = GraphBuilder.CreateSRV(TempFacesB);
				Params->RWBrickBitMask = GraphBuilder.CreateUAV(BrickBitMask);
				Params->RWBrickVoxelBitMask = GraphBuilder.CreateUAV(BrickVoxelBitMask);
				Params->NumDispatchBricks = NumBricks;
				Params->WriteLegacyMasks = WriteLegacyMasks;
				TShaderMapRef<FBrickBuildBitMasksCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BuildBitMasks"), CS, Params,
					FIntVector(2, 2, int32(NumBricks * 2u)));
			}

			NewlyVoxelizedForLighting.Append(Mut->BricksToVoxelize);
		}
	}

	// ========================================================================
	// STAGE 2: LIGHTING INJECTION (Direct Lighting + Multi-Bounce Radiosity)
	// GameThread already gates periodic BricksToLight by EffectiveLightInterval (LightingUpdateInterval * AdaptiveMul)
	// so GT cursors and RT execution stay 100% locked in step (zero skipped bricks); priority relight work and
	// newly voxelized bricks always run immediately.
	// ========================================================================
	const bool bRunPeriodicLighting = bNewUploadThisFrame && !Upload->BricksToLight.IsEmpty();
	if (bNewUploadThisFrame)
	{
		LastProcessedUploadFrame = Upload->FrameIndex;
	}
	if (bRunPeriodicLighting || !NewlyVoxelizedForLighting.IsEmpty())
	{
		TArray<FBrickGIDispatchBrickGPU> CombinedLightBricks;
		if (bRunPeriodicLighting)
		{
			CombinedLightBricks = Upload->BricksToLight;
		}
		for (const FBrickGIDispatchBrickGPU& NewB : NewlyVoxelizedForLighting)
		{
			const bool bAlready = CombinedLightBricks.ContainsByPredicate([&](const FBrickGIDispatchBrickGPU& E)
			{
				return E.BrickCoord == NewB.BrickCoord;
			});
			if (!bAlready)
			{
				CombinedLightBricks.Add(NewB);
			}
		}

		if (!CombinedLightBricks.IsEmpty())
		{
			RDG_EVENT_SCOPE(GraphBuilder, "BrickGI.LightingInjection");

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
			FRDGBufferRef LightsBuf = CreateStructuredBuffer(
				GraphBuilder, TEXT("BrickGI.SceneLights"),
				sizeof(FBrickGILightGPU), SafeLights.Num(),
				SafeLights.GetData(), SafeLights.Num() * sizeof(FBrickGILightGPU));

			// Pack 4: Compact 8-byte FLightingFaceItem (uint2, -50% bandwidth across all 4 lighting passes!)
			FRDGBufferRef LightingFacesBuf = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), MaxLightingFaces), TEXT("BrickGI.LightingFaces"));
			FRDGBufferRef FaceCounterBuf = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), 1), TEXT("BrickGI.LightingFaceCounter"));
			// 2 indirect slots: Slot 0 = 64 faces/group (Direct/Scatter), Slot 1 = 8 faces/group (8-lane/face Radiosity!)
			FRDGBufferRef IndirectArgsBuf = GraphBuilder.CreateBuffer(
				FRDGBufferDesc::CreateIndirectDesc<FRHIDispatchIndirectParameters>(2), TEXT("BrickGI.LightingIndirectArgs"));

			AddClearUAVPass(GraphBuilder, GraphBuilder.CreateUAV(FaceCounterBuf, PF_R32_UINT), 0u);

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
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("CompactLightingFaces"), CS, Params,
					FIntVector(2, 2, int32(NumLightBricks * 2u)));
			}

			// Build indirect dispatch args
			{
				auto* Params = GraphBuilder.AllocParameters<FBrickBuildIndirectArgsCS::FParameters>();
				Params->RWLightingFaceCounter = GraphBuilder.CreateUAV(FaceCounterBuf, PF_R32_UINT);
				Params->RWIndirectDispatchArgs = GraphBuilder.CreateUAV(IndirectArgsBuf, PF_R32_UINT);
				Params->MaxLightingFaces = MaxLightingFaces;
				TShaderMapRef<FBrickBuildIndirectArgsCS> CS(ShaderMap);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BuildIndirectArgs"), CS, Params, FIntVector(1, 1, 1));
			}

			const bool bUseVoxelRTHDDA = (CVarBrickGIHDDAOpt.GetValueOnRenderThread() != 0);
			const bool bEnableRadiosity = (CVarBrickGIRadiosity.GetValueOnRenderThread() != 0);
			const bool bDirectWriteAtlas = !bEnableRadiosity;

			// Pack 4+5: Compact 8B FP16 LightingDirect buffer (omitted completely when Radiosity=0 -> direct write to VisFacesLighting!)
			FRDGBufferRef LightingDirectBuf = bDirectWriteAtlas
				? nullptr
				: GraphBuilder.CreateBuffer(
					FRDGBufferDesc::CreateStructuredDesc(sizeof(FUintVector2), MaxLightingFaces),
					TEXT("BrickGI.LightingDirect"));

			// First Bounce Direct Lighting (HDDA ShadowRay + depth-validated on-screen SceneColor direct rescue)
			{
				const bool bCanSampleSceneDirect = bAllowScreenDirectRescue &&
					SceneColorTarget && SceneColorTarget->HasBeenProduced() &&
					!EnumHasAnyFlags(SceneColorTarget->Desc.Flags, TexCreate_Memoryless) &&
					SceneDepthTex && SceneDepthTex->HasBeenProduced() &&
					!EnumHasAnyFlags(SceneDepthTex->Desc.Flags, TexCreate_Memoryless);
				const FIntPoint DirectViewSize = ViewRect.Size();
				auto* Params = GraphBuilder.AllocParameters<FBrickDirectLightingCS::FParameters>();
				Params->IndirectArgs = IndirectArgsBuf;
				Params->LightingFacesSRV = GraphBuilder.CreateSRV(LightingFacesBuf);
				Params->LightingFaceCounterSRV = GraphBuilder.CreateSRV(FaceCounterBuf, PF_R32_UINT);
				Params->SceneLights = GraphBuilder.CreateSRV(LightsBuf);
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
				Params->MaxLightingFaces = MaxLightingFaces;
				Params->NumLights = uint32(Upload->Lights.Num());
				FBrickDirectLightingCS::FPermutationDomain Perm;
				Perm.Set<FBrickDirectLightingCS::FUseVoxelRTHDDADim>(bUseVoxelRTHDDA);
				Perm.Set<FBrickDirectLightingCS::FDirectWriteAtlasDim>(bDirectWriteAtlas);
				TShaderMapRef<FBrickDirectLightingCS> CS(ShaderMap, Perm);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BrickDirectLighting"), CS, Params, IndirectArgsBuf, 0);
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
					FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BrickRadiosity"), CS, Params, IndirectArgsBuf, sizeof(FRHIDispatchIndirectParameters));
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
					FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BrickRadiosityScatter"), CS, Params, IndirectArgsBuf, 0);
				}
			}
		}
	}

	// ========================================================================
	// STAGE 3: SCREEN PROBE FINAL GATHER + TEMPORAL COMPOSITE
	// ========================================================================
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
	const uint32 DebugView = uint32(FMath::Clamp(CVarBrickGIDebugView.GetValueOnRenderThread(), 0, 6));
	const uint32 ScreenTraceQuality = (CVarBrickGIScreenTraceQuality.GetValueOnRenderThread() != 0) ? 1u : 0u;
	const bool bUseSpecularGI = (CVarBrickGISpecularGI.GetValueOnRenderThread() != 0) && (DebugView == 0u);
	const bool bUseNeuralSpecular = bUseNeuralProbe && bUseSpecularGI && (CVarBrickGINeuralSpecular.GetValueOnRenderThread() != 0);
	const int32 RawNeuralRays = CVarBrickGIProbeRayCount.GetValueOnRenderThread();
	const int32 NeuralRayMode = (RawNeuralRays == 8) ? 2 : ((RawNeuralRays == 32) ? 0 : 1); // 0=32-Ray, 1=16-Ray(default), 2=8-Ray
	const uint32 NeuralProbesPerGroup = (NeuralRayMode == 2) ? 4u : ((NeuralRayMode == 1) ? 2u : 1u);
	const float SpecularIntensity = CVarBrickGISpecularIntensity.GetValueOnRenderThread();
	const float SpecularMaxRoughness = FMath::Clamp(CVarBrickGISpecularMaxRoughness.GetValueOnRenderThread(), 0.05f, 0.99f);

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

	// Per-view isolated temporal history (prevents secondary Editor viewports from wiping main viewport history!)
	const void* ViewKey = InView.State ? static_cast<const void*>(InView.State) : static_cast<const void*>(InView.Family);
	if (GPUPool.ViewHistories.Num() > 8 && !GPUPool.ViewHistories.Contains(ViewKey))
	{
		GPUPool.ReleaseAllHistories();
	}
	FBrickGIViewHistory& ViewHist = GPUPool.ViewHistories.FindOrAdd(ViewKey);

	const FVector CurCamOrigin  = ViewInfo.ViewMatrices.GetViewOrigin();
	const FVector CurCamForward = ViewInfo.GetViewDirection();
	const bool bCameraCutOrTeleport = ViewInfo.bCameraCut ||
		(ViewHist.bHasValidHistory &&
		 (FVector::DistSquared(CurCamOrigin, ViewHist.PrevCameraOrigin) > FMath::Square(300.0) ||
		  FVector::DotProduct(CurCamForward, ViewHist.PrevCameraForward) < 0.25));

	const bool bHistoryMatches = ViewHist.bHasValidHistory &&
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
	const bool bNeedLegacySpecHistory = bUseSpecularGI && !bUseNeuralSpecular;
	const bool bSpecHistoryValid     = bNeedLegacySpecHistory && bHistoryMatches && ViewHist.bLastSpecularGI && ViewHist.PrevSpecularHistory.IsValid();
	FRDGTextureRef PrevSpecular      = !bNeedLegacySpecHistory ? nullptr : (bSpecHistoryValid ? GraphBuilder.RegisterExternalTexture(ViewHist.PrevSpecularHistory) : GraphBuilder.CreateTexture(HistoryColorDesc, TEXT("BrickGI.DummyPrevSpec")));

	if (bNeedLegacySpecHistory && !bSpecHistoryValid)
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
		// ====================================================================
		// Spec 012: Probe-Space Micro-KPCN Denoiser & Neural Directional Latent Probes
		//   1. GenerateAndReprojectNeuralProbesCS (7 UAVs)
		//   1. GenerateAndReprojectNeuralProbesCS (Telescoping IndirectArgs + Counter: 0 Clear, 0 Setup!)
		//   2. TraceNeuralScreenProbesCS (32-lane SIMD: 1x32 / 2x16 / 4x8 + Model A Temporal Gate)
		//   3. NeuralKPCNFilterAndMipmapCS (10x10 LDS + Model B Dual-Kernel KPCN + Probe-Space Model C Diffuse + 2x2 Mip + Reset)
		//   4. IntegrateNeuralScreenProbesCS (3x3 LDS Fast Diffuse + On-Demand Zero-RT Model C Specular)
		// ====================================================================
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
			FGenerateAndReprojectNeuralProbesCS::FPermutationDomain Perm;
			Perm.Set<FGenerateAndReprojectNeuralProbesCS::FNormalDecodeModeDim>(FMath::Clamp<int32>(int32(NormalDecodeMode), 0, 2));
			TShaderMapRef<FGenerateAndReprojectNeuralProbesCS> CS(ShaderMap, Perm);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("GenerateAndReprojectNeuralProbes"), CS, Params,
				FIntVector(FMath::DivideAndRoundUp(ProbeGridSize.X, 8), FMath::DivideAndRoundUp(ProbeGridSize.Y, 8), 1));
		}

		// 3C: Trace Neural Screen Probes (32-lane SIMD packed + 17D SH9/SH4 projection + Model A Temporal Gate MLP)
		{
			auto* Params = GraphBuilder.AllocParameters<FTraceNeuralScreenProbesCS::FParameters>();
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
			Params->SkyAmbientColor = SkyCol;
			Params->SkyIntensity = SkyIntensity;
			Params->View = ViewInfo.ViewUniformBuffer;
			SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, Params->SkyLightCubemap, Params->SkyLightCubemapSampler, Params->SkyLightCubemapMip, Params->SkyLightCubemapValid);
			Params->FrameIndex = ViewFrameIdx;
			Params->QuarterRate = QuarterRate;
			FTraceNeuralScreenProbesCS::FPermutationDomain Perm;
			Perm.Set<FTraceNeuralScreenProbesCS::FRayModeDim>(NeuralRayMode);
			TShaderMapRef<FTraceNeuralScreenProbesCS> CS(ShaderMap, Perm);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("TraceNeuralScreenProbes"), CS, Params, PersistentTraceIndirectArgs, 0);
		}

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
			Params->InvProbeRayCount = float(NeuralProbesPerGroup) / 32.0f;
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
			const float  RawMirrorMaxR    = FMath::Clamp(CVarBrickGINeuralMirrorMaxRoughness.GetValueOnRenderThread(), 0.0f, SpecularMaxRoughness);
			const float  NeuralMirrorMaxR = bUseNeuralSpecular ? RawMirrorMaxR : 0.0f;
			FRDGBufferRef MirrorTileListBuf = bUseNeuralSpecular
				? GraphBuilder.CreateBuffer(FRDGBufferDesc::CreateBufferDesc(sizeof(uint32), MaxMirrorTiles), TEXT("BrickGI.NeuralMirrorTileList"))
				: nullptr;

			{
				auto* Params = GraphBuilder.AllocParameters<FIntegrateNeuralScreenProbesCS::FParameters>();
				Params->SceneDepthTex = SceneDepthTex;
				Params->GBufferATex = SafeGBufferA;
				Params->GBufferBTex = bUseNeuralSpecular ? SafeGBufferB : nullptr;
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
				Params->SkyAmbientColor = SkyCol;
				Params->SkyIntensity = SkyIntensity;
				Params->View = ViewInfo.ViewUniformBuffer;
				SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, Params->SkyLightCubemap, Params->SkyLightCubemapSampler, Params->SkyLightCubemapMip, Params->SkyLightCubemapValid);
				Params->IndirectIntensity = CVarBrickGIIndirectIntensity.GetValueOnRenderThread();
				Params->TemporalAlpha = CVarBrickGITemporalAlpha.GetValueOnRenderThread();
				Params->SpecularMaxRoughness = SpecularMaxRoughness;
				Params->NeuralMirrorMaxRoughness = NeuralMirrorMaxR;
				Params->MaxMirrorTiles = MaxMirrorTiles;
				FIntegrateNeuralScreenProbesCS::FPermutationDomain Perm;
				Perm.Set<FIntegrateNeuralScreenProbesCS::FNormalDecodeModeDim>(FMath::Clamp<int32>(int32(NormalDecodeMode), 0, 2));
				Perm.Set<FIntegrateNeuralScreenProbesCS::FUseSpecularGIDim>(bUseNeuralSpecular);
				TShaderMapRef<FIntegrateNeuralScreenProbesCS> CS(ShaderMap, Perm);
				FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("IntegrateNeuralScreenProbes"), CS, Params,
					FIntVector(MirrorTileCountX, MirrorTileCountY, 1));
			}

			// 3F.5 (Spec 012.5): Compact Indirect Hybrid Mirror Specular — 0 threadgroups (0.000 ms) on matte scenes!
			if (bUseNeuralSpecular && NeuralMirrorMaxR > 0.0f)
			{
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
				Params->BrickGroupBitMask = GraphBuilder.CreateSRV(BrickGroupBitMask);
				Params->BrickTexture = BrickTexture;
				Params->BrickBitMask = BrickBitMask;
				Params->BrickVoxelBitMask = BrickVoxelBitMask;
				Params->BrickOpacityAtlas = BrickOpacityAtlas;
				Params->BrickMappingAtlas = BrickMappingAtlas;
				Params->BrickPageTableTex = BrickPageTableTex;
				Params->BrickVisFacesLighting = VisFacesLighting;
				Params->RWSpecularHistoryOut = GraphBuilder.CreateUAV(SpecularHistoryOut);
				Params->ClipToCamRelWorld = ClipToCamRelWorld;
				Params->WorldToClip = WorldToClip;
				Params->WorldToPrevClip = WorldToPrevClip;
				Params->ViewRectMinSize = ViewRectMinSize;
				Params->PixelToNDCScaleBias = PixelToNDCScaleBias;
				Params->InvDeviceZToWorldZTransform = InvZTransform;
				Params->CameraWorldPosCm = CurCamWorldPosCm;
				Params->ProbeGridSize = ProbeGridSize;
				Params->GIMapSize = GIMapSize;
				Params->HalfResShift = HalfResShift;
				Params->NormalDecodeMode = NormalDecodeMode;
				Params->HasGBufferB = GBufferBTex ? 1u : 0u;
				Params->HasGBufferC = GBufferCTex ? 1u : 0u;
				Params->HasScreenTrace = (ScreenTraceMode == 1u) ? 1u : 0u;
				Params->PreExposure = ViewInfo.PreExposure;
				Params->WorldOriginCm = Upload->WorldOriginCm;
				Params->VoxelSizeCm = Upload->VoxelSizeCm;
				Params->SkyAmbientColor = SkyCol;
				Params->SkyIntensity = SkyIntensity;
				Params->NeuralMirrorMaxRoughness = NeuralMirrorMaxR;
				Params->SpecularSkyScale = SpecularSkyScale;
				Params->View = ViewInfo.ViewUniformBuffer;
				SetBrickGISkyCubemapParameters(GraphBuilder, ViewInfo, Params->SkyLightCubemap, Params->SkyLightCubemapSampler, Params->SkyLightCubemapMip, Params->SkyLightCubemapValid);
				FTraceNeuralMirrorSpecCS::FPermutationDomain Perm;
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
			Params->LinearClampSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
			FIntegrateScreenProbesCS::FPermutationDomain Perm;
			Perm.Set<FIntegrateScreenProbesCS::FUseL1SHDim>(false);
			Perm.Set<FIntegrateScreenProbesCS::FUseOctaDim>(false);
			Perm.Set<FIntegrateScreenProbesCS::FUseOctaStochasticDim>(false);
			Perm.Set<FIntegrateScreenProbesCS::FUseAdaptiveProbesDim>(false);
			Perm.Set<FIntegrateScreenProbesCS::FUseDebugViewDim>(true);
			Perm.Set<FIntegrateScreenProbesCS::FNormalDecodeModeDim>(0);
			TShaderMapRef<FIntegrateScreenProbesCS> CS(ShaderMap, Perm);
			FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("IntegrateNeuralDebugView"), CS, Params,
				FIntVector(FMath::DivideAndRoundUp(GIMapSize.X, 8), FMath::DivideAndRoundUp(GIMapSize.Y, 8), 1));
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
		FIntegrateScreenProbesCS::FPermutationDomain Perm;
		Perm.Set<FIntegrateScreenProbesCS::FUseL1SHDim>(bUseL1SH);
		Perm.Set<FIntegrateScreenProbesCS::FUseOctaDim>(bUseOcta);
		Perm.Set<FIntegrateScreenProbesCS::FUseOctaStochasticDim>(bUseOctaStochastic);
		Perm.Set<FIntegrateScreenProbesCS::FUseAdaptiveProbesDim>(bUseAdaptiveProbes);
		Perm.Set<FIntegrateScreenProbesCS::FUseDebugViewDim>(bIntegrateDebugView);
		Perm.Set<FIntegrateScreenProbesCS::FNormalDecodeModeDim>(bIntegrateDebugView ? 0 : FMath::Clamp<int32>(int32(NormalDecodeMode), 0, 2));
		Params->LinearClampSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
		TShaderMapRef<FIntegrateScreenProbesCS> CS(ShaderMap, Perm);
		FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("IntegrateAndDenoiseScreenProbes"), CS, Params,
			FIntVector(FMath::DivideAndRoundUp(GIMapSize.X, 8), FMath::DivideAndRoundUp(GIMapSize.Y, 8), 1));
	}
	} // end legacy (!bUseNeuralProbe)

	// 3F.5 (Spec 011, on-demand r.BrickGI.SpecularGI=1): Half-Res Dynamic Glossy Specular GI
	// Skipped completely when Spec 012 NeuralSpecular decodes Specular GI directly from 3x3 LDS Neural Probes!
	if (bUseSpecularGI && !bUseNeuralSpecular)
	{
		auto* Params = GraphBuilder.AllocParameters<FTraceBrickGISpecularCS::FParameters>();
		Params->SceneColorTex = ScreenTraceColorTex;
		Params->SceneDepthTex = SceneDepthTex;
		Params->GBufferATex = SafeGBufferA;
		Params->GBufferBTex = SafeGBufferB;
		Params->GBufferCTex = SafeGBufferC;
		Params->PrevIndirectHistoryTex = PrevIndirect;
		Params->PrevSpecularHistoryTex = PrevSpecular;
		Params->PrevIndirectHistoryDepthTex = PrevIndirectDepth;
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
		Params->HalfResShift = HalfResShift;
		Params->NormalDecodeMode = NormalDecodeMode;
		Params->HasGBufferB = GBufferBTex ? 1u : 0u;
		Params->HasGBufferC = GBufferCTex ? 1u : 0u;
		Params->HasScreenTrace = ScreenTraceMode;
		Params->ScreenTraceQuality = ScreenTraceQuality;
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

	// Queue per-view history extractions for next frame (skip ProbeIrradiance during DebugView 6 heatmap so debug colors never pollute GI history!)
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
	if (bNeedLegacySpecHistory)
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
	ViewHist.bLastSpecularGI = bNeedLegacySpecHistory;
	ViewHist.PrevWorldToClip = WorldToClipD;
	ViewHist.PrevCameraOrigin = CurCamOrigin;
	ViewHist.PrevCameraForward = CurCamForward;
	ViewHist.bHasValidHistory = true;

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
	OutComp.NormalDecodeMode = NormalDecodeMode;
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
	return OutComp;
}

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

	// 3G. Composite into SceneColorTarget via Pixel Shader (hardware additive blend when DebugView==0 -> zero SceneColorCopy!)
	const bool bUseAdditiveBlend = (Data.DebugView == 0u);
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

	const bool bUseDebugView = (Data.DebugView != 0u);
	const bool bUseSpecular = Data.bUseSpecularGI && !bUseDebugView;
	const FVector2f InvGIMapSize(1.0f / float(FMath::Max(Data.GIMapSize.X, 1)), 1.0f / float(FMath::Max(Data.GIMapSize.Y, 1)));

	auto* Params = GraphBuilder.AllocParameters<FBrickGICompositePS::FParameters>();
	Params->SceneColorTex = bUseDebugView ? SceneColorSrc : nullptr;
	Params->SceneDepthTex = Data.SceneDepthTex;
	Params->GBufferATex = bUseSpecular ? Data.SafeGBufferA : nullptr;
	Params->GBufferBTex = Data.SafeGBufferB;
	Params->GBufferCTex = Data.SafeGBufferC;
	Params->SpecularHistoryTex = bUseSpecular ? Data.SpecularHistoryOut : nullptr;
	Params->ProbeRadianceAtlasTex = bUseDebugView ? Data.ProbeRadianceAtlas : nullptr;
	Params->PrevIndirectHistoryTex = Data.IndirectHistoryOut;
	Params->PrevIndirectHistoryDepthTex = Data.IndirectHistoryDepthOut;
	Params->LinearClampSampler = TStaticSamplerState<SF_Bilinear, AM_Clamp, AM_Clamp, AM_Clamp>::GetRHI();
	Params->ClipToWorld = Data.ClipToWorld;
	Params->ClipToCamRelWorld = Data.ClipToCamRelWorld;
	Params->ViewRectMinSize = Data.ViewRectMinSize;
	Params->PixelToNDCScaleBias = Data.PixelToNDCScaleBias;
	Params->InvDeviceZToWorldZTransform = Data.InvZTransform;
	Params->CameraWorldPosCm = Data.CameraWorldPosCm;
	Params->ProbeGridSize = Data.ProbeGridSize;
	Params->GIMapSize = Data.GIMapSize;
	Params->InvGIMapSize = InvGIMapSize;
	Params->NormalDecodeMode = Data.NormalDecodeMode;
	Params->HasGBufferB = Data.HasGBufferB;
	Params->HasGBufferC = Data.HasGBufferC;
	Params->DebugViewMode = Data.DebugView;
	Params->PreExposure = Data.PreExposure;
	Params->PreExposureOverPi = Data.PreExposure * (1.0f / UE_PI);
	Params->SpecularIntensity = Data.SpecularIntensity;
	Params->SpecularMaxRoughness = Data.SpecularMaxRoughness;

	// Hardware Early-Z SkyCull: enabled both in merged LightingAndFog (TileComposite=1) and standalone (TileComposite=0)
	// by binding SceneDepth as read-only DepthStencil. VS emits Z=1e-6; CF_DepthFarther culls sky pixels before PS.
	bool bSkyCull = false;
	if (OverrideRenderTargets)
	{
		Params->RenderTargets = *OverrideRenderTargets;
		bSkyCull = bUseAdditiveBlend &&
			OverrideRenderTargets->DepthStencil.GetTexture() != nullptr &&
			OverrideRenderTargets->DepthStencil.GetDepthStencilAccess().IsUsingDepth() &&
			CVarBrickGICompositeSkyCull.GetValueOnRenderThread() != 0;
	}
	else
	{
		Params->RenderTargets[0] = FRenderTargetBinding(SceneColorTarget, ERenderTargetLoadAction::ELoad);
		const bool bCanStandaloneSkyCull = bUseAdditiveBlend &&
			CVarBrickGICompositeSkyCull.GetValueOnRenderThread() != 0 &&
			Data.SceneDepthTex != nullptr &&
			EnumHasAnyFlags(Data.SceneDepthTex->Desc.Flags, TexCreate_DepthStencilTargetable) &&
			Data.SceneDepthTex->Desc.Extent == SceneColorTarget->Desc.Extent;
		if (bCanStandaloneSkyCull)
		{
			Params->RenderTargets.DepthStencil = FDepthStencilBinding(
				Data.SceneDepthTex,
				ERenderTargetLoadAction::ELoad,
				ERenderTargetLoadAction::ENoAction,
				FExclusiveDepthStencil::DepthRead_StencilNop);
			bSkyCull = true;
		}
	}

	TShaderMapRef<FBrickGICompositeVS> VS(ShaderMap);
	FBrickGICompositePS::FPermutationDomain CompPerm;
	CompPerm.Set<FBrickGICompositePS::FUseHalfResDim>(Data.bUseHalfRes);
	CompPerm.Set<FBrickGICompositePS::FUseFastPathDim>(Data.bUseHalfRes && (CVarBrickGICompositeFastPath.GetValueOnRenderThread() != 0));
	CompPerm.Set<FBrickGICompositePS::FUseSpecularGIDim>(bUseSpecular);
	CompPerm.Set<FBrickGICompositePS::FUseDebugViewDim>(bUseDebugView);
	TShaderMapRef<FBrickGICompositePS> PS(ShaderMap, CompPerm);

	const FIntRect ViewRect = Data.ViewRect;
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
