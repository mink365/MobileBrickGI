#pragma once

#include "CoreMinimal.h"
#include "SceneViewExtension.h"
#include "RenderGraphResources.h"
#include "RHIGPUReadback.h"
#include "BrickGITypes.h"

class UWorld;
class FViewInfo;
struct FSceneTextures;
struct FRenderTargetBindingSlots;

struct FBrickGIViewHistory
{
	FIntPoint LastViewSize = FIntPoint::ZeroValue;
	FIntPoint LastGIMapSize = FIntPoint::ZeroValue;
	FIntPoint LastProbeGridSize = FIntPoint::ZeroValue;
	FIntPoint LastAtlasGridSize = FIntPoint::ZeroValue;
	FMatrix PrevWorldToClip = FMatrix::Identity;
	FVector PrevCameraOrigin = FVector::ZeroVector;
	FVector PrevCameraForward = FVector::ForwardVector;
	uint32 RenderFrameCounter = 0;
	bool bHasValidHistory = false;
	bool bLastL1SH = false;
	bool bLastOcta = false;
	bool bLastNeuralProbe = false;
	bool bLastAdaptiveProbes = false;
	bool bLastSpecularGI = false;

	TRefCountPtr<IPooledRenderTarget> PrevProbeGeo;
	TRefCountPtr<IPooledRenderTarget> PrevProbeIrradiance;
	TRefCountPtr<IPooledRenderTarget> PrevProbeSH_Y;
	TRefCountPtr<IPooledRenderTarget> PrevProbeSH_Chroma;
	TRefCountPtr<IPooledRenderTarget> PrevProbeLatent;
	TRefCountPtr<IPooledRenderTarget> PrevProbeLatentAux;
	TRefCountPtr<IPooledRenderTarget> PrevOcta;
	TRefCountPtr<IPooledRenderTarget> PrevIndirectHistory;
	TRefCountPtr<IPooledRenderTarget> PrevIndirectHistoryDepth;
	TRefCountPtr<IPooledRenderTarget> PrevSpecularHistory;
	TRefCountPtr<IPooledRenderTarget> PrevSceneColor;

	void Release()
	{
		PrevProbeGeo.SafeRelease();
		PrevProbeIrradiance.SafeRelease();
		PrevProbeSH_Y.SafeRelease();
		PrevProbeSH_Chroma.SafeRelease();
		PrevProbeLatent.SafeRelease();
		PrevProbeLatentAux.SafeRelease();
		PrevOcta.SafeRelease();
		PrevIndirectHistory.SafeRelease();
		PrevIndirectHistoryDepth.SafeRelease();
		PrevSpecularHistory.SafeRelease();
		PrevSceneColor.SafeRelease();
		bHasValidHistory = false;
	}
};

/**
 * Persistent GPU texture pool for Mobile BrickGI (exact 9 core textures = ~28 MB)
 * plus per-view isolated temporal screen-probe & history buffers.
 */
struct FBrickGIGPUPool
{
	// 9 Core BrickGI Textures/Buffers (SIGGRAPH 2024 p.32 + Pack 3 optimizations)
	TRefCountPtr<FRDGPooledBuffer>    BrickGroupBitMask;        // 64 KB ByteAddressBuffer (32x32x8 x uint64 -> single Load2!)
	TRefCountPtr<IPooledRenderTarget> BrickTexture;             // 128x128x32 R16_UINT       (1 MB)
	TRefCountPtr<IPooledRenderTarget> BrickBitMask;             // 64x128    R32_UINT        (32 KB, legacy A/B)
	TRefCountPtr<IPooledRenderTarget> BrickVoxelBitMask;        // 512x64    R32G32_UINT     (256 KB - VoxelRT 4x4x4 leaf masks)
	TRefCountPtr<IPooledRenderTarget> BrickOpacityAtlas;        // 512x512x8 R8              (2 MB - legacy baseline A/B)
	TRefCountPtr<IPooledRenderTarget> BrickMappingAtlas;        // 512x512x8 R16_UINT        (4 MB - Spec 010!)
	TRefCountPtr<IPooledRenderTarget> BrickPageTableTex;        // 2048x64   R16_UINT        (256 KB, 32 pages/brick)
	TRefCountPtr<IPooledRenderTarget> BrickVisFacesAlbedo;      // 1024x1024 R32_UINT        (4 MB, sqrt-R5G6B5 + EmisRGBE16)
	TRefCountPtr<IPooledRenderTarget> BrickVisFacesNormal;      // 1024x1024 R16_UINT        (2 MB, Oct8-8 -> saves -2.000 MB!)
	TRefCountPtr<IPooledRenderTarget> BrickVisFacesLighting;    // 1024x1024 FloatR11G11B10  (4 MB)
	TRefCountPtr<FRDGPooledBuffer>    ZeroUintBuffer;           // 4-byte persistent zero SRV (avoids per-frame clear pass)
	TRefCountPtr<FRDGPooledBuffer>    PersistentTraceIndirectArgs; // Pack 5: 12B persistent DispatchIndirect args (0 Clear, 0 SetupPass!)
	TRefCountPtr<FRDGPooledBuffer>    PersistentNeuralTraceCounter; // Spec 012 Fast-Path: 4B persistent active probe counter (0 Clear, 0 SetupPass for 32/16/8-Ray!)

	// Per-view isolated temporal history (prevents Editor thumbnails / secondary views from wiping main viewport history!)
	TMap<const void*, FBrickGIViewHistory> ViewHistories;
	FIntPoint LastViewSize = FIntPoint::ZeroValue;
	FIntPoint LastProbeGridSize = FIntPoint::ZeroValue;

	FBrickGIMemoryStats MemoryStats;
	bool bInitialized = false;
	bool bHasLegacyHDDA = false;
	int32 LastPoolPreset = 0;

	void ReleaseAllHistories()
	{
		for (auto& Pair : ViewHistories)
		{
			Pair.Value.Release();
		}
		ViewHistories.Empty();
	}

	void ReleaseAll()
	{
		BrickGroupBitMask.SafeRelease();
		BrickTexture.SafeRelease();
		BrickBitMask.SafeRelease();
		BrickVoxelBitMask.SafeRelease();
		BrickOpacityAtlas.SafeRelease();
		BrickMappingAtlas.SafeRelease();
		BrickPageTableTex.SafeRelease();
		BrickVisFacesAlbedo.SafeRelease();
		BrickVisFacesNormal.SafeRelease();
		BrickVisFacesLighting.SafeRelease();
		ZeroUintBuffer.SafeRelease();
		PersistentTraceIndirectArgs.SafeRelease();
		PersistentNeuralTraceCounter.SafeRelease();
		ReleaseAllHistories();
		bInitialized = false;
		bHasLegacyHDDA = false;
		LastPoolPreset = 0;
	}
};

class FBrickGIViewExtension : public FSceneViewExtensionBase
{
public:
	FBrickGIViewExtension(const FAutoRegister& AutoReg);
	virtual ~FBrickGIViewExtension();

	void SubmitWorldUpload(const UWorld* World, const TSharedPtr<FBrickGIFrameUpload>& Upload);
	void UnregisterWorldUpload(const UWorld* World);
	void ConsumeHwVoxRetryBricks(const UWorld* World, TArray<FIntVector3>& OutGlobalBricks);
	void ConsumeCompletedPageReclaims(const UWorld* World, TArray<FBrickPageReclaimResult>& OutResults);
	void DumpStatsToLog() const;

	// ISceneViewExtension interface
	virtual void SetupViewFamily(FSceneViewFamily& InViewFamily) override {}
	virtual void SetupView(FSceneViewFamily& InViewFamily, FSceneView& InView) override {}
	virtual void BeginRenderViewFamily(FSceneViewFamily& InViewFamily) override {}

	// Dual shading path hooks: Desktop Deferred (SM5/SM6) AND Mobile Deferred/Forward (ES3_1/Vulkan/Metal)
	virtual void PrePostProcessPass_RenderThread(
		FRDGBuilder& GraphBuilder,
		const FSceneView& InView,
		const FPostProcessingInputs& Inputs) override;

	virtual void PrePostProcessPassMobile_RenderThread(
		FRDGBuilder& GraphBuilder,
		const FSceneView& InView,
		const FMobilePostProcessingInputs& Inputs) override;

	virtual bool IsActiveThisFrame_Internal(const FSceneViewExtensionContext& Context) const override;

private:
	struct FPendingCompositeData
	{
		const FRDGBuilder* GraphBuilderPtr = nullptr;
		FRDGTextureRef ExpectedSceneColor = nullptr;
		FRDGTextureRef SceneDepthTex = nullptr;
		FRDGTextureRef SafeGBufferA = nullptr;
		FRDGTextureRef SafeGBufferB = nullptr;
		FRDGTextureRef SafeGBufferC = nullptr;
		FRDGTextureRef SpecularHistoryOut = nullptr;
		FRDGTextureRef ProbeRadianceAtlas = nullptr;
		FRDGTextureRef IndirectHistoryOut = nullptr;
		FRDGTextureRef IndirectHistoryDepthOut = nullptr;
		FRDGTextureRef OctaFiltered = nullptr;
		FRDGTextureRef ProbeSHFiltered_Y = nullptr;
		FRDGTextureRef ProbeSHFiltered_Chroma = nullptr;
		FMatrix44f ClipToWorld = FMatrix44f::Identity;
		FMatrix44f ClipToCamRelWorld = FMatrix44f::Identity;
		FVector4f ViewRectMinSize = FVector4f::Zero();
		FVector4f PixelToNDCScaleBias = FVector4f::Zero();
		FVector4f InvZTransform = FVector4f::Zero();
		FVector3f CameraWorldPosCm = FVector3f::ZeroVector;
		FIntRect ViewRect;
		FIntPoint ProbeGridSize = FIntPoint::ZeroValue;
		FIntPoint ProbeAtlasGridSize = FIntPoint::ZeroValue;
		FIntPoint GIMapSize = FIntPoint::ZeroValue;
		uint32 NormalDecodeMode = 0;
		uint32 HasGBufferB = 0;
		uint32 HasGBufferC = 0;
		uint32 DebugView = 0;
		float PreExposure = 1.0f;
		float SpecularIntensity = 1.0f;
		float SpecularMaxRoughness = 0.75f;
		bool bUseHalfRes = false;
		bool bUseL1SH = false;
		bool bUseOcta = false;
		bool bUseSpecularGI = false;
		bool bValid = false;
	};

	void HandleMobilePreLightingCompute(FRDGBuilder& GraphBuilder, const FViewInfo& View, const FSceneTextures& SceneTextures);
	void HandleMobileInLightingComposite(FRDGBuilder& GraphBuilder, const FViewInfo& View, const FSceneTextures& SceneTextures, const FRenderTargetBindingSlots& LightingRenderTargets);

	FPendingCompositeData ExecuteBrickGI_ComputeOnly(
		FRDGBuilder& GraphBuilder,
		const FSceneView& InView,
		FRDGTextureRef SceneColorTarget,
		FRDGTextureRef SceneDepthTex,
		FRDGTextureRef GBufferATex,
		FRDGTextureRef GBufferBTex,
		FRDGTextureRef GBufferCTex,
		uint32 NormalDecodeMode,
		bool bAllowScreenDirectRescue = true);

	void AddBrickGICompositePass(
		FRDGBuilder& GraphBuilder,
		const FViewInfo& ViewInfo,
		FRDGTextureRef SceneColorTarget,
		const FPendingCompositeData& Data,
		const FRenderTargetBindingSlots* OverrideRenderTargets);

	void ExecuteBrickGI_RenderThread(
		FRDGBuilder& GraphBuilder,
		const FSceneView& InView,
		FRDGTextureRef SceneColorTarget,
		FRDGTextureRef SceneDepthTex,
		FRDGTextureRef GBufferATex,
		FRDGTextureRef GBufferBTex,
		FRDGTextureRef GBufferCTex,
		uint32 NormalDecodeMode);

	struct FPoolRDGTextures
	{
		FRDGBufferRef  BrickGroupBitMask = nullptr;
		FRDGTextureRef BrickTexture = nullptr;
		FRDGTextureRef BrickBitMask = nullptr;
		FRDGTextureRef BrickVoxelBitMask = nullptr;
		FRDGTextureRef BrickOpacityAtlas = nullptr;
		FRDGTextureRef BrickMappingAtlas = nullptr;
		FRDGTextureRef BrickPageTableTex = nullptr;
		FRDGTextureRef VisFacesAlbedo = nullptr;
		FRDGTextureRef VisFacesNormal = nullptr;
		FRDGTextureRef VisFacesLighting = nullptr;
		FRDGBufferRef  ZeroUintBuffer = nullptr;
		FRDGBufferRef  PersistentTraceIndirectArgs = nullptr;
		FRDGBufferRef  PersistentNeuralTraceCounter = nullptr;
	};

	FPoolRDGTextures AcquirePoolTextures(FRDGBuilder& GraphBuilder, bool bForceClear, bool bNeedLegacyHDDA, int32 PoolPreset);

	struct FPageCursorReadbackSlot
	{
		TUniquePtr<FRHIGPUBufferReadback> Readback;
		TArray<FBrickPageReclaimMeta> Meta;
		const UWorld* World = nullptr;
		bool bInFlight = false;
	};
	static constexpr int32 NumPageReadbackSlots = 4;
	FPageCursorReadbackSlot PageCursorReadbacks[NumPageReadbackSlots];
	void PollPageCursorReadbacks();

	mutable FCriticalSection DataLock;
	TMap<const UWorld*, TSharedPtr<FBrickGIFrameUpload>> WorldUploads;
	TMap<const UWorld*, TArray<TSharedPtr<FBrickGIFrameUpload>>> PendingWorldMutations;
	TMap<const UWorld*, TArray<FIntVector3>> PendingHwVoxRetryBricks;
	TMap<const UWorld*, TArray<FBrickPageReclaimResult>> PendingPageReclaims;
	TSharedPtr<FBrickGIFrameUpload> ActiveUpload;
	const UWorld* LastPoolWorld = nullptr;
	uint64 LastProcessedUploadFrame = 0;
	// Uploads elapsed since the last LightingInjection dispatch (drives r.BrickGI.AdaptiveLightingInterval).
	int32 FramesSinceLightingInjection = 0;

	FBrickGIGPUPool GPUPool;
	FAutoConsoleCommand DumpStatsCmd;
	TMap<const FSceneView*, FPendingCompositeData> PendingTileComposites;
	TMap<const FSceneView*, const FRDGBuilder*> CompositedInLightingViews;
};
