#pragma once

#include "CoreMinimal.h"
#include "SceneViewExtension.h"
#include "RenderGraphResources.h"
#include "RHIGPUReadback.h"
#include "BrickGITypes.h"

class UWorld;
class FViewInfo;
class FGlobalShaderMap;
struct FSceneTextures;
struct FRenderTargetBindingSlots;

extern TAutoConsoleVariable<int32> CVarBrickGIHitFeedback;
extern TAutoConsoleVariable<int32> CVarBrickGIPack7Stats;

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
	uint32 MirrorFeedbackParityCount[2] = { 0u, 0u };
	uint64 LastExtractedGraphId = 0;
	bool bHasValidHistory = false;
	bool bLastL1SH = false;
	bool bLastOcta = false;
	bool bLastNeuralProbe = false;
	bool bLastAdaptiveProbes = false;
	bool bLastSpecularGI = false;
	bool bHasTranslucencyVolume = false;
	FIntVector3 LastTranslucencyVolumeCell = FIntVector3::ZeroValue;
	float LastTranslucencyVolumeExtentCm = 0.0f;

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
	TRefCountPtr<IPooledRenderTarget> PrevTranslucencyVolume;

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
		PrevTranslucencyVolume.SafeRelease();
		LastExtractedGraphId = 0;
		MirrorFeedbackParityCount[0] = 0u;
		MirrorFeedbackParityCount[1] = 0u;
		bHasValidHistory = false;
		bHasTranslucencyVolume = false;
	}
};

struct FBrickGIPoolRDGTextures
{
	FRDGBufferRef  BrickGroupBitMask = nullptr;
	FRDGTextureRef BrickTexture = nullptr;
	FRDGBufferRef  NearBrickGroupBitMask = nullptr;
	FRDGTextureRef NearBrickTexture = nullptr;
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
	FRDGBufferRef  PersistentLightingFaceCounter = nullptr;
	FRDGBufferRef  PersistentHwVoxelAccum = nullptr;

	void Reset() { *this = FBrickGIPoolRDGTextures{}; }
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
	TRefCountPtr<FRDGPooledBuffer>    NearBrickGroupBitMask;    // Spec 019: 2 KB (8x8x4 x uint64) when CascadeNear=1 (8B dummy when 0)
	TRefCountPtr<IPooledRenderTarget> NearBrickTexture;         // Spec 019: 32 KB (32x32x16 R16_UINT) when CascadeNear=1 (1x1x1 dummy when 0)
	TRefCountPtr<IPooledRenderTarget> BrickBitMask;             // 64x128    R32_UINT        (32 KB, legacy A/B)
	TRefCountPtr<IPooledRenderTarget> BrickVoxelBitMask;        // 512x64    R32G32_UINT     (256 KB - VoxelRT 4x4x4 leaf masks)
	TRefCountPtr<IPooledRenderTarget> BrickOpacityAtlas;        // 512x512x8 R8              (2 MB - legacy baseline A/B)
	TRefCountPtr<IPooledRenderTarget> BrickMappingAtlas;        // 512x512x8 R16_UINT        (4 MB - Spec 010!)
	TRefCountPtr<IPooledRenderTarget> BrickPageTableTex;        // 2048x64   R16_UINT        (256 KB, 32 pages/brick)
	TRefCountPtr<IPooledRenderTarget> BrickVisFacesAlbedo;      // 1024x1024 R32_UINT        (4 MB, sqrt-R5G6B5 + EmisRGBE16)
	TRefCountPtr<IPooledRenderTarget> BrickVisFacesNormal;      // 1024x1024 R16_UINT        (2 MB, Oct8-8 -> saves -2.000 MB!)
	TRefCountPtr<IPooledRenderTarget> BrickVisFacesLighting;    // 1024x1024 FloatR11G11B10  (4 MB)
	TRefCountPtr<FRDGPooledBuffer>    ZeroUintBuffer;           // 4-byte persistent zero SRV (avoids per-frame clear pass)
	TRefCountPtr<FRDGPooledBuffer>    PersistentTraceIndirectArgs; // 3 x 12 B, base trace, mirror, promoted N16 trace
	TRefCountPtr<FRDGPooledBuffer>    PersistentNeuralTraceCounter; // 2 x 4 B, base and promoted probe counts
	TRefCountPtr<FRDGPooledBuffer>    PersistentLightingFaceCounter; // Spec 025 (P0-3B): 2 x 4 B [0]=atomic, [1]=latched count
	TRefCountPtr<FRDGPooledBuffer>    PersistentHwVoxelAccum;       // Spec 025 (P0-3A): self-cleared 32-brick HW voxel accum (0 ClearBuffer!)
	// Spec 027 (Pack 20): Persistent unified 2D terrain height + albedo textures for 1-Dispatch GPU terrain voxelizer
	TRefCountPtr<IPooledRenderTarget> TerrainHeightTex;
	TRefCountPtr<IPooledRenderTarget> TerrainAlbedoTex;
	uint32                            UploadedTerrainVersion = 0u;
	FVector2f                         TerrainWorldMinCm = FVector2f::ZeroVector;
	FVector2f                         TerrainWorldSizeCm = FVector2f::ZeroVector;
	int32                             TerrainDim = 0;

	// Spec 027 (Pack 20-C): Persistent GPU instance buffers per HISM/ISM PrimId (0-copy steady state!)
	struct FCachedHismGpuBuf
	{
		TRefCountPtr<FRDGPooledBuffer> InstanceBuffer;
		uint32 Version = 0u;
		int32  NumInstances = 0;
		uint64 LastUsedFrame = 0u;
	};
	// Heap-stable per-HISM entries so TMap rehash never invalidates queued RDG extraction addresses!
	TMap<uint32, TUniquePtr<FCachedHismGpuBuf>> HismGpuBuffers;

	// Per-view heap-stable temporal history (prevents TMap rehash or mid-graph resets from invalidating queued RDG extraction addresses!)
	TMap<const void*, TSharedPtr<FBrickGIViewHistory>> ViewHistories;
	TArray<TSharedPtr<FBrickGIViewHistory>> RetiredGraphHistories;
	uint64 GraphSequenceId = 0;
	FIntPoint LastViewSize = FIntPoint::ZeroValue;
	FIntPoint LastProbeGridSize = FIntPoint::ZeroValue;

	FBrickGIMemoryStats MemoryStats;
	bool bInitialized = false;
	bool bHasLegacyHDDA = false;
	bool bHasNearCascade = false;
	int32 LastPoolPreset = 0;
	uint32 LastSteadyLightHash = 0u;
	uint32 SteadyLightingFrames = 0u;

	void ReleaseAllHistories(uint64 ActiveGraphId = 0)
	{
		for (auto& Pair : ViewHistories)
		{
			if (Pair.Value.IsValid())
			{
				if (ActiveGraphId != 0 && Pair.Value->LastExtractedGraphId == ActiveGraphId)
				{
					// Defer destruction until next FRDGBuilder so queued extraction targets stay valid through Execute().
					RetiredGraphHistories.Add(Pair.Value);
				}
				else
				{
					Pair.Value->Release();
				}
			}
		}
		ViewHistories.Empty();
	}

	void ReleaseAll()
	{
		BrickGroupBitMask.SafeRelease();
		BrickTexture.SafeRelease();
		NearBrickGroupBitMask.SafeRelease();
		NearBrickTexture.SafeRelease();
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
		PersistentLightingFaceCounter.SafeRelease();
		PersistentHwVoxelAccum.SafeRelease();
		TerrainHeightTex.SafeRelease();
		TerrainAlbedoTex.SafeRelease();
		UploadedTerrainVersion = 0u;
		TerrainDim = 0;
		ReleaseAllHistories(0);
		for (TSharedPtr<FBrickGIViewHistory>& Hist : RetiredGraphHistories)
		{
			if (Hist.IsValid())
			{
				Hist->Release();
			}
		}
		RetiredGraphHistories.Empty();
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
	bool ConsumeHitFeedback(const UWorld* World, FBrickGIHitFeedback& Out);
	void DumpStatsToLog() const;

	MOBILEBRICKGI_API TRefCountPtr<IPooledRenderTarget> GetLatestTranslucencyVolume(FVector3f& OutMinCm, FVector3f& OutInvSizeCm) const;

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
		FRDGTextureRef TranslucencyVolumeOut = nullptr;
		FVector3f TranslucencyVolumeMinCm = FVector3f::ZeroVector;
		FVector3f TranslucencyVolumeInvSizeCm = FVector3f::ZeroVector;
		bool bHasTranslucencyVolume = false;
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
		uint32 HasCompactMobileGBuffer = 0;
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

	FBrickGIPoolRDGTextures AcquirePoolTextures(FRDGBuilder& GraphBuilder, bool bForceClear, bool bNeedLegacyHDDA, int32 PoolPreset, bool bNeedNearCascade);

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

	// Independent rings: diagnostics must never stall or occupy a lighting slot.
	struct FPack7Readback
	{
		TUniquePtr<FRHIGPUBufferReadback> Readback;
		uint32 EnqueueFrame = 0;
		bool bInFlight = false;
		bool Ready() const;
		void Enqueue(FRDGBuilder& GraphBuilder, FRDGBufferRef Source, uint32 Bytes, FName Name);
	};
	struct FHitReadback : FPack7Readback
	{
		const UWorld* World = nullptr;
		uint64 ResetGen = 0;
		uint64 FrameIndex = 0;
		uint32 MaxAllocationGen = 0;
		uint32 Mode = 0;
	};
	struct FNeuralStatsReadback : FPack7Readback
	{
		uint32 Mode = 0;
		uint32 BaseRays = 0;
		uint32 BudgetPercent = 0;
	};
	struct FResponseReadback : FPack7Readback
	{
		uint64 FrameIndex = 0;
		int32 Phase = 0;
	};
	FHitReadback HitReadbacks[4];
	FNeuralStatsReadback NeuralStatsReadbacks[4];
	FResponseReadback ResponseReadbacks[8];
	TMap<const UWorld*, FBrickGIHitFeedback> PendingHits;
	void PollPack7Readbacks();
	void QueuePack7NeuralStats(FRDGBuilder& GraphBuilder, FRDGBufferRef Counter, uint32 Mode, uint32 BaseRays, uint32 BudgetPercent);
	void QueuePack7Response(FRDGBuilder& GraphBuilder, FRDGTextureRef IndirectHistoryOut, uint64 FrameIndex, FGlobalShaderMap* ShaderMap = nullptr);

	mutable FCriticalSection DataLock;
	TMap<const UWorld*, TSharedPtr<FBrickGIFrameUpload>> WorldUploads;
	TMap<const UWorld*, TArray<TSharedPtr<FBrickGIFrameUpload>>> PendingWorldMutations;
	TMap<const UWorld*, TArray<TSharedPtr<FBrickGIFrameUpload>>> PendingWorldLighting;
	TMap<const UWorld*, TArray<FIntVector3>> PendingHwVoxRetryBricks;
	TMap<const UWorld*, TArray<FBrickPageReclaimResult>> PendingPageReclaims;
	TSharedPtr<FBrickGIFrameUpload> ActiveUpload;
	const UWorld* LastPoolWorld = nullptr;
	uint64 LastProcessedUploadFrame = 0;
	uint64 LastFeedbackUploadFrame = MAX_uint64;
	// Uploads elapsed since the last LightingInjection dispatch (drives r.BrickGI.AdaptiveLightingInterval).
	int32 FramesSinceLightingInjection = 0;

	FBrickGIGPUPool GPUPool;
	TRefCountPtr<IPooledRenderTarget> LatestTranslucencyVolume;
	FVector3f LatestTranslucencyVolumeMinCm = FVector3f::ZeroVector;
	FVector3f LatestTranslucencyVolumeInvSizeCm = FVector3f::ZeroVector;
	FAutoConsoleCommand DumpStatsCmd;
	TMap<const FSceneView*, FPendingCompositeData> PendingTileComposites;
	TMap<const FSceneView*, const FRDGBuilder*> CompositedInLightingViews;
};
