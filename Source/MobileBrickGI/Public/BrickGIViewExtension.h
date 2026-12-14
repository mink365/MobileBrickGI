#pragma once

#include "CoreMinimal.h"
#include "SceneViewExtension.h"
#include "RenderGraphResources.h"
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
	FMatrix44f PrevWorldToClip = FMatrix44f::Identity;
	uint32 RenderFrameCounter = 0;
	bool bHasValidHistory = false;
	bool bLastL1SH = false;
	bool bLastOcta = false;
	bool bLastAdaptiveProbes = false;

	TRefCountPtr<IPooledRenderTarget> PrevProbeWorldPosDepth;
	TRefCountPtr<IPooledRenderTarget> PrevProbeNormalState;
	TRefCountPtr<IPooledRenderTarget> PrevProbeIrradiance;
	TRefCountPtr<IPooledRenderTarget> PrevProbeSH_R;
	TRefCountPtr<IPooledRenderTarget> PrevProbeSH_G;
	TRefCountPtr<IPooledRenderTarget> PrevProbeSH_B;
	TRefCountPtr<IPooledRenderTarget> PrevOcta;
	TRefCountPtr<IPooledRenderTarget> PrevIndirectHistory;
	TRefCountPtr<IPooledRenderTarget> PrevIndirectHistoryDepth;

	void Release()
	{
		PrevProbeWorldPosDepth.SafeRelease();
		PrevProbeNormalState.SafeRelease();
		PrevProbeIrradiance.SafeRelease();
		PrevProbeSH_R.SafeRelease();
		PrevProbeSH_G.SafeRelease();
		PrevProbeSH_B.SafeRelease();
		PrevOcta.SafeRelease();
		PrevIndirectHistory.SafeRelease();
		PrevIndirectHistoryDepth.SafeRelease();
		bHasValidHistory = false;
	}
};

/**
 * Persistent GPU texture pool for Mobile BrickGI (exact 9 core textures = ~28 MB)
 * plus per-view isolated temporal screen-probe & history buffers.
 */
struct FBrickGIGPUPool
{
	// 9 Core BrickGI Textures (SIGGRAPH 2024 p.32)
	TRefCountPtr<IPooledRenderTarget> BrickGroupBitMask;        // 32x64x8   R32_UINT        (64 KB)
	TRefCountPtr<IPooledRenderTarget> BrickTexture;             // 128x128x32 R16G16_UINT    (2 MB)
	TRefCountPtr<IPooledRenderTarget> BrickBitMask;             // 64x128    R32_UINT        (32 KB)
	TRefCountPtr<IPooledRenderTarget> BrickVoxelBitMask;        // 512x128   R32_UINT        (256 KB - VoxelRT 4x4x4 leaf masks)
	TRefCountPtr<IPooledRenderTarget> BrickOpacityAtlas;        // 512x512x8 R8              (2 MB - legacy baseline A/B)
	TRefCountPtr<IPooledRenderTarget> BrickMappingAtlas;        // 512x512x8 R32_UINT        (8 MB)
	TRefCountPtr<IPooledRenderTarget> BrickVisFacesAlbedo;      // 1024x1024 R32_UINT        (4 MB)
	TRefCountPtr<IPooledRenderTarget> BrickVisFacesNormal;      // 1024x1024 R32_UINT        (4 MB)
	TRefCountPtr<IPooledRenderTarget> BrickVisFacesLighting;    // 1024x1024 FloatR11G11B10  (4 MB)
	TRefCountPtr<IPooledRenderTarget> BrickVisFacesEmissive;    // 1024x1024 FloatR11G11B10  (4 MB)
	TRefCountPtr<FRDGPooledBuffer>    ZeroUintBuffer;           // 4-byte persistent zero SRV (avoids per-frame clear pass)

	// Per-view isolated temporal history (prevents Editor thumbnails / secondary views from wiping main viewport history!)
	TMap<const void*, FBrickGIViewHistory> ViewHistories;
	FIntPoint LastViewSize = FIntPoint::ZeroValue;
	FIntPoint LastProbeGridSize = FIntPoint::ZeroValue;

	FBrickGIMemoryStats MemoryStats;
	bool bInitialized = false;
	bool bHasLegacyHDDA = false;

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
		BrickVisFacesAlbedo.SafeRelease();
		BrickVisFacesNormal.SafeRelease();
		BrickVisFacesLighting.SafeRelease();
		BrickVisFacesEmissive.SafeRelease();
		ZeroUintBuffer.SafeRelease();
		ReleaseAllHistories();
		bInitialized = false;
		bHasLegacyHDDA = false;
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
		FRDGTextureRef SafeGBufferC = nullptr;
		FRDGTextureRef ProbeRadianceAtlas = nullptr;
		FRDGTextureRef IndirectHistoryOut = nullptr;
		FRDGTextureRef IndirectHistoryDepthOut = nullptr;
		FRDGTextureRef ProbeWorldPosDepth = nullptr;
		FRDGTextureRef ProbeNormalState = nullptr;
		FRDGTextureRef OctaFiltered = nullptr;
		FRDGTextureRef ProbeSHFiltered_R = nullptr;
		FRDGTextureRef ProbeSHFiltered_G = nullptr;
		FRDGTextureRef ProbeSHFiltered_B = nullptr;
		FMatrix44f ClipToWorld = FMatrix44f::Identity;
		FVector4f ViewRectMinSize = FVector4f::Zero();
		FVector4f InvZTransform = FVector4f::Zero();
		FIntRect ViewRect;
		FIntPoint ProbeGridSize = FIntPoint::ZeroValue;
		FIntPoint ProbeAtlasGridSize = FIntPoint::ZeroValue;
		FIntPoint GIMapSize = FIntPoint::ZeroValue;
		uint32 NormalDecodeMode = 0;
		uint32 HasGBufferC = 0;
		uint32 DebugView = 0;
		float PreExposure = 1.0f;
		bool bUseHalfRes = false;
		bool bUseL1SH = false;
		bool bUseOcta = false;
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
		FRDGTextureRef GBufferCTex,
		uint32 NormalDecodeMode);

	struct FPoolRDGTextures
	{
		FRDGTextureRef BrickGroupBitMask = nullptr;
		FRDGTextureRef BrickTexture = nullptr;
		FRDGTextureRef BrickBitMask = nullptr;
		FRDGTextureRef BrickVoxelBitMask = nullptr;
		FRDGTextureRef BrickOpacityAtlas = nullptr;
		FRDGTextureRef BrickMappingAtlas = nullptr;
		FRDGTextureRef VisFacesAlbedo = nullptr;
		FRDGTextureRef VisFacesNormal = nullptr;
		FRDGTextureRef VisFacesLighting = nullptr;
		FRDGTextureRef VisFacesEmissive = nullptr;
		FRDGBufferRef  ZeroUintBuffer = nullptr;
	};

	FPoolRDGTextures AcquirePoolTextures(FRDGBuilder& GraphBuilder, bool bForceClear, bool bNeedLegacyHDDA);

	mutable FCriticalSection DataLock;
	TMap<const UWorld*, TSharedPtr<FBrickGIFrameUpload>> WorldUploads;
	TMap<const UWorld*, TArray<TSharedPtr<FBrickGIFrameUpload>>> PendingWorldMutations;
	TMap<const UWorld*, TArray<FIntVector3>> PendingHwVoxRetryBricks;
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
