#pragma once

#include "CoreMinimal.h"
#include "Subsystems/WorldSubsystem.h"
#include "BrickGITypes.h"
#include "BrickGIAllocator.h"
#include "BrickGISubsystem.generated.h"

class UStaticMesh;
class UStaticMeshComponent;
class USkeletalMeshComponent;
class ULightComponentBase;
class UTexture2D;

struct FBrickGICachedMeshTriangles
{
	struct FLocalTri
	{
		FVector3f V0;
		FVector3f V1;
		FVector3f V2;
		FVector3f MinP;
		FVector3f MaxP;
		int32 MaterialIndex = 0;
	};
	TArray<FLocalTri> Triangles;
	FBox3f LocalBounds = FBox3f(ForceInit);
	static constexpr int32 GridDim = 16;
	bool bHasSpatialGrid = false;
	TArray<TArray<int32>> SpatialCells;
};

struct FBrickGIPrimitiveState
{
	FBox WorldBounds = FBox(ForceInit);
	FTransform WorldTransform = FTransform::Identity;
	FLinearColor CachedAlbedo = FLinearColor(0.5f, 0.5f, 0.5f, 1.0f);
	FLinearColor CachedEmissive = FLinearColor::Black;
	int32 CachedMeshTris = 128;
	bool bSeenThisFrame = false;

	// Spec 020 (Pack 13): Per-instance world-space AABB + 16x16 XY CSR spatial grid for ISM & HISM
	static constexpr int32 SpatialGridDim = 16;
	bool bIsInstanced = false;
	bool bIsHISM = false;
	int32 CachedInstanceCount = 0;
	TArray<FBox3f> InstanceWorldBoxes;
	FVector2f GridMinXY = FVector2f::ZeroVector;
	FVector2f GridInvCellXY = FVector2f::ZeroVector;
	TArray<int32> SpatialCellHeads;   // Size = SpatialGridDim * SpatialGridDim + 1
	TArray<int32> SpatialCellIndices; // Flat instance indices referenced by each XY cell
	// Spec 027 (Pack 20-C): Refcounted persistent GPU instance transforms + AABBs for CS culling + DrawIndexedIndirect
	TSharedPtr<const FBrickGIFrameUpload::FBrickGIHismGpuData> HismGpuData;
};

// Spec 021 (Pack 14): Cached 16x16 terrain height grid per ULandscapeComponent (eliminates runtime physics LineTraces!)
struct FBrickGILandscapeHeightCache
{
	static constexpr int32 GridDim = 16;
	FBox WorldBounds = FBox(ForceInit);
	TArray<float> HeightsZ; // GridDim * GridDim sampled Z (FLT_MAX = unhit)
	bool bHasValidHits = false;
};

/**
 * World subsystem that manages the CPU side of BrickGI:
 * - Tracks static/dynamic UStaticMeshComponents and marks intersecting Bricks dirty
 * - Maintains BricksTable, CandidateBricks, WaitForInjectBricks, and Brick/Page allocators
 * - Handles camera-driven Brick Reprojection when exceeding the MapBox
 * - Publishes immutable FBrickGIFrameUpload snapshots to FBrickGIViewExtension
 */
UCLASS()
class MOBILEBRICKGI_API UBrickGISubsystem : public UTickableWorldSubsystem
{
	GENERATED_BODY()

public:
	virtual void Initialize(FSubsystemCollectionBase& Collection) override;
	virtual void Deinitialize() override;
	virtual bool DoesSupportWorldType(const EWorldType::Type WorldType) const override;
	virtual void Tick(float DeltaTime) override;
	virtual TStatId GetStatId() const override;
	virtual bool IsTickableInEditor() const override { return true; }

	/** Force full re-voxelization of the current world. */
	void ResetBrickScene();

	/** Returns the latest uploaded frame snapshot (thread-safe copy). */
	TSharedPtr<FBrickGIFrameUpload> GetLatestFrameUpload() const;

	/** Helper used by automated benchmark commandlets/scripts. */
	UFUNCTION(BlueprintCallable, Category = "MobileBrickGI")
	void ForceFullSyncUpdate(int32 MaxIterations = 64);

	/** Spec 019 (Pack 12): Mark a world-space bounding box dirty for immediate re-voxelization & priority relight (e.g., animated emissive materials / VFX). */
	UFUNCTION(BlueprintCallable, Category = "MobileBrickGI")
	void MarkEmissiveBoundsDirty(const FBox& WorldBounds);

	/** Spec 019 (Pack 12): Blueprint-friendly sphere wrapper around MarkEmissiveBoundsDirty. */
	UFUNCTION(BlueprintCallable, Category = "MobileBrickGI")
	void MarkWorldSphereDirty(const FVector& Center, float Radius);

	/** Spec 019 (Pack 12): Returns active Cascade 0 (near high-res clipmap) brick count. */
	UFUNCTION(BlueprintCallable, Category = "MobileBrickGI")
	int32 GetActiveCascadeNearBrickCount() const { return NearActiveBrickKeys.Num(); }

	/** Spec 020 (Pack 13): Returns active Cascade 1 (far) brick count and pending voxelization queue depth. */
	UFUNCTION(BlueprintCallable, Category = "MobileBrickGI")
	int32 GetActiveFarBrickCount() const { return ActiveBrickKeys.Num(); }

	UFUNCTION(BlueprintCallable, Category = "MobileBrickGI")
	int32 GetPendingCandidateBrickCount() const { return CandidateBricks.Num(); }

private:
	FVector3f GetCameraWorldPos() const;
	FVector3f GetCameraForward() const;
	float GetBrickCellSizeCm() const;
	FIntVector3 WorldToGlobalBrick(const FVector3f& WorldPosCm) const;
	FBox GetGlobalBrickBounds(const FIntVector3& GlobalBrick) const;
	bool IsGlobalBrickInMapBox(const FIntVector3& GlobalBrick) const;
	FIntVector3 GlobalToLocalBrick(const FIntVector3& GlobalBrick) const;

	void ExtractMaterialColors(UStaticMeshComponent* Comp, int32 MaterialIndex, FLinearColor& OutAlbedo, FLinearColor& OutEmissive, bool& OutTwoSided) const;
	FLinearColor SampleTextureAverageLinearColor(UTexture2D* Tex2D) const;
	const FBrickGICachedMeshTriangles* GetOrCacheMeshTriangles(UStaticMesh* Mesh);
	void GatherWorldTrianglesForBrick(const FIntVector3& GlobalBrick, TArray<FBrickGITriangleGPU>& OutTriangles);
	struct FStressStats
	{
		int32 Tracked = 0;
		int32 Promoted = 0;
		int32 Reused = 0;
		int32 StaleSlots = 0;
	};
	void GatherSceneLights(TArray<FBrickGILightGPU>& OutLights, FLinearColor& OutSkyColor, bool bPreferDirectional, FStressStats* Stats) const;
	void RecycleOutOfRangeBricks(TArray<FBrickGIClearBrickGPU>& OutClears);
	bool EvictFurthestFarBricks(int32 NeededBrickSlots, int32 NeededPageSlots, float NewBrickScore, const FVector3f& CamPos, const FVector3f& CamForward, TArray<FBrickGIClearBrickGPU>& OutClears, bool bForceForNear);
	void BuildInstancedSpatialCache(UStaticMeshComponent* Comp, FBrickGIPrimitiveState& OutState);
	static bool DoesInstancedStateIntersectBox(const FBrickGIPrimitiveState& State, const FBox& QueryBox, int32& OutOverlapCount);
	static void BuildLandscapeHeightCache(UWorld* World, UPrimitiveComponent* LandComp, const FBox& LandBounds, FBrickGILandscapeHeightCache& OutCache);
	static bool DoesLandscapeCacheIntersectBox(const FBrickGILandscapeHeightCache& Cache, const FBox& QueryBox, float PadZCm);
	// Spec 027 (Pack 20): World-persistent unified 2D terrain height+albedo cache (0 LineTraces, survives ResetBrickScene!)
	void BuildUnifiedTerrainHeightfield(UWorld* World, const TArray<class ALandscapeProxy*>& LandscapeProxies);
	static bool DoesUnifiedTerrainIntersectBox(const FBrickGIFrameUpload::FBrickGITerrainHeightfieldData& Data, const FBox& QueryBox, float PadZCm);
	void GatherNearbyShadowCapsules(const FVector3f& CamPos, TArray<FVector4f>& OutCapsules) const;

	// Indexed by atlas slot. Generation checks invalidate hints on reuse and re-voxelization.
	struct FRelightHint
	{
		uint64 HitFrame = 0;
		uint32 HitMaxGen = 0;
		uint32 ChangedGen = 0;
		uint32 OccupantGen = 0; // First allocation of this occupant, unchanged on in-place re-voxelization.
		uint8  ChangedBounces = 0; // Spec 016: multi-bounce priority pulse (Direct + Bounce 1 + Bounce 2)
		bool bMirror = false;
	};
	TArray<FRelightHint> RelightHints;
	uint64 FeedbackStartFrame = 0;
	uint64 LatestFeedbackFrame = 0;
	uint64 LatestHitFrame = 0;
	int32 LastFeedbackMode = 0;
	bool bLastLightPriority = false;
	bool bPendingLightChanges = false;
	float LastSkyIntensity = 1.0f;
	uint32 PriorityTick = 0;
	int32 MarkChangedLights(const FBrickGIFrameUpload& Current, bool& bGlobal);
	bool DetectLightStepChange(const FBrickGIFrameUpload& Current, FVector4f& OutBurstSphere) const;
	bool UpdateHitFeedback(int32 Mode, bool& bStale, FStressStats& Stats);

	bool bInitializedOrigin = false;
	bool bPendingFullReset = true;
	bool bLastHwVoxelize = false;
	bool bLastCascadeNear = false;
	int32 LastQualityTier = -1;
	int32 LastPoolPreset = 0;
	uint64 FrameCounter = 0;
	uint64 ResetGeneration = 0;
	uint32 NextAllocationGen = 1;
	int64 TotalReclaimedPages = 0;
	float LastVoxelSizeCm = 50.0f;

	// Global brick index corresponding to local (0,0,0) of BrickTexture (128x128x32)
	FIntVector3 MapBoxMinGlobalBrick = FIntVector3::ZeroValue;

	FBrickAllocator BrickAllocator;
	FBrickVisFacesAllocator VisFacesAllocator;

	// SIGGRAPH 2024 p.10 CPU tables
	TMap<FIntVector3, FBrickRecord> BricksTable;
	TArray<FIntVector3> ActiveBrickKeys; // Persistent key list avoids per-frame BricksTable.GetKeys() heap allocs
	TArray<FIntVector3> CandidateBricks;
	TArray<FIntVector3> WaitForInjectBricks;
	TSet<FIntVector3> BricksLitWhileVoxelizing; // Bricks lit while world occlusion was still streaming in; relit once streaming completes

	// Tracked scene primitives for incremental dynamic dirty detection (Spec 008: split Static vs Movable + cached Lights)
	TMap<TWeakObjectPtr<UStaticMeshComponent>, FBrickGIPrimitiveState> TrackedPrimitives;
	TMap<TWeakObjectPtr<UPrimitiveComponent>, FBrickGILandscapeHeightCache> TrackedLandscapeComps;
	TSharedPtr<FBrickGIFrameUpload::FBrickGITerrainHeightfieldData> CachedTerrainHeightfield;
	uint32 TerrainHeightfieldVersion = 0u;
	TArray<TWeakObjectPtr<UStaticMeshComponent>> MovablePrimitives;
	TArray<TWeakObjectPtr<USkeletalMeshComponent>> TrackedSkeletalComps;
	TArray<TWeakObjectPtr<ULightComponentBase>> TrackedLights;
	TArray<FBox> PendingEmissiveDirtyBounds;

	// Spec 019 (Pack 12): Cascade 0 Near High-Res Clipmap (32x32x16 bricks at 0.5x VoxelSizeCm, sharing BrickAllocator & VisFacesAllocator)
	bool bNearInitializedOrigin = false;
	FIntVector3 NearMapBoxMinGlobalBrick = FIntVector3::ZeroValue;
	TMap<FIntVector3, FBrickRecord> NearBricksTable;
	TArray<FIntVector3> NearActiveBrickKeys;
	TArray<FIntVector3> NearCandidateBricks;
	TArray<FIntVector3> NearWaitForInjectBricks;
	int32 NearLightingRoundRobinCursor = 0;

	// Spec 020 (Pack 13): Lazy descending-sort cache for Far & Near CandidateBricks (eliminates per-frame O(N log N) sort!)
	bool bFarCandidatesDirtySort = true;
	FVector3f LastFarSortCamPos = FVector3f(FLT_MAX, FLT_MAX, FLT_MAX);
	FVector3f LastFarSortCamFwd = FVector3f::ZeroVector;
	bool bNearCandidatesDirtySort = true;
	FVector3f LastNearSortCamPos = FVector3f(FLT_MAX, FLT_MAX, FLT_MAX);
	FVector3f LastNearSortCamFwd = FVector3f::ZeroVector;
	FDelegateHandle ActorSpawnedHandle;
	FDelegateHandle ActorDestroyedHandle;
	TArray<TWeakObjectPtr<AActor>> PendingSpawnedActors;
	TArray<TWeakObjectPtr<UStaticMeshComponent>> PendingDestroyedStaticComps;
	bool bNeedsFullActorRescan = true;
	bool bNeedsFullDirtyRequeue = false;
	int32 StaticRescanCounter = 0;
	TMap<TWeakObjectPtr<UStaticMesh>, FBrickGICachedMeshTriangles> MeshTriangleCache;
	mutable TMap<TWeakObjectPtr<UTexture2D>, FLinearColor> TextureAvgColorCache;
	int32 LightingRoundRobinCursor = 0;
	int32 NearFrustumLightingCursor = 0;
	int32 FrustumLightingCursor = 0;
	int32 FramesSinceLightingSchedule = 0;

	// Static-camera tracking (drives r.BrickGI.AdaptiveLightingInterval).
	FVector3f LastStaticCamPos = FVector3f(FLT_MAX, FLT_MAX, FLT_MAX);
	FVector3f LastStaticCamForward = FVector3f::ZeroVector;
	int32 StaticCameraFrames = 0;

	// Scene-change gate (lights hash + geometry changes) for r.BrickGI.AdaptiveChangeHoldUpdates.
	uint32 LastLightsHash = 0;
	bool bHasLightsHash = false;
	int32 ChangeHoldFrames = 0;
	int32 LightChangeBurstFrames = 0;
	int32 StepLightPriorityFrames = 0;
	FVector4f LightChangeBurstSphere = FVector4f::Zero();
	bool bLastSceneStatic = false;
	const TCHAR* LastChangeReason = TEXT("startup");

	// Spec 021 (Pack 14): O(1)-bounded strided LRU eviction cursor & stationary cooldown
	int32 EvictScanCursor = 0;
	uint64 LastFailedFarEvictFrame = 0;
	FVector3f LastFailedFarEvictCamPos = FVector3f(FLT_MAX, FLT_MAX, FLT_MAX);

	// Spec 023 + 024 (Pack 16/17): O(N) partial Top-K window counters + flat 4096-slot active Far metadata (0 TMap::Find & 0 TSet in Stage 4!)
	int32 FarTopKRemaining = 0;
	uint32 BackgroundVoxCounter = 0;
	int32 NearTopKRemaining = 0;
	struct FActiveFarSlotMeta
	{
		FIntVector3 Key = FIntVector3::ZeroValue;
		uint64 LastLitFrame = 0;
		uint32 AllocationGen = 0;
		uint32 AtlasBiasPacked = 0;
		uint16 PageCount = 0;
		uint16 ActiveListIdx = 0xFFFFu;
		uint8  bVoxelized = 0;
		uint8  bDirty = 0;
	};
	TArray<FActiveFarSlotMeta> FarSlotMeta;
	TArray<uint16> ActiveFarSlots;
	void RegisterActiveFarSlot(const FIntVector3& Key, const FBrickRecord& Rec);
	void UnregisterActiveFarSlot(const FBrickRecord& Rec);
	void SyncActiveFarSlotState(const FBrickRecord& Rec);

	// Spec 024 (Pack 17 P0-2): 32x32 XY spatial grid over TrackedPrimitives + cached LargeProxy table (O(1) brick overlap + fused BigProxyMask!)
	static constexpr int32 PrimGridDim = 32;
	struct FCachedPrimEntry
	{
		TWeakObjectPtr<UStaticMeshComponent> Comp;
		const FBrickGIPrimitiveState* State = nullptr;
		FBox WorldBounds;
		int32 CachedMeshTris = 0;
		int8  LargeProxyBit = -1;
		uint8 bIsInstanced = 0;
	};
	struct FCachedLandscapeEntry
	{
		TWeakObjectPtr<UPrimitiveComponent> Comp;
		const FBrickGILandscapeHeightCache* Cache = nullptr;
		int8 LargeProxyBit = -1;
	};
	bool bPrimGridDirty = true;
	FVector2D PrimGridMinXY = FVector2D::ZeroVector;
	FVector2D PrimGridInvCellXY = FVector2D(1.0, 1.0);
	TArray<FCachedPrimEntry> CachedPrimEntries;
	TArray<FCachedPrimEntry> CachedMovableEntries;
	TArray<FCachedLandscapeEntry> CachedLandscapeEntries;
	TArray<uint32> CachedLargeProxyPrimIds;
	TArray<int32> PrimGridCellHeads;
	TArray<int32> PrimGridCellIndices;
	TArray<uint32> PrimVisitGen;
	uint32 CurrentPrimQueryGen = 0u;
	uint32 StaticPrimGridVersion = 0u;
	uint32 NextHismGpuVersion = 0u;
	TSharedPtr<const FBrickGIFrameUpload::FBrickGIStaticPrimGridData> CachedRtPrimGrid;
	TArray<TSharedPtr<const FBrickGIFrameUpload::FBrickGIHismGpuData>> CachedHismGpuEntries;
	void RebuildPrimitiveSpatialGrid();
	void RebuildMovableEntries();
	void ForEachPrimitiveInBox(const FBox& QueryBox, TFunctionRef<void(const FCachedPrimEntry&)> Callback);
	bool QueryBrickGeometryAndBigMask(const FBox& QueryBox, float PadZCm, bool bNeedTriEstimate, int32& OutEstTris, uint64& OutBigMask);
	// Spec 025 (P0-2): Persistent reusable dirty-brick set (0 heap allocations on 59/60 steady-state frames!)
	TSet<FIntVector3> ReusableDirtyBrickSet;

	mutable FCriticalSection UploadLock;
	TSharedPtr<FBrickGIFrameUpload> LatestUpload;
};
