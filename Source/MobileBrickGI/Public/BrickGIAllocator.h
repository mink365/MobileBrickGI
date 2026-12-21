#pragma once

#include "CoreMinimal.h"
#include "BrickGITypes.h"

/**
 * CPU allocator for 2D slots in BrickMappingAtlas / BrickOpacityAtlas (64x64 = 4096 bricks).
 */
class FBrickAllocator
{
public:
	FBrickAllocator()
	{
		Reset();
	}

	void Reset(int32 InAtlasBricksY = BrickGIConstants::MappingAtlasBricksY)
	{
		AtlasBricksY = FMath::Clamp(InAtlasBricksY, 1, BrickGIConstants::MappingAtlasBricksY);
		MaxBricks = BrickGIConstants::MappingAtlasBricksX * AtlasBricksY;
		FreeSlots.Reset(MaxBricks);
		for (int32 y = AtlasBricksY - 1; y >= 0; --y)
		{
			for (int32 x = BrickGIConstants::MappingAtlasBricksX - 1; x >= 0; --x)
			{
				FreeSlots.Add(FIntPoint(x, y));
			}
		}
	}

	bool Allocate(FIntPoint& OutBias)
	{
		if (FreeSlots.IsEmpty())
		{
			return false;
		}
		OutBias = FreeSlots.Pop(EAllowShrinking::No);
		return true;
	}

	void Free(const FIntPoint& Bias)
	{
		if (Bias.X >= 0 && Bias.Y >= 0)
		{
			FreeSlots.Add(Bias);
		}
	}

	int32 GetAllocatedCount() const { return MaxBricks - FreeSlots.Num(); }
	int32 GetFreeCount() const { return FreeSlots.Num(); }
	int32 GetCapacity() const { return MaxBricks; }

private:
	int32 AtlasBricksY = BrickGIConstants::MappingAtlasBricksY;
	int32 MaxBricks = BrickGIConstants::MaxActiveBricks;
	TArray<FIntPoint> FreeSlots;
};

/**
 * CPU allocator for 8x8 pixel pages in BrickVisFaces*Atlas (128x128 = 16384 pages).
 */
class FBrickVisFacesAllocator
{
public:
	FBrickVisFacesAllocator()
	{
		Reset();
	}

	void Reset(int32 InPagesY = BrickGIConstants::VisFacePagesPerAxis)
	{
		PagesY = FMath::Clamp(InPagesY, 1, BrickGIConstants::VisFacePagesPerAxis);
		MaxPages = BrickGIConstants::VisFacePagesPerAxis * PagesY;
		FreePages.Reset(MaxPages);
		for (int32 y = PagesY - 1; y >= 0; --y)
		{
			for (int32 x = BrickGIConstants::VisFacePagesPerAxis - 1; x >= 0; --x)
			{
				FreePages.Add(uint32(x) | (uint32(y) << 16));
			}
		}
	}

	bool AllocatePages(int32 Count, TArray<uint32>& OutPages)
	{
		if (FreePages.Num() < Count)
		{
			return false;
		}
		OutPages.Reserve(OutPages.Num() + Count);
		for (int32 i = 0; i < Count; ++i)
		{
			OutPages.Add(FreePages.Pop(EAllowShrinking::No));
		}
		return true;
	}

	void FreePagesList(const TArray<uint32>& Pages)
	{
		for (uint32 Page : Pages)
		{
			FreePages.Add(Page);
		}
	}

	int32 GetAllocatedCount() const { return MaxPages - FreePages.Num(); }
	int32 GetFreeCount() const { return FreePages.Num(); }
	int32 GetCapacity() const { return MaxPages; }

private:
	int32 PagesY = BrickGIConstants::VisFacePagesPerAxis;
	int32 MaxPages = BrickGIConstants::MaxVisFacePages;
	TArray<uint32> FreePages;
};

struct FBrickRecord
{
	FIntVector3 WorldBrickCoord = FIntVector3::ZeroValue; // Global infinite brick coord
	FIntPoint AtlasBias = FIntPoint(-1, -1);              // [0..63, 0..63] in BrickMappingAtlas
	TArray<uint32> PageList;                              // 1..28 packed (PageX | (PageY << 16))
	uint32 AllocationGen = 0u;                            // Pack 6 P0-3: Monotonic guard for async VisFace page reclamation
	bool bAllocated = false;
	bool bVoxelized = false;
	bool bDirty = true;
	bool bQueuedForVox = false;
	bool bQueuedForInject = false;
	bool bRemove = false;
	uint64 LastLitFrame = 0;
	uint64 AllocatedFrame = 0; // Spec 021 (Pack 14): Residency timestamp for LRU eviction hysteresis
};
