#include "BrickGIViewExtension.h"
#include "MobileBrickGI.h"
#include "GlobalShader.h"
#include "RenderGraphBuilder.h"
#include "RenderGraphUtils.h"
#include "ShaderParameterStruct.h"

TAutoConsoleVariable<int32> CVarBrickGIHitFeedback(
	TEXT("r.BrickGI.HitFeedback"), 0,
	TEXT("Prioritize recently sampled Neural HDDA hits for relighting. 0=off, 1=mirror, 2=mirror and diffuse."),
	ECVF_RenderThreadSafe);

TAutoConsoleVariable<int32> CVarBrickGIPack7Stats(
	TEXT("r.BrickGI.Pack7Stats"), 0,
	TEXT("Log Pack 7 scheduling, hit masks and actual neural trace queue counts. Adds asynchronous diagnostic copies."),
	ECVF_RenderThreadSafe);

static TAutoConsoleVariable<int32> CVarBrickGIPack7Response(
	TEXT("r.BrickGI.Pack7Response"), 0,
	TEXT("Test back-wall linear GI response. 0=off, positive=phase ID logged with each 8x8 sample grid."),
	ECVF_RenderThreadSafe);

static constexpr uint32 Pack7ResponseSampleCount = 8 * 8;

class FBrickGIResponseCS : public FGlobalShader
{
public:
	DECLARE_GLOBAL_SHADER(FBrickGIResponseCS);
	SHADER_USE_PARAMETER_STRUCT(FBrickGIResponseCS, FGlobalShader);

	BEGIN_SHADER_PARAMETER_STRUCT(FParameters, )
		SHADER_PARAMETER_RDG_TEXTURE(Texture2D<float3>, ResponseGI)
		SHADER_PARAMETER_RDG_BUFFER_UAV(RWStructuredBuffer<float>, RWResponseSamples)
		SHADER_PARAMETER(FIntPoint, ResponseGISize)
	END_SHADER_PARAMETER_STRUCT()
};

IMPLEMENT_GLOBAL_SHADER(FBrickGIResponseCS, "/Plugin/MobileBrickGI/Private/BrickGIResponse.usf", "BrickGIResponseCS", SF_Compute);

bool FBrickGIViewExtension::ConsumeHitFeedback(const UWorld* World, FBrickGIHitFeedback& Out)
{
	FScopeLock Lock(&DataLock);
	return PendingHits.RemoveAndCopyValue(World, Out);
}

bool FBrickGIViewExtension::FPack7Readback::Ready() const
{
	// Multiple views can be recorded before the first view's graph executes.
	return bInFlight && EnqueueFrame != GFrameNumberRenderThread && Readback->IsReady();
}

void FBrickGIViewExtension::FPack7Readback::Enqueue(
	FRDGBuilder& GraphBuilder, FRDGBufferRef Source, uint32 Bytes, FName Name)
{
	check(!bInFlight);
	if (!Readback)
	{
		Readback = MakeUnique<FRHIGPUBufferReadback>(Name);
	}
	EnqueueFrame = GFrameNumberRenderThread;
	bInFlight = true;
	AddEnqueueCopyPass(GraphBuilder, Readback.Get(), Source, Bytes);
}

void FBrickGIViewExtension::QueuePack7NeuralStats(
	FRDGBuilder& GraphBuilder, FRDGBufferRef Counter, uint32 Mode, uint32 BaseRays, uint32 BudgetPercent)
{
	if (CVarBrickGIPack7Stats.GetValueOnRenderThread() == 0)
	{
		return;
	}

	for (FNeuralStatsReadback& Slot : NeuralStatsReadbacks)
	{
		if (!Slot.bInFlight)
		{
			Slot.Mode = Mode;
			Slot.BaseRays = BaseRays;
			Slot.BudgetPercent = BudgetPercent;
			Slot.Enqueue(GraphBuilder, Counter, 2 * sizeof(uint32), TEXT("BrickGI.NeuralCounts"));
			return;
		}
	}
	UE_LOG(LogMobileBrickGI, Display, TEXT("Pack7Neural skipped=busy"));
}

void FBrickGIViewExtension::QueuePack7Response(
	FRDGBuilder& GraphBuilder, FRDGTextureRef IndirectHistoryOut, uint64 FrameIndex, FGlobalShaderMap* ShaderMap)
{
	const int32 Phase = CVarBrickGIPack7Response.GetValueOnRenderThread();
	if (Phase <= 0)
	{
		return;
	}
	if (!IndirectHistoryOut || !IndirectHistoryOut->HasBeenProduced() ||
		IndirectHistoryOut->Desc.Extent.X <= 0 || IndirectHistoryOut->Desc.Extent.Y <= 0)
	{
		UE_LOG(LogMobileBrickGI, Warning, TEXT("[Pack7.Response] phase=%d frame=%llu skipped=missingGI"), Phase, FrameIndex);
		return;
	}

	for (FResponseReadback& Slot : ResponseReadbacks)
	{
		if (Slot.bInFlight)
		{
			continue;
		}
		FRDGBufferRef Samples = GraphBuilder.CreateBuffer(
			FRDGBufferDesc::CreateStructuredDesc(sizeof(float), Pack7ResponseSampleCount), TEXT("BrickGI.ResponseSamples"));
		auto* Params = GraphBuilder.AllocParameters<FBrickGIResponseCS::FParameters>();
		Params->ResponseGI = IndirectHistoryOut;
		Params->ResponseGISize = IndirectHistoryOut->Desc.Extent;
		Params->RWResponseSamples = GraphBuilder.CreateUAV(Samples);
		TShaderMapRef<FBrickGIResponseCS> CS(ShaderMap ? ShaderMap : GetGlobalShaderMap(GMaxRHIFeatureLevel));
		FComputeShaderUtils::AddPass(GraphBuilder, RDG_EVENT_NAME("BrickGIResponse"), CS, Params, FIntVector(1, 1, 1));
		Slot.Phase = Phase;
		Slot.FrameIndex = FrameIndex;
		Slot.Enqueue(GraphBuilder, Samples, Pack7ResponseSampleCount * sizeof(float), TEXT("BrickGI.ResponseReadback"));
		return;
	}
	UE_LOG(LogMobileBrickGI, Warning, TEXT("[Pack7.Response] phase=%d frame=%llu skipped=busy"), Phase, FrameIndex);
}

void FBrickGIViewExtension::PollPack7Readbacks()
{
	// A capture can finish several frames after the test changed phase or stopped.
	for (FResponseReadback& Slot : ResponseReadbacks)
	{
		if (!Slot.Ready())
		{
			continue;
		}
		float Samples[Pack7ResponseSampleCount];
		const void* Raw = Slot.Readback->Lock(sizeof(Samples));
		Slot.bInFlight = false;
		if (!Raw)
		{
			UE_LOG(LogMobileBrickGI, Warning, TEXT("[Pack7.Response] phase=%d frame=%llu skipped=missingSamples"),
				Slot.Phase, Slot.FrameIndex);
			continue;
		}
		FMemory::Memcpy(Samples, Raw, sizeof(Samples));
		Slot.Readback->Unlock();

		double Sum = 0.0;
		for (float Sample : Samples)
		{
			Sum += Sample;
		}
		if (!FMath::IsFinite(Sum))
		{
			UE_LOG(LogMobileBrickGI, Warning, TEXT("[Pack7.Response] phase=%d frame=%llu skipped=nonfinite"),
				Slot.Phase, Slot.FrameIndex);
			continue;
		}
		FString CSV;
		CSV.Reserve(Pack7ResponseSampleCount * 14);
		for (float Sample : Samples)
		{
			if (!CSV.IsEmpty())
			{
				CSV.AppendChar(TEXT(','));
			}
			CSV.Appendf(TEXT("%.9f"), double(Sample));
		}
		UE_LOG(LogMobileBrickGI, Display, TEXT("[Pack7.Response] phase=%d frame=%llu mean=%.9f samples=%s"),
			Slot.Phase, Slot.FrameIndex, Sum / Pack7ResponseSampleCount, *CSV);
	}

	const bool bLog = CVarBrickGIPack7Stats.GetValueOnRenderThread() != 0;
	for (FNeuralStatsReadback& Slot : NeuralStatsReadbacks)
	{
		if (!Slot.Ready())
		{
			continue;
		}
		const uint32* Counts = static_cast<const uint32*>(Slot.Readback->Lock(2 * sizeof(uint32)));
		if (Counts && bLog)
		{
			UE_LOG(LogMobileBrickGI, Display,
				TEXT("Pack7Neural mode=%u base=%u budget=%u probes=%u upgraded=%u rays=%u render=%u"),
				Slot.Mode, Slot.BaseRays, Slot.BudgetPercent, Counts[0] + Counts[1], Counts[1],
				Counts[0] * Slot.BaseRays + Counts[1] * 16u, Slot.EnqueueFrame);
		}
		Slot.Readback->Unlock();
		Slot.bInFlight = false;
	}

	for (FHitReadback& Slot : HitReadbacks)
	{
		if (!Slot.Ready())
		{
			continue;
		}

		FBrickGIHitFeedback Result;
		Result.FrameIndex = Slot.FrameIndex;
		Result.ResetGen = Slot.ResetGen;
		Result.MaxAllocationGen = Slot.MaxAllocationGen;
		const uint32* Words = static_cast<const uint32*>(Slot.Readback->Lock(Slot.Mode * sizeof(Result.Mirror)));
		if (Words)
		{
			FMemory::Memcpy(Result.Mirror, Words, sizeof(Result.Mirror));
			if (Slot.Mode == 2)
			{
				FMemory::Memcpy(Result.Diffuse, Words + FBrickGIHitFeedback::NumWords, sizeof(Result.Diffuse));
			}
		}
		Slot.Readback->Unlock();
		Slot.bInFlight = false;
		if (!Words)
		{
			continue;
		}
		if (bLog)
		{
			uint32 Mirror = 0, Diffuse = 0;
			for (uint32 Index = 0; Index < FBrickGIHitFeedback::NumWords; ++Index)
			{
				Mirror += FMath::CountBits(Result.Mirror[Index]);
				Diffuse += FMath::CountBits(Result.Diffuse[Index]);
			}
			UE_LOG(LogMobileBrickGI, Display, TEXT("Pack7Hits mode=%u frame=%llu mirror=%u diffuse=%u"),
				Slot.Mode, Slot.FrameIndex, Mirror, Diffuse);
		}

		// Ignore old modes and old scenes even when readbacks finish out of order.
		if (CVarBrickGIHitFeedback.GetValueOnRenderThread() != int32(Slot.Mode))
		{
			continue;
		}
		FScopeLock Lock(&DataLock);
		const TSharedPtr<FBrickGIFrameUpload>* Current = WorldUploads.Find(Slot.World);
		if (Current && Current->IsValid() && (*Current)->ResetGen == Result.ResetGen)
		{
			FBrickGIHitFeedback& Latest = PendingHits.FindOrAdd(Slot.World);
			if (Latest.ResetGen != Result.ResetGen || Latest.FrameIndex < Result.FrameIndex)
			{
				Latest = Result;
			}
		}
	}
}
