#include "MobileBrickGI.h"
#include "BrickGIViewExtension.h"
#include "Interfaces/IPluginManager.h"
#include "Misc/Paths.h"
#include "ShaderCore.h"
#include "Misc/CoreDelegates.h"

DEFINE_LOG_CATEGORY(LogMobileBrickGI);

void FMobileBrickGIModule::StartupModule()
{
	const TSharedPtr<IPlugin> Plugin = IPluginManager::Get().FindPlugin(TEXT("MobileBrickGI"));
	if (Plugin.IsValid())
	{
		const FString PluginShaderDir = FPaths::Combine(Plugin->GetBaseDir(), TEXT("Shaders"));
		AddShaderSourceDirectoryMapping(TEXT("/Plugin/MobileBrickGI"), PluginShaderDir);
		UE_LOG(LogMobileBrickGI, Log, TEXT("MobileBrickGI mapped shader dir: %s"), *PluginShaderDir);
	}

	PostEngineInitHandle = FCoreDelegates::GetOnPostEngineInit().AddRaw(this, &FMobileBrickGIModule::OnPostEngineInit);
}

void FMobileBrickGIModule::OnPostEngineInit()
{
	ViewExtension = FSceneViewExtensions::NewExtension<FBrickGIViewExtension>();
	UE_LOG(LogMobileBrickGI, Log, TEXT("MobileBrickGI SceneViewExtension registered (Mobile Deferred & Desktop Deferred)."));
}

void FMobileBrickGIModule::ShutdownModule()
{
	FCoreDelegates::GetOnPostEngineInit().Remove(PostEngineInitHandle);
	ViewExtension.Reset();
}

FMobileBrickGIModule& FMobileBrickGIModule::Get()
{
	return FModuleManager::LoadModuleChecked<FMobileBrickGIModule>(TEXT("MobileBrickGI"));
}

IMPLEMENT_MODULE(FMobileBrickGIModule, MobileBrickGI)
