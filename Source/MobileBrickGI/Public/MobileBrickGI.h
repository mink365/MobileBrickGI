#pragma once

#include "CoreMinimal.h"
#include "Modules/ModuleManager.h"

DECLARE_LOG_CATEGORY_EXTERN(LogMobileBrickGI, Log, All);

class FBrickGIViewExtension;

class FMobileBrickGIModule : public IModuleInterface
{
public:
	virtual void StartupModule() override;
	virtual void ShutdownModule() override;

	static FMobileBrickGIModule& Get();
	TSharedPtr<FBrickGIViewExtension, ESPMode::ThreadSafe> GetViewExtension() const { return ViewExtension; }

private:
	void OnPostEngineInit();

	TSharedPtr<FBrickGIViewExtension, ESPMode::ThreadSafe> ViewExtension;
	FDelegateHandle PostEngineInitHandle;
};
