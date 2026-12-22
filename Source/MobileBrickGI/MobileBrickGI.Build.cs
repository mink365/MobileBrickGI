using System.IO;
using UnrealBuildTool;

public class MobileBrickGI : ModuleRules
{
	public MobileBrickGI(ReadOnlyTargetRules Target) : base(Target)
	{
		PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;

		PublicDependencyModuleNames.AddRange(new string[]
		{
			"Core",
			"CoreUObject",
			"Engine",
			"RenderCore",
			"Renderer",
			"RHI",
			"Projects"
		});

		PrivateDependencyModuleNames.AddRange(new string[]
		{
			"RHICore",
			"Landscape"
		});

		if (Target.bBuildEditor)
		{
			PrivateDependencyModuleNames.Add("UnrealEd");
		}

		string EngineDir = Path.GetFullPath(Target.RelativeEnginePath);
		PrivateIncludePaths.AddRange(new string[]
		{
			Path.Combine(EngineDir, "Source/Runtime/Renderer/Private"),
			Path.Combine(EngineDir, "Source/Runtime/Renderer/Internal")
		});
	}
}
