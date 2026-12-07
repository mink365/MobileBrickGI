#include "BrickGIShaders.h"

IMPLEMENT_GLOBAL_SHADER(FBrickVoxelizeTrianglesCS,    "/Plugin/MobileBrickGI/Private/BrickVoxelize.usf",        "BrickVoxelizeTrianglesCS",    SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FBrickFixHolesCS,             "/Plugin/MobileBrickGI/Private/BrickFixHoles.usf",        "BrickFixHolesCS",             SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FBrickPrepareCompactCS,       "/Plugin/MobileBrickGI/Private/BrickVisFaceCompact.usf",  "BrickPrepareCompactCS",       SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FBrickVisFaceCompactCS,       "/Plugin/MobileBrickGI/Private/BrickVisFaceCompact.usf",  "BrickVisFaceCompactCS",       SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FBrickBuildBitMasksCS,        "/Plugin/MobileBrickGI/Private/BrickVisFaceCompact.usf",  "BrickBuildBitMasksCS",        SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FBrickClearCS,                "/Plugin/MobileBrickGI/Private/BrickVisFaceCompact.usf",  "BrickClearCS",                SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FBrickReprojectTextureCS,     "/Plugin/MobileBrickGI/Private/BrickReprojection.usf",    "BrickReprojectTextureCS",     SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FBrickReprojectGroupMaskCS,   "/Plugin/MobileBrickGI/Private/BrickReprojection.usf",    "BrickReprojectGroupMaskCS",   SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FBrickCompactLightingFacesCS, "/Plugin/MobileBrickGI/Private/BrickDirectLighting.usf",  "BrickCompactLightingFacesCS", SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FBrickBuildIndirectArgsCS,    "/Plugin/MobileBrickGI/Private/BrickDirectLighting.usf",  "BrickBuildIndirectArgsCS",    SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FBrickDirectLightingCS,       "/Plugin/MobileBrickGI/Private/BrickDirectLighting.usf",  "BrickDirectLightingCS",       SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FBrickRadiosityCS,            "/Plugin/MobileBrickGI/Private/BrickRadiosity.usf",       "BrickRadiosityCS",            SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FGenerateScreenProbesCS,      "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf",   "GenerateScreenProbesCS",      SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FAdaptiveProbeMarkCS,         "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf",   "AdaptiveProbeMarkCS",         SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FAdaptiveProbeSpawnCS,        "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf",   "AdaptiveProbeSpawnCS",        SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FSetupAdaptiveProbeIndirectArgsCS, "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf", "SetupAdaptiveProbeIndirectArgsCS", SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FReprojectScreenProbesCS,     "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf",   "ReprojectScreenProbesCS",     SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FTraceScreenProbesHDDACS,     "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf",   "TraceScreenProbesHDDACS",     SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FOctaReprojectCS,             "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf",   "OctaReprojectCS",             SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FOctaFilterCS,                "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf",   "OctaFilterCS",                SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FFilterScreenProbesCS,        "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf",   "FilterScreenProbesCS",        SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FBuildScreenProbeMipmapCS,    "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf",   "BuildScreenProbeMipmapCS",    SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FIntegrateScreenProbesCS,     "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf",   "IntegrateScreenProbesCS",     SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FTemporalDenoiseCS,           "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf",   "TemporalDenoiseCS",           SF_Compute);
IMPLEMENT_GLOBAL_SHADER(FBrickGICompositeVS,          "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf",   "BrickGICompositeVS",          SF_Vertex);
IMPLEMENT_GLOBAL_SHADER(FBrickGICompositePS,          "/Plugin/MobileBrickGI/Private/BrickGIScreenProbe.usf",   "BrickGICompositePS",          SF_Pixel);
