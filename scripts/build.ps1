<#
Build SpireAdvisorExplained.dll and package a Steam Workshop / GitHub Release zip.
Usage:
    .\scripts\build.ps1
    .\scripts\build.ps1 -Sts2Dir "D:\SteamLibrary\steamapps\common\Slay the Spire 2"
    .\scripts\build.ps1 -DeployToGame
#>
param(
    [string]$Sts2Dir = "",
    [string]$DotnetExe = "dotnet",
    [switch]$DeployToGame
)

$ErrorActionPreference = "Stop"
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$csproj = Join-Path $repoRoot "SpireAdvisorExplained.csproj"
$modOut = Join-Path $repoRoot "mod\SpireAdvisorExplained"
$distDir = Join-Path $repoRoot "dist"

$manifest = Get-Content (Join-Path $modOut "SpireAdvisorExplained.json") -Raw -Encoding UTF8 | ConvertFrom-Json
$ver = $manifest.version

$buildArgs = @("build", $csproj, "-c", "Release", "-nr:false", "/p:UseSharedCompilation=false", "--nologo")
if ($Sts2Dir) {
    $buildArgs += "/p:Sts2Dir=$Sts2Dir"
}

& $DotnetExe @buildArgs
if ($LASTEXITCODE -ne 0) {
    throw "dotnet build failed with exit code $LASTEXITCODE"
}

$builtDll = Join-Path $repoRoot "bin\Release\net9.0\SpireAdvisorExplained.dll"
Copy-Item -Force $builtDll (Join-Path $modOut "SpireAdvisorExplained.dll")
Write-Host "Built DLL -> $modOut\SpireAdvisorExplained.dll ($((Get-Item $builtDll).Length) bytes)" -ForegroundColor Green

New-Item -ItemType Directory -Force -Path $distDir | Out-Null
$zipPath = Join-Path $distDir "SpireAdvisorExplained-v$ver.zip"
if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
Compress-Archive -Path $modOut -DestinationPath $zipPath -CompressionLevel Optimal
Write-Host "Packaged release zip -> $zipPath" -ForegroundColor Cyan

if ($DeployToGame) {
    if (-not $Sts2Dir) {
        foreach ($cand in @(
            "E:\SteamLibrary\steamapps\common\Slay the Spire 2",
            "C:\Program Files (x86)\Steam\steamapps\common\Slay the Spire 2"
        )) {
            if (Test-Path $cand) { $Sts2Dir = $cand; break }
        }
    }
    if (-not $Sts2Dir) { throw "Could not find Slay the Spire 2 directory; pass -Sts2Dir." }
    $dstMod = Join-Path $Sts2Dir "mods\SpireAdvisorExplained"
    New-Item -ItemType Directory -Force -Path "$dstMod\py" | Out-Null
    Copy-Item -Force (Join-Path $modOut "SpireAdvisorExplained.json") $dstMod
    Copy-Item -Force (Join-Path $modOut "py\sitecustomize.py") "$dstMod\py\"
    Copy-Item -Force (Join-Path $modOut "py\xai_mod.py") "$dstMod\py\"
    $dstDll = Join-Path $dstMod "SpireAdvisorExplained.dll"
    try {
        Copy-Item -Force (Join-Path $modOut "SpireAdvisorExplained.dll") $dstDll
    } catch {
        $ts = Get-Date -Format "yyyyMMddHHmmss"
        Rename-Item -Force $dstDll "$dstDll.old.$ts"
        Copy-Item -Force (Join-Path $modOut "SpireAdvisorExplained.dll") $dstDll
    }
    Write-Host "Deployed to game -> $dstMod" -ForegroundColor Green
}
