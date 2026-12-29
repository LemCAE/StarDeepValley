# Prepare a clean minimal SMAPI --mods-path directory containing ONLY StarDeepBridge.
# Keeps the user's personal Stardew Valley/Mods folder untouched during ML training.

param(
    [string]$BuildDir = "D:\Project\StarDeepValley\mods\StarDeepBridge\bin\Release",
    [string]$ConfigPath = "D:\Project\StarDeepValley\mods\StarDeepBridge\config.json",
    [string]$TargetRoot = "D:\Project\StarDeepValley\data\mods_minimal"
)

$ErrorActionPreference = "Stop"

$targetModDir = Join-Path $TargetRoot "StarDeepBridge"
if (Test-Path $TargetRoot) {
    Remove-Item -Recurse -Force $TargetRoot
}
New-Item -ItemType Directory -Force -Path $targetModDir | Out-Null

foreach ($file in @("StarDeepBridge.dll", "StarDeepBridge.pdb", "manifest.json")) {
    $src = Join-Path $BuildDir $file
    if (-not (Test-Path $src)) {
        throw "Missing build artifact: $src (run dotnet build first)"
    }
    Copy-Item -Force $src -Destination $targetModDir
}
Copy-Item -Force $ConfigPath -Destination $targetModDir

Write-Host "[StarDeep] Minimal mods directory ready: $TargetRoot (1 mod: StarDeepBridge)"
Get-ChildItem $targetModDir | Format-Table Name, Length -AutoSize
