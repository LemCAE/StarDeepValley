# Launch Stardew Valley (via SMAPI) with in-process Harmony save redirection via STARDEEP_SAVES_DIR.
# Note: Windows .NET SpecialFolder.ApplicationData ignores process-level $env:APPDATA,
# so isolation is enforced by StarDeepBridge.SaveIsolationGuard patching Program.GetSavesFolder()
# and Program.GetAppDataFolder("Saves", ...). Personal saves are NEVER modified.

param(
    [string]$GamePath = "D:\Steam\steamapps\common\Stardew Valley",
    [string]$IsolatedRoot = "D:\Project\StarDeepValley\data\saves\stardeep_experiments",
    [string]$ModsPath = "",
    [switch]$NoWindow
)

$ErrorActionPreference = "Stop"

$IsolatedActive = Join-Path $IsolatedRoot "active"
New-Item -ItemType Directory -Force -Path $IsolatedActive, (Join-Path $IsolatedRoot "scenarios") | Out-Null

$smapiExe = Join-Path $GamePath "StardewModdingAPI.exe"
if (-not (Test-Path $smapiExe)) {
    throw "SMAPI executable not found: $smapiExe"
}

Write-Host "[StarDeep] STARDEEP_SAVES_DIR : $IsolatedRoot"
Write-Host "[StarDeep] Redirected Saves   : $IsolatedActive (via Harmony)"
Write-Host "[StarDeep] Personal saves will NOT be modified."

$env:STARDEEP_SAVES_DIR = $IsolatedRoot

$argsList = @()
if ($ModsPath) {
    $argsList += @("--mods-path", $ModsPath)
}

if ($NoWindow) {
    Start-Process -FilePath $smapiExe -WorkingDirectory $GamePath -ArgumentList $argsList -WindowStyle Minimized
} else {
    Start-Process -FilePath $smapiExe -WorkingDirectory $GamePath -ArgumentList $argsList
}
Write-Host "[StarDeep] Launched SMAPI. Wait for bridge on tcp://127.0.0.1:17890"
