using HarmonyLib;
using StardewModdingAPI;
using StardewValley;

namespace StarDeepBridge;

/// <summary>
/// Prevents destructive resets or snapshot operations from touching the user's personal save folder,
/// and optionally redirects Stardew Valley's in-process Saves folder via Harmony when STARDEEP_SAVES_DIR is set.
/// </summary>
public sealed class SaveIsolationGuard
{
    private static string? _redirectedSavesPath;
    private bool _redirectApplied;
    private readonly BridgeConfig _config;
    private readonly IMonitor _monitor;

    public SaveIsolationGuard(BridgeConfig config, IMonitor monitor)
    {
        _config = config;
        _monitor = monitor;
    }

    public string PersonalSavesPath => Path.GetFullPath(Constants.SavesPath);

    public bool ApplySaveRedirectPatch(string harmonyId)
    {
        string? envDir = Environment.GetEnvironmentVariable("STARDEEP_SAVES_DIR");
        string activeDir = !string.IsNullOrWhiteSpace(envDir) ? envDir : "";
        if (string.IsNullOrWhiteSpace(activeDir))
            return false;

        string targetSaves = Path.GetFullPath(Path.Combine(activeDir, "active"));
        string personal = PersonalSavesPath;
        if (targetSaves.StartsWith(personal, StringComparison.OrdinalIgnoreCase))
        {
            _monitor.Log($"Refusing to redirect saves into personal folder: {targetSaves}", LogLevel.Error);
            return false;
        }

        Directory.CreateDirectory(targetSaves);
        _redirectedSavesPath = targetSaves;

        try
        {
            var harmony = new Harmony(harmonyId + ".save_redirect");
            var getSaves = AccessTools.Method(typeof(StardewValley.Program), "GetSavesFolder");
            if (getSaves != null)
            {
                harmony.Patch(getSaves, prefix: new HarmonyMethod(typeof(SaveIsolationGuard), nameof(GetSavesFolderPrefix)));
            }
            var getAppData = AccessTools.Method(typeof(StardewValley.Program), "GetAppDataFolder", new[] { typeof(string), typeof(bool) });
            if (getAppData != null)
            {
                harmony.Patch(getAppData, prefix: new HarmonyMethod(typeof(SaveIsolationGuard), nameof(GetAppDataFolderPrefix)));
            }
            _monitor.Log($"Save isolation redirect ACTIVE -> {_redirectedSavesPath} (GetSavesFolder={getSaves != null}, GetAppDataFolder={getAppData != null}).", LogLevel.Info);
            _redirectApplied = getSaves != null && getAppData != null;
            return _redirectApplied;
        }
        catch (Exception ex)
        {
            _monitor.Log($"Failed to apply save redirect Harmony patch: {ex}", LogLevel.Error);
            return false;
        }
    }

    private static bool GetSavesFolderPrefix(ref string __result)
    {
        if (string.IsNullOrWhiteSpace(_redirectedSavesPath))
            return true;
        __result = _redirectedSavesPath;
        return false;
    }

    private static bool GetAppDataFolderPrefix(string subfolder, bool createIfMissing, ref string __result)
    {
        if (string.IsNullOrWhiteSpace(_redirectedSavesPath))
            return true;
        if (string.Equals(subfolder, "Saves", StringComparison.OrdinalIgnoreCase))
        {
            if (createIfMissing)
                Directory.CreateDirectory(_redirectedSavesPath);
            __result = _redirectedSavesPath;
            return false;
        }
        return true;
    }

    public bool IsCurrentSaveIsolated(out string reason)
    {
        if (!_config.PersonalSavesGuard || !_redirectApplied)
        {
            reason = "Save guard disabled or Harmony save redirect not installed.";
            return false;
        }

        string? envDir = Environment.GetEnvironmentVariable("STARDEEP_SAVES_DIR");
        string activeDir = !string.IsNullOrWhiteSpace(envDir)
            ? envDir
            : _config.IsolatedSavesDir;

        if (string.IsNullOrWhiteSpace(activeDir))
        {
            reason = "No isolated saves directory configured (set STARDEEP_SAVES_DIR or IsolatedSavesDir).";
            return false;
        }

        string fullIsolated = Path.GetFullPath(activeDir);
        string expected = Path.Combine(fullIsolated, "active");
        if (!string.Equals(Path.GetFullPath(Program.GetSavesFolder()), expected, StringComparison.OrdinalIgnoreCase))
        {
            reason = "Effective saves directory differs from the isolated active directory.";
            return false;
        }
        string personal = PersonalSavesPath;

        if (string.Equals(fullIsolated.TrimEnd('\\', '/'), personal.TrimEnd('\\', '/'), StringComparison.OrdinalIgnoreCase)
            || fullIsolated.StartsWith(personal, StringComparison.OrdinalIgnoreCase))
        {
            reason = $"IsolatedSavesDir '{fullIsolated}' overlaps personal saves directory '{personal}'.";
            return false;
        }

        string? currentFolder = Constants.CurrentSavePath;
        if (!string.IsNullOrWhiteSpace(currentFolder))
        {
            string fullCurrent = Path.GetFullPath(currentFolder);
            if (fullCurrent.StartsWith(personal, StringComparison.OrdinalIgnoreCase)
                && !fullCurrent.Contains("stardeep_exp_", StringComparison.OrdinalIgnoreCase))
            {
                reason = $"Active save '{fullCurrent}' is inside personal saves directory without stardeep_exp_ prefix.";
                return false;
            }
        }

        reason = $"Isolated save directory verified: {fullIsolated}";
        return true;
    }

    public bool TryCopyScenario(string scenarioName, out string targetSaveFolder, out string message)
    {
        targetSaveFolder = "";
        if (!IsCurrentSaveIsolated(out string reason))
        {
            message = $"BLOCKED by SaveIsolationGuard: {reason}";
            _monitor.Log(message, LogLevel.Warn);
            return false;
        }

        string isolatedRoot = !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("STARDEEP_SAVES_DIR"))
            ? Environment.GetEnvironmentVariable("STARDEEP_SAVES_DIR")!
            : _config.IsolatedSavesDir;

        string source = Path.Combine(isolatedRoot, "scenarios", scenarioName);
        if (!Directory.Exists(source))
        {
            message = $"Scenario directory not found: {source}";
            return false;
        }

        targetSaveFolder = $"stardeep_exp_{scenarioName}";
        string dest = Path.Combine(isolatedRoot, "active", targetSaveFolder);
        if (Directory.Exists(dest))
            Directory.Delete(dest, recursive: true);

        CopyDirectory(source, dest);
        message = $"Scenario '{scenarioName}' staged at '{dest}'.";
        return true;
    }

    private static void CopyDirectory(string sourceDir, string destinationDir)
    {
        Directory.CreateDirectory(destinationDir);
        foreach (string file in Directory.GetFiles(sourceDir))
        {
            string targetFile = Path.Combine(destinationDir, Path.GetFileName(file));
            File.Copy(file, targetFile, overwrite: true);
        }
        foreach (string dir in Directory.GetDirectories(sourceDir))
        {
            string targetSub = Path.Combine(destinationDir, Path.GetFileName(dir));
            CopyDirectory(dir, targetSub);
        }
    }
}
