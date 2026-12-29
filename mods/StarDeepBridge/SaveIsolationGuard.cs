using StardewModdingAPI;
using StardewValley;

namespace StarDeepBridge;

/// <summary>
/// Prevents destructive resets or snapshot operations from touching the user's personal save folder.
/// </summary>
public sealed class SaveIsolationGuard
{
    private readonly BridgeConfig _config;
    private readonly IMonitor _monitor;

    public SaveIsolationGuard(BridgeConfig config, IMonitor monitor)
    {
        _config = config;
        _monitor = monitor;
    }

    public string PersonalSavesPath => Path.GetFullPath(Constants.SavesPath);

    public bool IsCurrentSaveIsolated(out string reason)
    {
        if (!_config.PersonalSavesGuard)
        {
            reason = "PersonalSavesGuard disabled in config";
            return true;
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
