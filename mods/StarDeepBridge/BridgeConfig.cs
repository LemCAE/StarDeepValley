namespace StarDeepBridge;

public sealed class BridgeConfig
{
    public string Host { get; set; } = "127.0.0.1";
    public int Port { get; set; } = 17890;
    public bool PrivilegedChannelEnabled { get; set; } = false;
    public bool PersonalSavesGuard { get; set; } = true;
    public string IsolatedSavesDir { get; set; } = "";
    public string DefaultMode { get; set; } = "realtime"; // realtime | step | fast_forward | turbo
    public int SpeedMultiplier { get; set; } = 1;
    public int SkipDrawEveryN { get; set; } = 0; // 0 = normal draw, >0 = draw 1 of N frames, -1 = skip all (turbo)
    public int LocalMapWindowRadius { get; set; } = 10;
    public bool EnableHarmonyPatches { get; set; } = true;
    public bool RunInBackground { get; set; } = true;
}
