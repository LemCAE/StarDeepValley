using System.Text.Json;
using StardewModdingAPI;
using StardewModdingAPI.Events;
using StardewValley;

namespace StarDeepBridge;

public sealed class ModEntry : Mod
{
    private BridgeConfig _config = new();
    private RunModeController _runMode = null!;
    private SaveIsolationGuard _saveGuard = null!;
    private StateExtractor _stateExtractor = null!;
    private ActionExecutor _actionExecutor = null!;
    private TcpBridgeServer _server = null!;

    public override void Entry(IModHelper helper)
    {
        _config = helper.ReadConfig<BridgeConfig>();
        _runMode = new RunModeController(_config, Monitor);
        _saveGuard = new SaveIsolationGuard(_config, Monitor);
        _saveGuard.ApplySaveRedirectPatch(ModManifest.UniqueID);
        _stateExtractor = new StateExtractor(_config, _runMode);
        _actionExecutor = new ActionExecutor();
        _server = new TcpBridgeServer(_config, Monitor, HandleRequest);
        _runMode.SetPausedPump(() => _server.DrainMainThreadQueue());

        helper.Events.GameLoop.GameLaunched += OnGameLaunched;
        helper.Events.GameLoop.UpdateTicking += OnUpdateTicking;
        helper.Events.GameLoop.UpdateTicked += OnUpdateTicked;
        helper.Events.GameLoop.SaveLoaded += (_, _) => _server.EnqueueEvent("save_loaded", _runMode.LogicTicksTotal, new { save = Constants.SaveFolderName });
        helper.Events.GameLoop.DayStarted += (_, _) => _server.EnqueueEvent("day_started", _runMode.LogicTicksTotal, new { day = Game1.dayOfMonth, season = Game1.currentSeason, year = Game1.year });
        helper.Events.GameLoop.DayEnding += (_, _) => _server.EnqueueEvent("day_ending", _runMode.LogicTicksTotal);
        helper.Events.Player.Warped += (_, e) => _server.EnqueueEvent("location_warped", _runMode.LogicTicksTotal, new { from = e.OldLocation?.Name, to = e.NewLocation?.Name });
        helper.Events.Display.MenuChanged += (_, e) => _server.EnqueueEvent("menu_changed", _runMode.LogicTicksTotal, new { from = e.OldMenu?.GetType().Name, to = e.NewMenu?.GetType().Name });

        helper.ConsoleCommands.Add("stardeep_status", "Show StarDeepBridge status and metrics.", (_, _) =>
        {
            var metrics = _runMode.GetMetrics();
            Monitor.Log($"StarDeepBridge status: {JsonSerializer.Serialize(metrics)}, clients={_server.ConnectedClients}, requests={_server.RequestsProcessed}", LogLevel.Info);
        });
        helper.ConsoleCommands.Add("stardeep_mode", "Set run mode: stardeep_mode <realtime|step|fast_forward|turbo> [speed] [skipDraw]", (_, args) =>
        {
            string mode = args.Length > 0 ? args[0] : "realtime";
            int speed = args.Length > 1 && int.TryParse(args[1], out int s) ? s : 1;
            int skip = args.Length > 2 && int.TryParse(args[2], out int k) ? k : 0;
            _runMode.SetMode(mode, speed, skip);
            Monitor.Log($"Run mode set to {mode} (speed={speed}, skipDraw={skip}).", LogLevel.Info);
        });
        helper.ConsoleCommands.Add("stardeep_pause", "Pause game logic updates.", (_, _) => { _runMode.Pause(); Monitor.Log("Paused.", LogLevel.Info); });
        helper.ConsoleCommands.Add("stardeep_resume", "Resume game logic updates.", (_, _) => { _runMode.Resume(); Monitor.Log("Resumed.", LogLevel.Info); });
        helper.ConsoleCommands.Add("stardeep_step", "Advance N logic ticks while paused.", (_, args) =>
        {
            int n = args.Length > 0 && int.TryParse(args[0], out int v) ? v : 1;
            _runMode.RequestSteps(n);
            Monitor.Log($"Queued {n} step(s).", LogLevel.Info);
        });
    }

    private void OnGameLaunched(object? sender, GameLaunchedEventArgs e)
    {
        _runMode.ApplyHarmonyPatches(ModManifest.UniqueID);
        _server.Start();
    }

    private void OnUpdateTicking(object? sender, UpdateTickingEventArgs e)
    {
        _server.DrainMainThreadQueue();
        _actionExecutor.TickInputs();
    }

    private void OnUpdateTicked(object? sender, UpdateTickedEventArgs e)
    {
        if (!_runMode.HarmonyApplied && !_runMode.Paused)
            _runMode.OnLogicTick();
    }

    private ProtocolResponse HandleRequest(ProtocolRequest req)
    {
        if (!IsVersionCompatible(req.ProtocolVersion))
        {
            return Error(req.RequestId, "VERSION_MISMATCH",
                $"Client version {req.ProtocolVersion} incompatible with bridge {ProtocolConstants.Version}.");
        }

        return req.Type.ToLowerInvariant() switch
        {
            "hello" => new ProtocolResponse
            {
                RequestId = req.RequestId,
                Ok = true,
                Payload = new Dictionary<string, object?>
                {
                    ["bridge_version"] = ProtocolConstants.Version,
                    ["smapi_version"] = Constants.ApiVersion.ToString(),
                    ["game_version"] = Game1.version,
                    ["privileged_channel_enabled"] = _config.PrivilegedChannelEnabled,
                    ["save_isolated"] = _saveGuard.IsCurrentSaveIsolated(out string reason),
                    ["save_guard_reason"] = reason,
                    ["effective_saves_dir"] = StardewValley.Program.GetSavesFolder(),
                    ["run_mode"] = _runMode.Mode,
                },
            },
            "get_state" => HandleGetState(req),
            "submit_action" => new ProtocolResponse
            {
                RequestId = req.RequestId,
                Ok = true,
                Payload = _actionExecutor.Execute(req.Payload),
            },
            "pause" => HandlePause(req),
            "resume" => HandleResume(req),
            "step" => HandleStep(req),
            "set_mode" => HandleSetMode(req),
            "reset" => HandleAdminReset(req),
            "admin" => HandleAdmin(req),
            "metrics" => new ProtocolResponse
            {
                RequestId = req.RequestId,
                Ok = true,
                Payload = _runMode.GetMetrics(),
            },
            "batch" => HandleBatch(req),
            _ => Error(req.RequestId, "UNKNOWN_MESSAGE", $"Unknown request type '{req.Type}'."),
        };
    }

    private ProtocolResponse HandleGetState(ProtocolRequest req)
    {
        string scope = req.Payload.ValueKind == JsonValueKind.Object && req.Payload.TryGetProperty("scope", out var sEl)
            ? (sEl.GetString() ?? "compact")
            : "compact";
        return new ProtocolResponse
        {
            RequestId = req.RequestId,
            Ok = true,
            Payload = _stateExtractor.Extract(scope),
        };
    }

    private ProtocolResponse HandlePause(ProtocolRequest req)
    {
        _runMode.Pause();
        _server.EnqueueEvent("paused", _runMode.LogicTicksTotal);
        return new ProtocolResponse { RequestId = req.RequestId, Ok = true, Payload = _runMode.GetMetrics() };
    }

    private ProtocolResponse HandleResume(ProtocolRequest req)
    {
        _runMode.Resume();
        _server.EnqueueEvent("resumed", _runMode.LogicTicksTotal);
        return new ProtocolResponse { RequestId = req.RequestId, Ok = true, Payload = _runMode.GetMetrics() };
    }

    private ProtocolResponse HandleStep(ProtocolRequest req)
    {
        int n = req.Payload.ValueKind == JsonValueKind.Object && req.Payload.TryGetProperty("ticks", out var tEl) && tEl.TryGetInt32(out int v)
            ? v : 1;
        _runMode.RequestSteps(n);
        return new ProtocolResponse
        {
            RequestId = req.RequestId,
            Ok = true,
            Payload = new Dictionary<string, object?> { ["queued_ticks"] = n, ["metrics"] = _runMode.GetMetrics() },
        };
    }

    private ProtocolResponse HandleSetMode(ProtocolRequest req)
    {
        string mode = req.Payload.ValueKind == JsonValueKind.Object && req.Payload.TryGetProperty("mode", out var mEl) ? (mEl.GetString() ?? "realtime") : "realtime";
        int speed = req.Payload.ValueKind == JsonValueKind.Object && req.Payload.TryGetProperty("speed_multiplier", out var sEl) && sEl.TryGetInt32(out int sv) ? sv : 1;
        int skip = req.Payload.ValueKind == JsonValueKind.Object && req.Payload.TryGetProperty("skip_draw_every_n", out var kEl) && kEl.TryGetInt32(out int kv) ? kv : 0;
        _runMode.SetMode(mode, speed, skip);
        _server.EnqueueEvent("mode_changed", _runMode.LogicTicksTotal, new { mode, speed, skip });
        return new ProtocolResponse { RequestId = req.RequestId, Ok = true, Payload = _runMode.GetMetrics() };
    }

    private ProtocolResponse HandleAdminReset(ProtocolRequest req)
    {
        if (!_config.PrivilegedChannelEnabled)
            return Error(req.RequestId, "PRIVILEGED_DISABLED", "Privileged reset requires PrivilegedChannelEnabled=true in config.json.");

        if (!_saveGuard.IsCurrentSaveIsolated(out string reason))
            return Error(req.RequestId, "SAVE_GUARD_BLOCKED", reason);

        string scenario = req.Payload.ValueKind == JsonValueKind.Object && req.Payload.TryGetProperty("scenario", out var sEl)
            ? (sEl.GetString() ?? "default")
            : "default";

        if (!_saveGuard.TryCopyScenario(scenario, out string folder, out string msg))
            return Error(req.RequestId, "RESET_FAILED", msg);

        _server.EnqueueEvent("reset_staged", _runMode.LogicTicksTotal, new { scenario, folder });
        return new ProtocolResponse
        {
            RequestId = req.RequestId,
            Ok = true,
            Payload = new Dictionary<string, object?> { ["scenario"] = scenario, ["staged_folder"] = folder, ["message"] = msg },
        };
    }

    private ProtocolResponse HandleAdmin(ProtocolRequest req)
    {
        if (!_config.PrivilegedChannelEnabled)
            return Error(req.RequestId, "PRIVILEGED_DISABLED", "Privileged admin channel is disabled.");

        return HandleAdminReset(req);
    }

    private ProtocolResponse HandleBatch(ProtocolRequest req)
    {
        var results = new List<ProtocolResponse>();
        if (req.Payload.ValueKind == JsonValueKind.Object && req.Payload.TryGetProperty("requests", out var arr) && arr.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in arr.EnumerateArray())
            {
                var sub = item.Deserialize<ProtocolRequest>();
                if (sub != null)
                    results.Add(HandleRequest(sub));
            }
        }
        return new ProtocolResponse
        {
            RequestId = req.RequestId,
            Ok = true,
            Payload = new Dictionary<string, object?> { ["responses"] = results },
        };
    }

    private static bool IsVersionCompatible(string remote)
    {
        var r = remote.Split('.');
        var l = ProtocolConstants.Version.Split('.');
        return r.Length >= 2 && l.Length >= 2 && r[0] == l[0] && r[1] == l[1];
    }

    private static ProtocolResponse Error(string reqId, string code, string msg) => new()
    {
        RequestId = reqId,
        Ok = false,
        ErrorCode = code,
        ErrorMessage = msg,
    };

    protected override void Dispose(bool disposing)
    {
        if (disposing)
            _server?.Dispose();
        base.Dispose(disposing);
    }
}
