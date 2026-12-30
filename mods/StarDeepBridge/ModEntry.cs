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
    private Farmer? _labFarmer;
    private bool _adminLocked = false;

    public override void Entry(IModHelper helper)
    {
        _config = helper.ReadConfig<BridgeConfig>();
        _runMode = new RunModeController(_config, Monitor);
        _saveGuard = new SaveIsolationGuard(_config, Monitor);
        _saveGuard.ApplySaveRedirectPatch(ModManifest.UniqueID);
        _stateExtractor = new StateExtractor(_config, _runMode);
        _actionExecutor = new ActionExecutor();
        _runMode.SetActionExecutor(_actionExecutor);
        _server = new TcpBridgeServer(_config, Monitor, HandleRequest);
        _stateExtractor.SetRuntimeProviders(() => _server.EventSeq, () => _adminLocked);
        _runMode.SetPausedPump(() => _server.DrainMainThreadQueue());

        helper.Events.GameLoop.GameLaunched += OnGameLaunched;
        helper.Events.GameLoop.UpdateTicking += OnUpdateTicking;
        helper.Events.GameLoop.UpdateTicked += OnUpdateTicked;
        helper.Events.GameLoop.SaveLoaded += (_, _) => _server.EnqueueEvent("save_loaded", _runMode.LogicTicksTotal, new { save = Constants.SaveFolderName, day = Game1.dayOfMonth, season = Game1.currentSeason, year = Game1.year });
        helper.Events.GameLoop.Saving += (_, _) => _server.EnqueueEvent("saving", _runMode.LogicTicksTotal, new { save = Constants.SaveFolderName, day = Game1.dayOfMonth, season = Game1.currentSeason, year = Game1.year });
        helper.Events.GameLoop.Saved += (_, _) => _server.EnqueueEvent("saved", _runMode.LogicTicksTotal, new { save = Constants.SaveFolderName, day = Game1.dayOfMonth, season = Game1.currentSeason, year = Game1.year });
        helper.Events.GameLoop.ReturnedToTitle += (_, _) => _server.EnqueueEvent("returned_to_title", _runMode.LogicTicksTotal);
        helper.Events.GameLoop.DayStarted += (_, _) => _server.EnqueueEvent("day_started", _runMode.LogicTicksTotal, new { day = Game1.dayOfMonth, season = Game1.currentSeason, year = Game1.year, days_played = (int)Game1.stats.DaysPlayed, money = Game1.player?.Money, weather = StateExtractor.GetWeatherName() });
        helper.Events.GameLoop.DayEnding += (_, _) => _server.EnqueueEvent("day_ending", _runMode.LogicTicksTotal, new { day = Game1.dayOfMonth, season = Game1.currentSeason, year = Game1.year, days_played = (int)Game1.stats.DaysPlayed, money = Game1.player?.Money });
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
        _actionExecutor.OnTickBegin();
    }

    private void OnUpdateTicked(object? sender, UpdateTickedEventArgs e)
    {
        _actionExecutor.OnTickEnd();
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
                    ["privileged_channel_enabled"] = _config.PrivilegedChannelEnabled && !_adminLocked,
                    ["admin_locked"] = _adminLocked,
                    ["save_isolated"] = _saveGuard.IsCurrentSaveIsolated(out string reason),
                    ["save_guard_reason"] = reason,
                    ["effective_saves_dir"] = StardewValley.Program.GetSavesFolder(),
                    ["run_mode"] = _runMode.Mode,
                },
            },
            "get_state" => HandleGetState(req),
            "get_full_map" => new ProtocolResponse
            {
                RequestId = req.RequestId,
                Ok = true,
                Payload = _stateExtractor.ExtractFullMap(),
            },
            "submit_action" => new ProtocolResponse
            {
                RequestId = req.RequestId,
                Ok = true,
                Payload = _actionExecutor.Execute(req.Payload),
            },
            "pause" => HandlePause(req),
            "resume" => HandleResume(req),
            "step" => HandleStep(req),
            "step_until_event" => HandleStepUntilEvent(req),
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

    private ProtocolResponse HandleStepUntilEvent(ProtocolRequest req)
    {
        var p = req.Payload;
        int maxTicks = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("max_ticks", out var mtEl) && mtEl.TryGetInt32(out int mv) ? mv : 600;
        int targetTime = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("target_time_of_day", out var ttEl) && ttEl.TryGetInt32(out int tv) ? tv : -1;
        bool includeState = !(p.ValueKind == JsonValueKind.Object && p.TryGetProperty("include_state", out var isEl) && isEl.ValueKind == JsonValueKind.False);
        string scope = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("scope", out var scEl) ? (scEl.GetString() ?? "farming") : "farming";
        bool suppressDraw = !(p.ValueKind == JsonValueKind.Object && p.TryGetProperty("suppress_draw", out var sdEl) && sdEl.ValueKind == JsonValueKind.False);

        var stopOn = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        if (p.ValueKind == JsonValueKind.Object && p.TryGetProperty("stop_on", out var soEl) && soEl.ValueKind == JsonValueKind.Array)
        {
            foreach (var item in soEl.EnumerateArray())
            {
                string? s = item.GetString();
                if (!string.IsNullOrEmpty(s)) stopOn.Add(s);
            }
        }
        string startLoc = Game1.player?.currentLocation?.NameOrUniqueName ?? "";
        string startMenu = Game1.activeClickableMenu?.GetType().Name ?? "";
        bool startEvent = Game1.eventUp;
        var startPos = Game1.player?.Position ?? Microsoft.Xna.Framework.Vector2.Zero;
        int stalledTicks = 0;

        string? CheckStop()
        {
            var who = Game1.player;
            if (who == null) return "no_player";
            string curLoc = who.currentLocation?.NameOrUniqueName ?? "";
            string curMenu = Game1.activeClickableMenu?.GetType().Name ?? "";
            if (stopOn.Contains("location_changed") && curLoc != startLoc) return "location_changed";
            if (stopOn.Contains("fade_to_black") && Game1.globalFade) return "fade_to_black";
            if (stopOn.Contains("event_up") && Game1.eventUp && !startEvent) return "event_up";
            if (stopOn.Contains("menu_changed") && curMenu != startMenu) return $"menu_changed:{curMenu}";
            if (stopOn.Contains("menu_open") && Game1.activeClickableMenu != null) return $"menu_open:{curMenu}";
            if (targetTime >= 0 && Game1.timeOfDay >= targetTime) return "target_time_reached";
            if (stopOn.Contains("player_idle") && !who.UsingTool && who.CanMove) return "player_idle";
            if (stopOn.Contains("day_changed") && Game1.stats != null && (int)Game1.stats.DaysPlayed > 0)
            {
                // checked by caller via days_played
            }
            if (who.CurrentTool is StardewValley.Tools.FishingRod rod)
            {
                bool reeling = Game1.activeClickableMenu is StardewValley.Menus.BobberBar;
                if (stopOn.Contains("fishing_reeling") && reeling)
                    return "fishing_reeling";
                if (stopOn.Contains("fishing_bite") && (rod.isNibbling || rod.hit || reeling))
                    return reeling ? "fishing_reeling" : (rod.hit ? "fishing_hit" : "fishing_bite");
                if (stopOn.Contains("fishing_caught") && rod.fishCaught) return "fishing_caught";
                if (stopOn.Contains("fishing_inactive") && !rod.isFishing && !rod.isCasting && !rod.isTimingCast && !rod.castedButBobberStillInAir && !rod.hit && !rod.fishCaught && !reeling)
                    return "fishing_inactive";
                if (stopOn.Contains("fishing_landed") && rod.isFishing && !rod.castedButBobberStillInAir)
                    return "fishing_landed";
            }
            else if (stopOn.Contains("fishing_inactive"))
            {
                return "fishing_inactive";
            }
            if (stopOn.Contains("stalled"))
            {
                float d = (who.Position - startPos).Length();
                if (d < 0.5f) stalledTicks++;
                else { stalledTicks = 0; startPos = who.Position; }
                if (stalledTicks >= 8) return "stalled";
            }
            return null;
        }

        var stepRes = _runMode.StepUntilEvent(
            maxTicks,
            CheckStop,
            beforeEachTick: () => _actionExecutor.OnTickBegin(),
            afterEachTick: () => _actionExecutor.OnTickEnd(),
            suppressDraw: suppressDraw
        );
        if (includeState)
            stepRes["state"] = _stateExtractor.Extract(scope);
        stepRes["metrics"] = _runMode.GetMetrics();
        return new ProtocolResponse { RequestId = req.RequestId, Ok = true, Payload = stepRes };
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
        if (!_config.PrivilegedChannelEnabled || _adminLocked)
            return Error(req.RequestId, _adminLocked ? "ADMIN_LOCKED" : "PRIVILEGED_DISABLED", "Privileged reset requires unlocked PrivilegedChannelEnabled=true in config.json.");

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
        if (!_config.PrivilegedChannelEnabled || _adminLocked)
            return Error(req.RequestId, _adminLocked ? "ADMIN_LOCKED" : "PRIVILEGED_DISABLED", "Privileged admin channel is disabled or locked.");

        if (!_saveGuard.IsCurrentSaveIsolated(out string guardReason))
            return Error(req.RequestId, "SAVE_GUARD_BLOCKED", guardReason);

        string cmdType = req.Payload.ValueKind == JsonValueKind.Object && req.Payload.TryGetProperty("command_type", out var ctEl)
            ? (ctEl.GetString() ?? "").Trim().ToLowerInvariant()
            : "reset";
        JsonElement p = req.Payload.ValueKind == JsonValueKind.Object && req.Payload.TryGetProperty("params", out var pEl)
            ? pEl
            : default;

        switch (cmdType)
        {
            case "reset":
                return HandleAdminReset(req);

            case "new_game":
            {
                string farmerName = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("farmer_name", out var fnEl) ? (fnEl.GetString() ?? "StarDeep") : "StarDeep";
                string farmName = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("farm_name", out var faEl) ? (faEl.GetString() ?? "DeepLab") : "DeepLab";
                Game1.player.Name = farmerName;
                Game1.player.displayName = farmerName;
                Game1.player.favoriteThing.Value = "Science";
                Game1.player.farmName.Value = farmName;
                Game1.whichFarm = 0;
                Game1.game1.loadForNewGame(false);
                _labFarmer = Game1.player;
                if (Game1.activeClickableMenu is StardewValley.Menus.TitleMenu tm)
                {
                    tm.createdNewCharacter(skipIntro: true);
                }
                else
                {
                    Game1.exitActiveMenu();
                }
                _runMode.Resume();
                return new ProtocolResponse
                {
                    RequestId = req.RequestId,
                    Ok = true,
                    Payload = new Dictionary<string, object?>
                    {
                        ["started"] = true,
                        ["farmer"] = farmerName,
                        ["farm"] = farmName,
                        ["effective_saves_dir"] = StardewValley.Program.GetSavesFolder(),
                    },
                };
            }

            case "lock_admin":
            {
                _adminLocked = true;
                _server.EnqueueEvent("admin_locked", _runMode.LogicTicksTotal);
                return new ProtocolResponse
                {
                    RequestId = req.RequestId,
                    Ok = true,
                    Payload = new Dictionary<string, object?> { ["admin_locked"] = true },
                };
            }

            case "load_save":
            {
                string folder = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("folder", out var fEl) ? (fEl.GetString() ?? "") : "";
                if (string.IsNullOrWhiteSpace(folder) || !System.Text.RegularExpressions.Regex.IsMatch(folder, "^[A-Za-z0-9_-]+$"))
                    return Error(req.RequestId, "INVALID_FOLDER", "folder must match ^[A-Za-z0-9_-]+$ with no path separators.");
                string savesDir = Path.GetFullPath(StardewValley.Program.GetSavesFolder());
                string fullTarget = Path.GetFullPath(Path.Combine(savesDir, folder));
                if (!string.Equals(Path.GetDirectoryName(fullTarget), savesDir.TrimEnd(Path.DirectorySeparatorChar, Path.AltDirectorySeparatorChar), StringComparison.OrdinalIgnoreCase)
                    || !Directory.Exists(fullTarget))
                    return Error(req.RequestId, "MISSING_FOLDER", $"Isolated save folder '{folder}' not found in '{savesDir}'.");
                SaveGame.Load(folder);
                if (Game1.activeClickableMenu is StardewValley.Menus.TitleMenu)
                    Game1.exitActiveMenu();
                _runMode.Resume();
                return new ProtocolResponse
                {
                    RequestId = req.RequestId,
                    Ok = true,
                    Payload = new Dictionary<string, object?> { ["loading"] = folder, ["effective_saves_dir"] = savesDir },
                };
            }

            case "snapshot_save":
            {
                if (!Context.IsWorldReady)
                    return Error(req.RequestId, "WORLD_NOT_READY", "Cannot save before world is ready.");
                string name = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("scenario", out var sEl) ? (sEl.GetString() ?? "phase0_base") : "phase0_base";
                var saver = SaveGame.Save();
                while (saver.MoveNext()) { }
                string savesDir = StardewValley.Program.GetSavesFolder();
                string activeFolder = Path.Combine(savesDir, Constants.SaveFolderName ?? "");
                if (!string.IsNullOrWhiteSpace(Constants.SaveFolderName) && Directory.Exists(activeFolder))
                {
                    string isolatedRoot = !string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("STARDEEP_SAVES_DIR"))
                        ? Environment.GetEnvironmentVariable("STARDEEP_SAVES_DIR")!
                        : _config.IsolatedSavesDir;
                    string snapDir = Path.Combine(isolatedRoot, "scenarios", name);
                    if (Directory.Exists(snapDir)) Directory.Delete(snapDir, recursive: true);
                    CopyDirectoryRecursive(activeFolder, snapDir);
                }
                return new ProtocolResponse
                {
                    RequestId = req.RequestId,
                    Ok = true,
                    Payload = new Dictionary<string, object?>
                    {
                        ["saved"] = true,
                        ["save_folder"] = Constants.SaveFolderName,
                        ["scenario"] = name,
                    },
                };
            }

            case "open_bobber_calibration":
            {
                if (!Context.IsWorldReady)
                    return Error(req.RequestId, "WORLD_NOT_READY", "World must be ready to open BobberBar calibration.");
                string fishId = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("fish_id", out var fEl) ? (fEl.GetString() ?? "145") : "145"; // 145 = Sunfish
                float fishSize = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("fish_size", out var szEl) && szEl.TryGetSingle(out float sz) ? sz : 15f;
                int fishingLevel = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("fishing_level", out var lvEl) && lvEl.TryGetInt32(out int lv) ? Math.Clamp(lv, 0, 10) : -1;
                if (fishingLevel >= 0)
                    Game1.player.fishingLevel.Value = fishingLevel;
                // Only the isolated calibration harness may simulate an existing catch.
                // An empty collection grants first-catch protection (no progress loss).
                if (p.TryGetProperty("post_tutorial", out var post) && post.GetBoolean()
                    && Game1.player.fishCaught.Length == 0)
                    Game1.player.fishCaught["(O)142"] = new[] { 1, 15 };
                var bar = new StardewValley.Menus.BobberBar(fishId, fishSize, false, new List<string>(), "", false, "", false);
                Game1.activeClickableMenu = bar;
                return new ProtocolResponse
                {
                    RequestId = req.RequestId,
                    Ok = true,
                    Payload = new Dictionary<string, object?>
                    {
                        ["opened"] = true,
                        ["post_tutorial"] = Game1.player.fishCaught.Length > 0,
                        ["fish_id"] = fishId,
                        ["fish_size"] = fishSize,
                        ["fishing_level"] = Game1.player.FishingLevel,
                    },
                };
            }

            case "advance_to_next_day":
            {
                if (!Context.IsWorldReady)
                    return Error(req.RequestId, "WORLD_NOT_READY", "World must be ready.");
                Game1.newDay = true;
                return new ProtocolResponse
                {
                    RequestId = req.RequestId,
                    Ok = true,
                    Payload = new Dictionary<string, object?>
                    {
                        ["triggered"] = true,
                        ["day_before"] = Game1.dayOfMonth,
                        ["season_before"] = Game1.currentSeason,
                    },
                };
            }

            case "prepare_farm_trial":
            {
                // Disposable new-game lab only. Never invoked by the skill or during a trial.
                if (!Context.IsWorldReady || Game1.player != _labFarmer || !_runMode.Paused
                    || Game1.year != 1 || Game1.currentSeason != "spring" || Game1.dayOfMonth != 1
                    || Game1.player.UsingTool || Game1.activeClickableMenu != null)
                    return Error(req.RequestId, "INVALID_SCENARIO", "Requires a paused fresh spring lab.");
                var farm = Game1.getFarm();
                var who = Game1.player;
                if (who.currentLocation != farm)
                {
                    Game1.warpFarmer("Farm", 58, 22, 0);
                    return new ProtocolResponse { RequestId = req.RequestId, Ok = true, Payload = new { stage = "entering" } };
                }
                bool pond = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("pond", out var lab) && lab.GetBoolean();
                bool d14 = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("d14", out var d14El) && d14El.GetBoolean();
                int clearedObjects = 0;
                int clearedClumps = 0;
                int sx = 58, sy = 22, water = 40, stamina = who.MaxStamina;
                if (pond)
                {
                    sx = p.GetProperty("x").GetInt32();
                    sy = p.GetProperty("y").GetInt32();
                    water = p.GetProperty("water").GetInt32();
                    stamina = p.GetProperty("stamina").GetInt32();
                    if (sx < 62 || sx > 69 || sy < 28 || sy > 32 || sx == 65
                        || water < 0 || water > 40 || stamina < 4 || stamina > who.MaxStamina)
                        return Error(req.RequestId, "INVALID_SCENARIO", "Invalid pond fixture.");
                    var area = new Microsoft.Xna.Framework.Rectangle(61 * 64, 26 * 64, 9 * 64, 8 * 64);
                    foreach (var clump in farm.resourceClumps.Where(c => c.getBoundingBox().Intersects(area)).ToList())
                    {
                        farm.resourceClumps.Remove(clump);
                        clearedClumps++;
                    }
                }
                if (d14)
                {
                    // One-time pre-handoff corridor clearing between 4-plot patch, FarmHouse door, and Shipping Bin.
                    var area = new Microsoft.Xna.Framework.Rectangle(54 * 64, 13 * 64, 21 * 64, 13 * 64);
                    foreach (var clump in farm.resourceClumps.Where(c => c.getBoundingBox().Intersects(area)).ToList())
                    {
                        farm.resourceClumps.Remove(clump);
                        clearedClumps++;
                    }
                    for (int x = 54; x <= 74; x++)
                    for (int y = 13; y <= 25; y++)
                    {
                        var tile = new Microsoft.Xna.Framework.Vector2(x, y);
                        if (farm.objects.ContainsKey(tile))
                        {
                            farm.objects.Remove(tile);
                            clearedObjects++;
                        }
                        if (farm.terrainFeatures.TryGetValue(tile, out var tf) && tf is StardewValley.TerrainFeatures.Tree or StardewValley.TerrainFeatures.Grass or StardewValley.TerrainFeatures.HoeDirt)
                        {
                            farm.terrainFeatures.Remove(tile);
                            clearedObjects++;
                        }
                    }
                }
                for (int x = pond ? 61 : 53; x <= (pond ? 69 : 63); x++)
                for (int y = pond ? 26 : 18; y <= (pond ? 33 : 27); y++)
                {
                    var tile = new Microsoft.Xna.Framework.Vector2(x, y);
                    if (farm.objects.Remove(tile)) clearedObjects++;
                    farm.terrainFeatures.Remove(tile);
                }
                who.Halt();
                // setTileLocation preserves subpixel offsets from the preceding walk.
                who.Position = new Microsoft.Xna.Framework.Vector2(sx * 64, sy * 64 + 16);
                who.faceDirection(0);
                who.Stamina = stamina;
                who.Items[6] = ItemRegistry.Create("(O)472", 15);
                if (pond)
                {
                    who.Items[7] = ItemRegistry.Create("(O)475", 15);
                    who.Items[8] = ItemRegistry.Create("(O)477", 15);
                    who.Items[9] = ItemRegistry.Create("(O)474", 15);
                    if (p.GetProperty("rocks").GetBoolean())
                    {
                        for (int y = 29; y <= 31; y++)
                        {
                            var tile = new Microsoft.Xna.Framework.Vector2(65, y);
                            var stone = ItemRegistry.Create<StardewValley.Object>("(O)343");
                            stone.TileLocation = tile;
                            farm.objects[tile] = stone;
                        }
                    }
                }
                who.CurrentToolIndex = 0;
                foreach (var can in who.Items.OfType<StardewValley.Tools.WateringCan>())
                    can.WaterLeft = water;
                Game1.timeOfDay = 600;
                Game1.gameTimeInterval = 0;
                return new ProtocolResponse
                {
                    RequestId = req.RequestId,
                    Ok = true,
                    Payload = new { stage = "ready", cleared_objects = clearedObjects, cleared_clumps = clearedClumps },
                };
            }

            case "probe_seed_shop":
            {
                if (!Context.IsWorldReady || Game1.year != 1 || Game1.dayOfMonth != 1 || !_runMode.Paused)
                    return Error(req.RequestId, "INVALID_SCENARIO", "Use a paused isolated first-day lab.");
                // Query the game's normal stock builder. No purchases or clock advances.
                var original = Game1.season;
                var prices = new Dictionary<string, object?>();
                try
                {
                    foreach (var season in new[] { Season.Spring, Season.Summer, Season.Fall, Season.Winter })
                    {
                        Game1.season = season;
                        var stock = StardewValley.Internal.ShopBuilder.GetShopStock("SeedShop");
                        prices[Game1.currentSeason] = stock
                            .Where(pair => pair.Key is Item item && Game1.cropData.ContainsKey(item.ItemId)
                                && pair.Value.TradeItem == null && pair.Value.Stock > 0)
                            .ToDictionary(pair => ((Item)pair.Key).ItemId, pair => pair.Value.Price);
                    }
                }
                finally
                {
                    Game1.season = original;
                }
                return new ProtocolResponse { RequestId = req.RequestId, Ok = true, Payload = prices };
            }

            case "dump_game_data":
            {
                // Exports real SDV 1.6.15 Data dictionaries (crops, fish, objects count) for KnowledgeBase grounding.
                var cropsDict = Game1.cropData.ToDictionary(
                    kv => kv.Key,
                    kv => new Dictionary<string, object?>
                    {
                        ["harvest_item_id"] = kv.Value.HarvestItemId,
                        ["seasons"] = kv.Value.Seasons.Select(s => s.ToString().ToLowerInvariant()).ToList(),
                        ["days_in_phase"] = kv.Value.DaysInPhase,
                        ["regrow_days"] = kv.Value.RegrowDays,
                        ["harvest_min_stack"] = kv.Value.HarvestMinStack,
                        ["harvest_max_stack"] = kv.Value.HarvestMaxStack,
                    }
                );
                var fishRaw = DataLoader.Fish(Game1.content);
                var objectsDict = Game1.objectData.ToDictionary(
                    kv => kv.Key,
                    kv => new Dictionary<string, object?>
                    {
                        ["name"] = kv.Value.Name,
                        ["display_name"] = kv.Value.DisplayName,
                        ["type"] = kv.Value.Type,
                        ["category"] = kv.Value.Category,
                        ["price"] = kv.Value.Price,
                        ["edibility"] = kv.Value.Edibility,
                    }
                );
                var targetPath = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("output_path", out var opEl)
                    ? (opEl.GetString() ?? "")
                    : "";
                var dump = new Dictionary<string, object?>
                {
                    ["game_version"] = Game1.version,
                    ["smapi_version"] = Constants.ApiVersion.ToString(),
                    ["crops_count"] = cropsDict.Count,
                    ["fish_count"] = fishRaw.Count,
                    ["objects_count"] = objectsDict.Count,
                    ["crops"] = cropsDict,
                    ["fish_raw"] = fishRaw,
                    ["objects"] = objectsDict,
                };
                if (!string.IsNullOrWhiteSpace(targetPath))
                {
                    Directory.CreateDirectory(Path.GetDirectoryName(targetPath)!);
                    File.WriteAllText(targetPath, JsonSerializer.Serialize(dump));
                }
                return new ProtocolResponse
                {
                    RequestId = req.RequestId,
                    Ok = true,
                    Payload = new Dictionary<string, object?>
                    {
                        ["exported"] = !string.IsNullOrWhiteSpace(targetPath),
                        ["output_path"] = targetPath,
                        ["crops_count"] = cropsDict.Count,
                        ["fish_count"] = fishRaw.Count,
                        ["objects_count"] = objectsDict.Count,
                    },
                };
            }

            case "set_fishing_hold_override":
            {
                // Keep legal hold_reel active cleanly; only used to mirror input inside calibration
                bool hold = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("hold", out var hEl) && hEl.GetBoolean();
                _actionExecutor.SetHoldReel(hold);
                return new ProtocolResponse
                {
                    RequestId = req.RequestId,
                    Ok = true,
                    Payload = new Dictionary<string, object?> { ["hold"] = hold },
                };
            }

            default:
                return Error(req.RequestId, "UNKNOWN_ADMIN_COMMAND", $"Unknown admin command '{cmdType}'.");
        }
    }

    private static void CopyDirectoryRecursive(string sourceDir, string destDir)
    {
        Directory.CreateDirectory(destDir);
        foreach (string file in Directory.GetFiles(sourceDir))
            File.Copy(file, Path.Combine(destDir, Path.GetFileName(file)), overwrite: true);
        foreach (string dir in Directory.GetDirectories(sourceDir))
            CopyDirectoryRecursive(dir, Path.Combine(destDir, Path.GetFileName(dir)));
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
