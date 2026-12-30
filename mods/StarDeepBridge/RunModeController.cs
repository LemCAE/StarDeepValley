using HarmonyLib;
using Microsoft.Xna.Framework;
using StardewModdingAPI;
using StardewValley;

namespace StarDeepBridge;

/// <summary>
/// Controls Realtime, Step, FastForward, and Turbo execution modes.
/// Uses fixed dt (1/60s) sub-stepping to preserve game physics and RNG sequence.
/// </summary>
public sealed class RunModeController
{
    private static RunModeController? _instance;
    private readonly IMonitor _monitor;
    private readonly BridgeConfig _config;
    private Harmony? _harmony;
    private Action? _onPausedPump;

    private string _mode = "realtime";
    private int _speedMultiplier = 1;
    private int _skipDrawEveryN = 0; // 0 = draw all, >0 = draw 1 in N frames, -1 = skip all
    private bool _paused = false;
    private int _pendingSteps = 0;
    private bool _stepExecutedThisFrame = false;
    private bool _inSubStep = false;
    private bool _inDrawSkip = false;
    private long _drawCounter = 0;
    private long _logicTicksTotal = 0;
    private long _drawnFramesTotal = 0;
    private long _skippedFramesTotal = 0;
    private TimeSpan _lastTotalGameTime = TimeSpan.Zero;
    private DateTime _metricsStartUtc = DateTime.UtcNow;
    private long _metricsStartTicks = 0;

    private static readonly TimeSpan FixedStep = TimeSpan.FromTicks(166_667); // ~16.6667ms (60 TPS)
    private static Action<Game1, GameTime>? _updateDelegate;
    private bool _savedVsync = true;
    private bool _vsyncOverridden = false;
    private bool _useSuppressDraw = true;

    public RunModeController(BridgeConfig config, IMonitor monitor)
    {
        _config = config;
        _monitor = monitor;
        _instance = this;
        SetMode(config.DefaultMode, config.SpeedMultiplier, config.SkipDrawEveryN);
    }

    public string Mode => _mode;
    public int SpeedMultiplier => _speedMultiplier;
    public int SkipDrawEveryN => _skipDrawEveryN;
    public bool Paused => _paused;
    public int PendingSteps => _pendingSteps;
    public long LogicTicksTotal => _logicTicksTotal;
    public long DrawnFramesTotal => _drawnFramesTotal;
    public long SkippedFramesTotal => _skippedFramesTotal;
    public bool HarmonyApplied { get; private set; }
    public bool RunInBackground => _config.RunInBackground;

    public void EnforceBackgroundRunning()
    {
        if (!_config.RunInBackground)
            return;

        try
        {
            if (Game1.options != null && Game1.options.pauseWhenOutOfFocus)
                Game1.options.pauseWhenOutOfFocus = false;
            if (GameRunner.instance != null && GameRunner.instance.InactiveSleepTime != TimeSpan.Zero)
                GameRunner.instance.InactiveSleepTime = TimeSpan.Zero;
        }
        catch
        {
            // Options or GameRunner may not be initialized yet during earliest startup.
        }
    }

    public void SetPausedPump(Action callback) => _onPausedPump = callback;

    public void ApplyHarmonyPatches(string harmonyId)
    {
        if (!_config.EnableHarmonyPatches)
        {
            _monitor.Log("Harmony patches disabled via config; Step/Turbo Draw skipping will be limited.", LogLevel.Info);
            return;
        }

        try
        {
            _harmony = new Harmony(harmonyId);
            var updateMethod = AccessTools.Method(typeof(Game1), "_update", new[] { typeof(GameTime) });
            var drawMethod = AccessTools.Method(typeof(Game1), "_draw", new[] { typeof(GameTime), typeof(Microsoft.Xna.Framework.Graphics.RenderTarget2D) });
            var controlInput = AccessTools.Method(typeof(Game1), "UpdateControlInput", new[] { typeof(GameTime) });
            if (controlInput != null)
            {
                _harmony.Patch(
                    controlInput,
                    prefix: new HarmonyMethod(typeof(RunModeController), nameof(UpdateControlInputPrefix))
                );
            }

            if (updateMethod != null)
            {
                _updateDelegate = (Action<Game1, GameTime>)Delegate.CreateDelegate(typeof(Action<Game1, GameTime>), updateMethod);
                _harmony.Patch(
                    updateMethod,
                    prefix: new HarmonyMethod(typeof(RunModeController), nameof(UpdatePrefix)),
                    postfix: new HarmonyMethod(typeof(RunModeController), nameof(UpdatePostfix))
                );
            }
            else
            {
                _monitor.Log("Could not locate Game1._update(GameTime); Step gating unavailable.", LogLevel.Warn);
            }

            // Inject legal hold_reel state directly into BobberBar's input polling cleanly.
            var bobberUpdate = AccessTools.Method(typeof(StardewValley.Menus.BobberBar), "update", new[] { typeof(GameTime) });
            if (bobberUpdate != null)
            {
                _harmony.Patch(
                    bobberUpdate,
                    prefix: new HarmonyMethod(typeof(RunModeController), nameof(BobberBarUpdatePrefix)),
                    postfix: new HarmonyMethod(typeof(RunModeController), nameof(BobberBarUpdatePostfix))
                );
            }
            var rodTick = AccessTools.Method(typeof(StardewValley.Tools.FishingRod), "tickUpdate", new[] { typeof(GameTime), typeof(Farmer) });
            if (rodTick != null)
            {
                _harmony.Patch(
                    rodTick,
                    prefix: new HarmonyMethod(typeof(RunModeController), nameof(RodTickPrefix)),
                    postfix: new HarmonyMethod(typeof(RunModeController), nameof(RodTickPostfix))
                );
            }
            var keysDown = AccessTools.Method(
                typeof(Game1),
                nameof(Game1.isOneOfTheseKeysDown),
                new[] { typeof(Microsoft.Xna.Framework.Input.KeyboardState), typeof(InputButton[]) }
            );
            if (keysDown != null)
            {
                _harmony.Patch(keysDown, postfix: new HarmonyMethod(typeof(RunModeController), nameof(IsOneOfTheseKeysDownPostfix)));
            }
            var keysUp = AccessTools.Method(
                typeof(Game1),
                nameof(Game1.areAllOfTheseKeysUp),
                new[] { typeof(Microsoft.Xna.Framework.Input.KeyboardState), typeof(InputButton[]) }
            );
            if (keysUp != null)
            {
                _harmony.Patch(keysUp, postfix: new HarmonyMethod(typeof(RunModeController), nameof(AreAllOfTheseKeysUpPostfix)));
            }

            if (drawMethod != null)
            {
                _harmony.Patch(
                    drawMethod,
                    prefix: new HarmonyMethod(typeof(RunModeController), nameof(DrawPrefix))
                );
            }
            else
            {
                _monitor.Log("Could not locate Game1._draw; Turbo draw-skipping unavailable.", LogLevel.Warn);
            }

            HarmonyApplied = updateMethod != null;
            _monitor.Log($"Harmony patches applied (update={updateMethod != null}, draw={drawMethod != null}).", LogLevel.Info);
        }
        catch (Exception ex)
        {
            HarmonyApplied = false;
            _monitor.Log($"Failed to apply Harmony patches: {ex}", LogLevel.Error);
        }
    }

    public void SetMode(string mode, int speedMultiplier = 1, int skipDrawEveryN = 0)
    {
        string normalized = mode.Trim().ToLowerInvariant();
        if (normalized is not ("realtime" or "step" or "fast_forward" or "turbo"))
            normalized = "realtime";

        _mode = normalized;
        _speedMultiplier = Math.Clamp(speedMultiplier, 1, 512);
        _skipDrawEveryN = skipDrawEveryN;

        if (_mode == "step")
        {
            _paused = true;
            _pendingSteps = 0;
        }
        else if (_mode == "realtime")
        {
            _paused = false;
            _pendingSteps = 0;
            _speedMultiplier = 1;
            _skipDrawEveryN = 0;
        }
        else if (_mode == "turbo" && _skipDrawEveryN == 0)
        {
            _skipDrawEveryN = 10; // default draw 1 in 10 frames in turbo
            if (_speedMultiplier < 4)
                _speedMultiplier = 4;
            _paused = false;
        }
        else if (_mode == "fast_forward")
        {
            _paused = false;
            if (_speedMultiplier < 2)
                _speedMultiplier = 2;
        }

        try
        {
            // Opt-in headless Step still gates each logic tick at FixedStep.
            bool uncapped = _mode == "turbo" || (_mode == "step" && _skipDrawEveryN < 0);
            if (Game1.game1 != null)
            {
                Game1.game1.IsFixedTimeStep = !uncapped;
                if (!uncapped)
                    Game1.game1.TargetElapsedTime = FixedStep;
            }
            if (Game1.graphics != null)
            {
                if (uncapped)
                {
                    if (!_vsyncOverridden)
                    {
                        _savedVsync = Game1.graphics.SynchronizeWithVerticalRetrace;
                        _vsyncOverridden = true;
                    }
                    if (Game1.graphics.SynchronizeWithVerticalRetrace)
                    {
                        Game1.graphics.SynchronizeWithVerticalRetrace = false;
                        Game1.graphics.ApplyChanges();
                    }
                }
                else if (_vsyncOverridden)
                {
                    Game1.graphics.SynchronizeWithVerticalRetrace = _savedVsync;
                    Game1.graphics.ApplyChanges();
                    _vsyncOverridden = false;
                }
            }
            EnforceBackgroundRunning();
        }
        catch (Exception ex)
        {
            _monitor.Log($"Unable to adjust MonoGame timing: {ex.Message}", LogLevel.Trace);
        }

        ResetThroughputWindow();
    }

    public void Pause()
    {
        _paused = true;
        _pendingSteps = 0;
    }

    public void Resume()
    {
        _paused = false;
        _pendingSteps = 0;
    }

    public void RequestSteps(int count)
    {
        int clamped = Math.Clamp(count, 1, 600);
        Interlocked.Add(ref _pendingSteps, clamped);
    }

    public void OnLogicTick()
    {
        Interlocked.Increment(ref _logicTicksTotal);
    }

    public void ResetThroughputWindow()
    {
        _metricsStartUtc = DateTime.UtcNow;
        _metricsStartTicks = _logicTicksTotal;
    }

    public Dictionary<string, object?> GetMetrics()
    {
        double elapsedSec = Math.Max((DateTime.UtcNow - _metricsStartUtc).TotalSeconds, 0.001);
        long ticksDelta = _logicTicksTotal - _metricsStartTicks;
        double tps = ticksDelta / elapsedSec;
        return new Dictionary<string, object?>
        {
            ["mode"] = _mode,
            ["paused"] = _paused,
            ["pending_steps"] = _pendingSteps,
            ["speed_multiplier"] = _speedMultiplier,
            ["skip_draw_every_n"] = _skipDrawEveryN,
            ["harmony_applied"] = HarmonyApplied,
            ["logic_ticks_total"] = _logicTicksTotal,
            ["drawn_frames_total"] = _drawnFramesTotal,
            ["skipped_frames_total"] = _skippedFramesTotal,
            ["ticks_per_second"] = Math.Round(tps, 2),
            ["window_seconds"] = Math.Round(elapsedSec, 2),
            ["memory_mb"] = Math.Round(Environment.WorkingSet / (1024.0 * 1024.0), 1),
            ["run_in_background"] = _config.RunInBackground,
            ["pause_when_out_of_focus"] = Game1.options?.pauseWhenOutOfFocus,
            ["inactive_sleep_ms"] = GameRunner.instance != null ? GameRunner.instance.InactiveSleepTime.TotalMilliseconds : -1,
            ["is_window_active"] = GameRunner.instance?.IsActive ?? false,
        };
    }

    private static bool UpdatePrefix(Game1 __instance, ref GameTime gameTime)
    {
        var ctrl = _instance;
        if (ctrl == null || ctrl._inSubStep)
            return true;

        ctrl._lastTotalGameTime = gameTime.TotalGameTime;
        ctrl.EnforceBackgroundRunning();

        if (!Context.IsWorldReady)
            return true;

        if (ctrl._paused)
        {
            // Keep processing bridge requests on the main thread even while game ticks are gated.
            ctrl._onPausedPump?.Invoke();
            if (ctrl._pendingSteps > 0)
            {
                Interlocked.Decrement(ref ctrl._pendingSteps);
                ctrl._stepExecutedThisFrame = true;
                gameTime = new GameTime(gameTime.TotalGameTime, FixedStep);
                return true;
            }
            ctrl._stepExecutedThisFrame = false;
            return false;
        }

        ctrl._stepExecutedThisFrame = false;

        if (ctrl._mode is "fast_forward" or "turbo")
        {
            gameTime = new GameTime(gameTime.TotalGameTime, FixedStep);
        }
        return true;
    }

    /// <summary>
    /// Execute up to maxTicks strictly fixed (1/60s) logic ticks inside C# while paused,
    /// stopping immediately when any safety/event predicate fires. Never used across SaveGameMenu.
    /// </summary>
    public Dictionary<string, object?> StepUntilEvent(
        int maxTicks,
        Func<string?> stopCheck,
        Action? beforeEachTick = null,
        Action? afterEachTick = null,
        bool suppressDraw = true)
    {
        var sw = System.Diagnostics.Stopwatch.StartNew();
        int clamped = Math.Clamp(maxTicks, 1, 6000);
        int ran = 0;
        string stopReason = "max_ticks";
        var game = Game1.game1;
        var del = _updateDelegate;
        if (!_paused || del == null || game == null || !Context.IsWorldReady)
        {
            return new Dictionary<string, object?>
            {
                ["ok"] = false,
                ["stop_reason"] = "unavailable",
                ["ticks_elapsed"] = 0,
                ["wall_ms"] = 0.0,
            };
        }
        // Check initial condition before advancing a single tick.
        string? initReason = stopCheck();
        if (initReason != null)
        {
            return new Dictionary<string, object?>
            {
                ["ok"] = true,
                ["stop_reason"] = initReason,
                ["ticks_elapsed"] = 0,
                ["wall_ms"] = Math.Round(sw.Elapsed.TotalMilliseconds, 2),
            };
        }
        // Safety rail: never fast-step across SaveGameMenu / active save / active newDay (avoid newDaySync.hasStarted() which blocks 16.7ms!).
        if (Game1.activeClickableMenu is StardewValley.Menus.SaveGameMenu
            || game.IsSaving
            || Game1.newDay)
        {
            return new Dictionary<string, object?>
            {
                ["ok"] = true,
                ["stop_reason"] = "save_or_day_sync_active",
                ["ticks_elapsed"] = 0,
                ["wall_ms"] = Math.Round(sw.Elapsed.TotalMilliseconds, 2),
            };
        }

        _inSubStep = true;
        double beforeMs = 0, delMs = 0, checkMs = 0, tailMs = 0, loopMs = 0, supMs = 0;
        try
        {
            var total = _lastTotalGameTime;
            var tsw = new System.Diagnostics.Stopwatch();
            var lsw = System.Diagnostics.Stopwatch.StartNew();
            for (int i = 0; i < clamped; i++)
            {
                tsw.Restart();
                beforeEachTick?.Invoke();
                beforeMs += tsw.Elapsed.TotalMilliseconds;
                total += FixedStep;
                var subGameTime = new GameTime(total, FixedStep);
                tsw.Restart();
                del(game, subGameTime);
                delMs += tsw.Elapsed.TotalMilliseconds;
                afterEachTick?.Invoke();
                OnLogicTick();
                ran++;
                _lastTotalGameTime = total;

                tsw.Restart();
                string? reason = stopCheck();
                checkMs += tsw.Elapsed.TotalMilliseconds;
                if (reason != null)
                {
                    stopReason = reason;
                    break;
                }
                tsw.Restart();
                bool saveActive = Game1.activeClickableMenu is StardewValley.Menus.SaveGameMenu
                    || game.IsSaving
                    || Game1.newDay;
                tailMs += tsw.Elapsed.TotalMilliseconds;
                if (saveActive)
                {
                    stopReason = "save_or_day_sync_active";
                    break;
                }
            }
            loopMs = lsw.Elapsed.TotalMilliseconds;
            tsw.Restart();
            if (suppressDraw && GameRunner.instance != null && Game1.activeClickableMenu == null)
            {
                GameRunner.instance.SuppressDraw();
                Interlocked.Increment(ref _skippedFramesTotal);
            }
            supMs = tsw.Elapsed.TotalMilliseconds;
        }
        catch (Exception ex)
        {
            _monitor.Log($"StepUntilEvent error at tick {ran}: {ex.Message}", LogLevel.Warn);
            stopReason = $"error:{ex.GetType().Name}";
        }
        finally
        {
            _inSubStep = false;
        }
        sw.Stop();
        return new Dictionary<string, object?>
        {
            ["ok"] = true,
            ["stop_reason"] = stopReason,
            ["ticks_elapsed"] = ran,
            ["wall_ms"] = Math.Round(sw.Elapsed.TotalMilliseconds, 2),
            ["before_ms"] = Math.Round(beforeMs, 2),
            ["del_ms"] = Math.Round(delMs, 2),
            ["check_ms"] = Math.Round(checkMs, 2),
            ["tail_ms"] = Math.Round(tailMs, 2),
            ["loop_ms"] = Math.Round(loopMs, 2),
            ["sup_ms"] = Math.Round(supMs, 2),
        };
    }

    private static bool UpdateControlInputPrefix()
    {
        if (_actionExecutor == null) return true;
        return !_actionExecutor.ApplyMoveInputForTick();
    }

    private static void UpdatePostfix(Game1 __instance, GameTime gameTime)
    {
        var ctrl = _instance;
        if (ctrl == null || ctrl._inSubStep || !Context.IsWorldReady)
            return;

        if (ctrl._paused)
        {
            if (ctrl._mode == "step" && ctrl._skipDrawEveryN < 0 && GameRunner.instance != null)
            {
                GameRunner.instance.SuppressDraw();
                Interlocked.Increment(ref ctrl._skippedFramesTotal);
            }
            if (ctrl._stepExecutedThisFrame)
            {
                ctrl._stepExecutedThisFrame = false;
                ctrl.OnLogicTick();
            }
            return;
        }

        ctrl.OnLogicTick();

        // Suppress MonoGame DoDraw/BeginDraw/EndDraw/Present on skipped frames for true zero-render speed.
        if (ctrl._useSuppressDraw && GameRunner.instance != null && Game1.activeClickableMenu == null)
        {
            if (ctrl._skipDrawEveryN < 0)
            {
                GameRunner.instance.SuppressDraw();
                Interlocked.Increment(ref ctrl._skippedFramesTotal);
            }
            else if (ctrl._skipDrawEveryN > 0)
            {
                long idx = Interlocked.Increment(ref ctrl._drawCounter);
                if (idx % ctrl._skipDrawEveryN != 0)
                {
                    GameRunner.instance.SuppressDraw();
                    Interlocked.Increment(ref ctrl._skippedFramesTotal);
                }
            }
        }

        if (ctrl._mode is not ("fast_forward" or "turbo") || ctrl._speedMultiplier <= 1)
            return;

        // Run (speedMultiplier - 1) additional fixed-dt logic ticks inside the same frame using cached delegate.
        ctrl._inSubStep = true;
        try
        {
            var del = _updateDelegate;
            if (del == null) return;

            var total = gameTime.TotalGameTime;
            for (int i = 1; i < ctrl._speedMultiplier; i++)
            {
                total += FixedStep;
                var subGameTime = new GameTime(total, FixedStep);
                del(__instance, subGameTime);
                ctrl.OnLogicTick();
            }
        }
        catch (Exception ex)
        {
            ctrl._monitor.Log($"FastForward sub-step error (falling back to 1x): {ex.Message}", LogLevel.Warn);
            ctrl.SetMode("realtime", 1, 0);
        }
        finally
        {
            ctrl._inSubStep = false;
        }
    }

    private static ActionExecutor? _actionExecutor;
    private static bool _insideBobberBarUpdate = false;
    private static bool _insideRodTick = false;
    private static Microsoft.Xna.Framework.Input.MouseState _savedOldMouse;
    private static bool _savedMouseValid = false;

    public void SetActionExecutor(ActionExecutor executor) => _actionExecutor = executor;

    private static void RodTickPrefix()
    {
        if (_actionExecutor != null && _actionExecutor.IsHoldingCast)
            _insideRodTick = true;
    }

    private static void RodTickPostfix()
    {
        _insideRodTick = false;
    }

    private static void BobberBarUpdatePrefix(StardewValley.Menus.BobberBar __instance)
    {
        if (_actionExecutor == null || !_actionExecutor.IsVirtualReelActive) return;
        _insideBobberBarUpdate = true;
        _savedOldMouse = Game1.oldMouseState;
        _savedMouseValid = true;
        // Neutralize physical mouse left button during virtual reel control so stray clicks never interfere.
        Game1.oldMouseState = new Microsoft.Xna.Framework.Input.MouseState(
            _savedOldMouse.X, _savedOldMouse.Y, _savedOldMouse.ScrollWheelValue,
            Microsoft.Xna.Framework.Input.ButtonState.Released,
            _savedOldMouse.MiddleButton, _savedOldMouse.RightButton,
            _savedOldMouse.XButton1, _savedOldMouse.XButton2
        );
    }

    private static void BobberBarUpdatePostfix()
    {
        if (_savedMouseValid)
        {
            Game1.oldMouseState = _savedOldMouse;
            _savedMouseValid = false;
        }
        _insideBobberBarUpdate = false;
    }

    private static void IsOneOfTheseKeysDownPostfix(ref bool __result)
    {
        if (_insideBobberBarUpdate && _actionExecutor != null && _actionExecutor.IsVirtualReelActive)
        {
            __result = _actionExecutor.IsHoldingReel;
        }
        else if (_insideRodTick && _actionExecutor != null && _actionExecutor.IsHoldingCast)
        {
            __result = true;
        }
    }

    private static void AreAllOfTheseKeysUpPostfix(ref bool __result)
    {
        if (_insideRodTick && _actionExecutor != null && _actionExecutor.IsHoldingCast)
        {
            __result = false;
        }
    }

    private static bool DrawPrefix()
    {
        var ctrl = _instance;
        if (ctrl == null || ctrl._inDrawSkip || !Context.IsWorldReady)
            return true;

        if (ctrl._skipDrawEveryN == 0)
        {
            Interlocked.Increment(ref ctrl._drawnFramesTotal);
            return true;
        }

        // When SuppressDraw is active, skipped frames never reach DrawPrefix.
        if (ctrl._useSuppressDraw && Game1.activeClickableMenu == null)
        {
            if (ctrl._skipDrawEveryN < 0)
            {
                Interlocked.Increment(ref ctrl._skippedFramesTotal);
                return false;
            }
            Interlocked.Increment(ref ctrl._drawnFramesTotal);
            return true;
        }

        if (ctrl._skipDrawEveryN < 0)
        {
            if (Game1.activeClickableMenu == null)
            {
                Interlocked.Increment(ref ctrl._skippedFramesTotal);
                return false;
            }
            Interlocked.Increment(ref ctrl._drawnFramesTotal);
            return true;
        }

        long idx = Interlocked.Increment(ref ctrl._drawCounter);
        if (idx % ctrl._skipDrawEveryN == 0 || Game1.activeClickableMenu != null)
        {
            Interlocked.Increment(ref ctrl._drawnFramesTotal);
            return true;
        }

        Interlocked.Increment(ref ctrl._skippedFramesTotal);
        return false;
    }
}
