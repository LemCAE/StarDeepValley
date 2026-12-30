using System.Reflection;
using System.Text.Json;
using StardewValley;
using StardewValley.Menus;
using StardewValley.Tools;

namespace StarDeepBridge;

/// <summary>
/// Executes legal A0/A1 actions following game mechanics.
/// Explicitly rejects privileged/cheat actions on the agent channel.
/// </summary>
public sealed class ActionExecutor
{
    private static readonly HashSet<string> ForbiddenActions = new(StringComparer.OrdinalIgnoreCase)
    {
        "set_money", "give_item", "spawn_item", "spawn_monster",
        "set_crop_ready", "set_time", "set_weather", "set_luck",
        "teleport", "reset", "load_scenario", "set_run_mode",
        "prepare_farm_trial",
    };

    private bool _holdingReel = false;
    private bool _virtualReelActive = false;
    private int _moveDir = -1; // -1=none, 0=up, 1=right, 2=down, 3=left
    private int _actionTicksRemaining = 0;

    public void SetHoldReel(bool hold)
    {
        _holdingReel = hold;
        _virtualReelActive = true;
    }

    public void ClearVirtualReel()
    {
        _holdingReel = false;
        _virtualReelActive = false;
    }

    public bool IsHoldingReel => _holdingReel;
    public bool IsVirtualReelActive => _virtualReelActive;

    public void TickInputs()
    {
        if (Game1.player == null) return;

        // Maintain held fishing button state inside BobberBar via legal flag
        if (Game1.activeClickableMenu is BobberBar bar)
        {
            var buttonPressedField = bar.GetType().GetField("buttonPressed", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
            buttonPressedField?.SetValue(bar, _holdingReel);
        }

        if (_actionTicksRemaining > 0)
        {
            _actionTicksRemaining--;
            if (_moveDir >= 0 && Game1.player.CanMove)
            {
                Game1.player.Halt();
                Game1.player.facingDirection.Value = _moveDir;
                if (!Game1.player.movementDirections.Contains(_moveDir))
                    Game1.player.movementDirections.Add(_moveDir);
                switch (_moveDir)
                {
                    case 0: Game1.player.SetMovingUp(true); break;
                    case 1: Game1.player.SetMovingRight(true); break;
                    case 2: Game1.player.SetMovingDown(true); break;
                    case 3: Game1.player.SetMovingLeft(true); break;
                }
                // Advance legal walking movement for this tick (respects collisions via MovePosition)
                Game1.player.MovePosition(Game1.currentGameTime, Game1.viewport, Game1.currentLocation);
            }
            if (_actionTicksRemaining == 0)
            {
                _moveDir = -1;
                Game1.player.Halt();
            }
        }
    }

    public Dictionary<string, object?> Execute(JsonElement payload)
    {
        string actionId = payload.TryGetProperty("action_id", out var idEl) ? (idEl.GetString() ?? "") : "";
        string level = payload.TryGetProperty("level", out var lvlEl) ? (lvlEl.GetString() ?? "A0") : "A0";
        string actionType = payload.TryGetProperty("action_type", out var tEl) ? (tEl.GetString() ?? "") : "";
        int repeatTicks = payload.TryGetProperty("repeat_ticks", out var rEl) && rEl.TryGetInt32(out int rt) ? Math.Clamp(rt, 1, 600) : 1;
        JsonElement p = payload.TryGetProperty("params", out var pEl) ? pEl : default;

        if (ForbiddenActions.Contains(actionType)
            || actionType.StartsWith("admin.", StringComparison.OrdinalIgnoreCase)
            || actionType.StartsWith("cheat.", StringComparison.OrdinalIgnoreCase))
        {
            return Result(actionId, false, level, actionType, 0, "FORBIDDEN_ACTION",
                $"Action '{actionType}' is rejected on the legal agent action channel.");
        }

        if (Game1.player == null)
            return Result(actionId, false, level, actionType, 0, "WORLD_NOT_READY", "Player is not loaded.");

        switch (actionType.ToLowerInvariant())
        {
            case "noop":
                return Result(actionId, true, level, actionType, repeatTicks, null, "noop");

            case "stop":
                _moveDir = -1;
                _actionTicksRemaining = 0;
                Game1.player.Halt();
                return Result(actionId, true, level, actionType, 1, null, "stopped");

            case "move":
                int dir = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("direction", out var dEl) ? dEl.GetInt32() : Game1.player.FacingDirection;
                _moveDir = Math.Clamp(dir, 0, 3);
                _actionTicksRemaining = repeatTicks;
                return Result(actionId, true, level, actionType, repeatTicks, null, $"moving dir={_moveDir}");

            case "face":
                int fdir = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("direction", out var fEl) ? fEl.GetInt32() : Game1.player.FacingDirection;
                Game1.player.facingDirection.Value = Math.Clamp(fdir, 0, 3);
                return Result(actionId, true, level, actionType, 1, null, $"facing={Game1.player.FacingDirection}");

            case "select_slot":
                int slot = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("slot", out var sEl) ? sEl.GetInt32() : 0;
                Game1.player.CurrentToolIndex = Math.Clamp(slot, 0, Math.Max(0, Game1.player.MaxItems - 1));
                return Result(actionId, true, level, actionType, 1, null, $"slot={Game1.player.CurrentToolIndex}");

            case "hold_reel":
                bool hold = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("hold", out var hEl) && hEl.GetBoolean();
                SetHoldReel(hold);
                return Result(actionId, true, level, actionType, repeatTicks, null, $"hold_reel={hold}");

            case "plant_seed":
            {
                var who = Game1.player;
                if (!who.CanMove || who.UsingTool || Game1.activeClickableMenu != null || Game1.eventUp
                    || who.CurrentItem is not StardewValley.Object seed || seed.Category != StardewValley.Object.SeedsCategory)
                    return Result(actionId, false, level, actionType, 0, "CANNOT_PLANT", "Select seeds and face the plot.");
                var tile = who.Tile + Utility.getTranslatedVector2(Microsoft.Xna.Framework.Vector2.Zero, who.FacingDirection, 1);
                int x = (int)tile.X * 64 + 32, y = (int)tile.Y * 64 + 32;
                bool planted = Utility.playerCanPlaceItemHere(who.currentLocation, seed, x, y, who, false)
                    && Utility.tryToPlaceItem(who.currentLocation, seed, x, y);
                return Result(actionId, planted, level, actionType, 1, planted ? null : "PLACEMENT_FAILED", "Seed placement");
            }

            case "use_tool":
                if (!Game1.player.CanMove)
                    return Result(actionId, false, level, actionType, 0, "CANNOT_ACT", "Player cannot act right now.");
                Game1.pressUseToolButton();
                return Result(actionId, true, level, actionType, repeatTicks, null, "use_tool invoked");

            case "interact":
                Game1.pressActionButton(Game1.GetKeyboardState(), Game1.input.GetMouseState(), Game1.input.GetGamePadState());
                return Result(actionId, true, level, actionType, 1, null, "interact invoked");

            case "close_menu":
                ClearVirtualReel();
                if (Game1.activeClickableMenu != null)
                {
                    Game1.exitActiveMenu();
                    return Result(actionId, true, level, actionType, 1, null, "menu closed");
                }
                return Result(actionId, true, level, actionType, 1, null, "no active menu");

            case "cast_rod":
                if (Game1.player.CurrentTool is FishingRod rod && !rod.isFishing && !rod.isCasting)
                {
                    Game1.pressUseToolButton();
                    return Result(actionId, true, level, actionType, repeatTicks, null, "casting fishing rod");
                }
                return Result(actionId, false, level, actionType, 0, "NO_FISHING_ROD", "Fishing rod is not equipped or already active.");

            default:
                return Result(actionId, false, level, actionType, 0, "UNKNOWN_ACTION", $"Unsupported action '{actionType}'.");
        }
    }

    private static Dictionary<string, object?> Result(
        string actionId,
        bool ok,
        string level,
        string actionType,
        int ticksElapsed,
        string? errorCode,
        string message)
    {
        return new Dictionary<string, object?>
        {
            ["schema_version"] = ProtocolConstants.Version,
            ["action_id"] = actionId,
            ["ok"] = ok,
            ["level"] = level,
            ["action_type"] = actionType,
            ["ticks_elapsed"] = ticksElapsed,
            ["error_code"] = errorCode,
            ["message"] = message,
            ["emitted_events"] = Array.Empty<object>(),
            ["details"] = new Dictionary<string, object?>(),
        };
    }
}
