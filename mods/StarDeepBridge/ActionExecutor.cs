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
        "advance_to_next_day", "new_game", "load_save", "snapshot_save",
        "lock_admin", "open_bobber_calibration", "probe_seed_shop",
        "dump_game_data", "set_fishing_hold_override",
    };

    private bool _holdingReel = false;
    private bool _virtualReelActive = false;
    private bool _holdingCast = false;
    private int _castPulseTicks = 0;
    private int _moveDir = -1; // -1=none, 0=up, 1=right, 2=down, 3=left
    private readonly List<int> _moveDirs = new(2);
    private int _actionTicksRemaining = 0;
    private bool _wasMoving = false;
    private bool _haltedByEnd = false;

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
    public bool IsHoldingCast => _holdingCast || _castPulseTicks > 0;
    public bool IsMoving => _actionTicksRemaining > 0 && (_moveDirs.Count > 0 || _moveDir >= 0);

    /// <summary>
    /// Exact UpdateControlInput-slot move input: holds directional input for `repeat_ticks`
    /// native Game1 updates (1.000x speed, 5.28 px/tick, 0 lost ticks).
    /// </summary>
    public bool ApplyMoveInputForTick()
    {
        if (Game1.player == null) return false;
        if (_actionTicksRemaining > 0 && (_moveDirs.Count > 0 || _moveDir >= 0))
        {
            if (Game1.player.CanMove)
            {
                Game1.player.movementDirections.Clear();
                if (_moveDirs.Count > 0)
                {
                    Game1.player.facingDirection.Value = _moveDirs[0];
                    foreach (int d in _moveDirs)
                    {
                        if (!Game1.player.movementDirections.Contains(d))
                            Game1.player.movementDirections.Add(d);
                        switch (d)
                        {
                            case 0: Game1.player.SetMovingUp(true); break;
                            case 1: Game1.player.SetMovingRight(true); break;
                            case 2: Game1.player.SetMovingDown(true); break;
                            case 3: Game1.player.SetMovingLeft(true); break;
                        }
                    }
                }
                else
                {
                    Game1.player.facingDirection.Value = _moveDir;
                    Game1.player.movementDirections.Add(_moveDir);
                    switch (_moveDir)
                    {
                        case 0: Game1.player.SetMovingUp(true); break;
                        case 1: Game1.player.SetMovingRight(true); break;
                        case 2: Game1.player.SetMovingDown(true); break;
                        case 3: Game1.player.SetMovingLeft(true); break;
                    }
                }
                _wasMoving = true;
            }
            _actionTicksRemaining--;
            if (_actionTicksRemaining == 0)
            {
                _moveDir = -1;
                _moveDirs.Clear();
                _haltedByEnd = true;
            }
            return true;
        }
        if (_haltedByEnd || _wasMoving)
        {
            _haltedByEnd = false;
            _wasMoving = false;
            Game1.player.Halt();
        }
        return false;
    }

    public void OnTickBegin()
    {
        if (Game1.player == null) return;
        if (_castPulseTicks > 0)
            _castPulseTicks--;
        if (Game1.activeClickableMenu is BobberBar bar)
        {
            var buttonPressedField = bar.GetType().GetField("buttonPressed", BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
            buttonPressedField?.SetValue(bar, _holdingReel);
        }
        // Only fall back here when unfocused (UpdateControlInput is skipped by MonoGame/SDV).
        if (GameRunner.instance != null && !GameRunner.instance.IsActive)
            ApplyMoveInputForTick();
    }

    public void OnTickEnd() { }

    public void TickInputs() => OnTickBegin();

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
                _moveDirs.Clear();
                _actionTicksRemaining = 0;
                Game1.player.Halt();
                return Result(actionId, true, level, actionType, 1, null, "stopped");

            case "move":
                _moveDirs.Clear();
                if (p.ValueKind == JsonValueKind.Object && p.TryGetProperty("directions", out var dsEl) && dsEl.ValueKind == JsonValueKind.Array)
                {
                    foreach (var el in dsEl.EnumerateArray())
                    {
                        if (el.TryGetInt32(out int dv))
                        {
                            int cd = Math.Clamp(dv, 0, 3);
                            if (!_moveDirs.Contains(cd) && _moveDirs.Count < 2)
                                _moveDirs.Add(cd);
                        }
                    }
                    // Reject opposite axes (e.g. up+down) silently by keeping first direction only.
                    if (_moveDirs.Count == 2 && Math.Abs(_moveDirs[0] - _moveDirs[1]) == 2)
                        _moveDirs.RemoveAt(1);
                    _moveDir = _moveDirs.Count > 0 ? _moveDirs[0] : Game1.player.FacingDirection;
                    _actionTicksRemaining = repeatTicks;
                    return Result(actionId, true, level, actionType, repeatTicks, null, $"moving dirs=[{string.Join(",", _moveDirs)}]");
                }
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
                if (Game1.player.CurrentTool is FishingRod activeRod && (activeRod.isFishing || activeRod.isNibbling || activeRod.fishCaught || activeRod.showingTreasure))
                {
                    var who = Game1.player;
                    if (activeRod.fishCaught && !activeRod.showingTreasure && !Game1.isFestival())
                    {
                        bool hadTreasure = activeRod.treasureCaught;
                        int nCaught = activeRod.numberOfFishCaught;
                        string qid = activeRod.whichFish?.QualifiedItemId ?? "";
                        activeRod.doneHoldingFish(who, false);
                        return Result(actionId, true, level, actionType, repeatTicks, null,
                            $"fishing_rod doneHoldingFish qid={qid} n={nCaught} treasure={hadTreasure} caught_after={activeRod.fishCaught} menu={Game1.activeClickableMenu?.GetType().Name}");
                    }
                    activeRod.DoFunction(who.currentLocation, (int)who.GetToolLocation().X, (int)who.GetToolLocation().Y, 1, who);
                    return Result(actionId, true, level, actionType, repeatTicks, null, $"fishing_rod hook/action hit={activeRod.hit} caught={activeRod.fishCaught}");
                }
                if (!Game1.player.CanMove)
                    return Result(actionId, false, level, actionType, 0, "CANNOT_ACT", "Player cannot act right now.");
                if (Game1.player.CurrentTool is MeleeWeapon weapon)
                {
                    var who = Game1.player;
                    var toolLoc = who.GetToolLocation(ignoreClick: true);
                    who.lastClick = toolLoc;
                    weapon.DoFunction(who.currentLocation, (int)toolLoc.X, (int)toolLoc.Y, 1, who);
                    return Result(actionId, true, level, actionType, repeatTicks, null, $"melee_weapon invoked name={weapon.Name} isScythe={weapon.isScythe()}");
                }
                Game1.pressUseToolButton();
                return Result(actionId, true, level, actionType, repeatTicks, null, "use_tool invoked");

            case "interact":
                Game1.pressActionButton(Game1.GetKeyboardState(), Game1.input.GetMouseState(), Game1.input.GetGamePadState());
                return Result(actionId, true, level, actionType, 1, null, "interact invoked");

            case "interact_facing":
            {
                var who = Game1.player;
                if (!who.CanMove || Game1.activeClickableMenu != null || Game1.eventUp)
                    return Result(actionId, false, level, actionType, 0, "CANNOT_INTERACT", "Player cannot interact right now.");
                var tile = who.Tile + Utility.getTranslatedVector2(Microsoft.Xna.Framework.Vector2.Zero, who.FacingDirection, 1);
                var locTile = new xTile.Dimensions.Location((int)tile.X, (int)tile.Y);
                bool okAct = who.currentLocation.checkAction(locTile, Game1.viewport, who);
                if (!okAct)
                    okAct = who.currentLocation.checkAction(new xTile.Dimensions.Location((int)who.Tile.X, (int)who.Tile.Y), Game1.viewport, who);
                return Result(actionId, okAct, level, actionType, 1, okAct ? null : "NO_ACTION", $"checkAction ({locTile.X},{locTile.Y}) => {okAct}");
            }

            case "release_tool":
            {
                _holdingCast = false;
                var who = Game1.player;
                if (who.CurrentTool == null)
                    return Result(actionId, false, level, actionType, 0, "NO_TOOL", "No tool equipped.");
                if (who.CurrentTool is FishingRod r && r.isTimingCast)
                {
                    // Let FishingRod.tickUpdate detect button release via areAllOfTheseKeysUp and call startCasting() natively.
                    return Result(actionId, true, level, actionType, 1, null, $"fishing rod release signaled power={r.castingPower:F2}");
                }
                who.EndUsingTool();
                return Result(actionId, true, level, actionType, 1, null, "tool released");
            }

            case "skip_event":
            {
                if (!Game1.eventUp || Game1.CurrentEvent == null)
                    return Result(actionId, false, level, actionType, 0, "NO_EVENT", "No active event.");
                if (!Game1.CurrentEvent.skippable)
                    return Result(actionId, false, level, actionType, 0, "EVENT_NOT_SKIPPABLE", "Active event is not skippable.");
                Game1.CurrentEvent.skipEvent();
                return Result(actionId, true, level, actionType, 1, null, "event skipped");
            }

            case "shop_buy":
            {
                if (Game1.activeClickableMenu is not ShopMenu sm)
                    return Result(actionId, false, level, actionType, 0, "NOT_IN_SHOP", "No active ShopMenu.");
                // R2 validated scope: Pierre's SeedShop normal gold seed purchases only.
                if (!string.Equals(sm.ShopId, "SeedShop", StringComparison.OrdinalIgnoreCase))
                    return Result(actionId, false, level, actionType, 0, "UNSUPPORTED_SHOP", $"shop_buy currently limited to SeedShop (got '{sm.ShopId}').");
                if (sm.currency != 0)
                    return Result(actionId, false, level, actionType, 0, "UNSUPPORTED_CURRENCY", "Only gold shops are supported.");
                string wantId = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("item_id", out var idEl2) ? (idEl2.GetString() ?? "") : "";
                int qty = p.ValueKind == JsonValueKind.Object && p.TryGetProperty("quantity", out var qEl) && qEl.TryGetInt32(out int qv) ? qv : 1;
                if (string.IsNullOrEmpty(wantId) || qty < 1 || qty > 99)
                    return Result(actionId, false, level, actionType, 0, "INVALID_PURCHASE", "Provide valid item_id and quantity 1..99.");
                ISalable? sal = sm.forSale.FirstOrDefault(s =>
                    (s is Item it && (string.Equals(it.QualifiedItemId, wantId, StringComparison.OrdinalIgnoreCase)
                        || string.Equals(it.ItemId, wantId, StringComparison.OrdinalIgnoreCase))));
                if (sal == null || !sm.itemPriceAndStock.TryGetValue(sal, out var stockInfo))
                    return Result(actionId, false, level, actionType, 0, "ITEM_NOT_FOR_SALE", $"Item '{wantId}' not found in shop.");
                if (sal is not StardewValley.Object salObj || salObj.Category != StardewValley.Object.SeedsCategory)
                    return Result(actionId, false, level, actionType, 0, "UNSUPPORTED_ITEM_TYPE", $"shop_buy currently limited to SeedsCategory in SeedShop.");
                int unitPrice = stockInfo.Price;
                int avail = stockInfo.Stock;
                if (avail < qty)
                    return Result(actionId, false, level, actionType, 0, "OUT_OF_STOCK", $"Requested {qty}, stock is {avail}.");
                int totalCost = unitPrice * qty;
                if (Game1.player.Money < totalCost)
                    return Result(actionId, false, level, actionType, 0, "INSUFFICIENT_FUNDS", $"Need {totalCost}G, have {Game1.player.Money}G.");
                if (sm.canPurchaseCheck != null && !sm.canPurchaseCheck(sm.forSale.IndexOf(sal)))
                    return Result(actionId, false, level, actionType, 0, "CANNOT_PURCHASE", "Shop rejected purchase check.");
                int moneyBefore = Game1.player.Money;
                var purchased = sal.GetSalableInstance();
                if (purchased is not Item boughtItem)
                    return Result(actionId, false, level, actionType, 0, "NOT_AN_ITEM", "Salable is not an Item.");
                boughtItem.Stack = qty;
                if (!Game1.player.couldInventoryAcceptThisItem(boughtItem))
                    return Result(actionId, false, level, actionType, 0, "INVENTORY_FULL", "Inventory cannot accept item.");
                // Execute normal game purchase path: charge money, decrement stock, add to inventory.
                ShopMenu.chargePlayer(Game1.player, sm.currency, totalCost);
                if (stockInfo.Stock != int.MaxValue)
                {
                    stockInfo.Stock -= qty;
                    sm.itemPriceAndStock[sal] = stockInfo;
                    if (stockInfo.Stock <= 0)
                        sm.forSale.Remove(sal);
                }
                Game1.player.addItemToInventoryBool(boughtItem);
                sm.onPurchase?.Invoke(sal, Game1.player, qty, stockInfo);
                int spent = moneyBefore - Game1.player.Money;
                return Result(actionId, true, level, actionType, 1, null, $"bought {wantId} x{qty} for {spent}G");
            }

            case "ship_held":
            {
                var who = Game1.player;
                if (!who.CanMove || who.UsingTool || Game1.activeClickableMenu != null || Game1.eventUp)
                    return Result(actionId, false, level, actionType, 0, "CANNOT_SHIP", "Player cannot act right now.");
                if (who.currentLocation is not Farm farm)
                    return Result(actionId, false, level, actionType, 0, "NOT_ON_FARM", "Shipping bin is on Farm.");
                var obj = who.ActiveObject;
                if (obj == null || !obj.canBeShipped())
                    return Result(actionId, false, level, actionType, 0, "ITEM_NOT_SHIPPABLE", "Active item is not shippable.");
                var tile = who.Tile + Utility.getTranslatedVector2(Microsoft.Xna.Framework.Vector2.Zero, who.FacingDirection, 1);
                var bin = farm.buildings.OfType<StardewValley.Buildings.ShippingBin>()
                    .FirstOrDefault(b => tile.X >= b.tileX.Value && tile.X < b.tileX.Value + b.tilesWide.Value
                        && tile.Y >= b.tileY.Value && tile.Y < b.tileY.Value + b.tilesHigh.Value);
                if (bin == null)
                    return Result(actionId, false, level, actionType, 0, "NOT_FACING_BIN", $"Tile ({tile.X},{tile.Y}) is not a ShippingBin.");
                bool okShip = bin.leftClicked();
                return Result(actionId, okShip, level, actionType, 1, okShip ? null : "SHIP_FAILED", $"ShippingBin.leftClicked at ({tile.X},{tile.Y}) => {okShip}");
            }

            case "close_menu":
                ClearVirtualReel();
                if (Game1.activeClickableMenu is SaveGameMenu or ShippingMenu or LevelUpMenu)
                    return Result(actionId, false, level, actionType, 0, "MENU_NOT_CLOSABLE",
                        $"Cannot force-close {Game1.activeClickableMenu.GetType().Name}; use normal menu actions.");
                if (Game1.activeClickableMenu is DialogueBox dbClose && GetField<bool>(dbClose, "isQuestion"))
                    return Result(actionId, false, level, actionType, 0, "MENU_NOT_CLOSABLE",
                        "Cannot force-close question dialogue; use menu_cancel or menu_confirm.");
                if (Game1.activeClickableMenu != null)
                {
                    Game1.exitActiveMenu();
                    return Result(actionId, true, level, actionType, 1, null, "menu closed");
                }
                return Result(actionId, true, level, actionType, 1, null, "no active menu");

            case "menu_select":
                return HandleMenuSelect(actionId, level, actionType, p);

            case "menu_confirm":
                return HandleMenuConfirm(actionId, level, actionType, p);

            case "menu_cancel":
                return HandleMenuCancel(actionId, level, actionType, p);

            case "cast_rod":
                if (Game1.player.CurrentTool is FishingRod rod && !rod.isFishing && !rod.isCasting && !rod.isTimingCast)
                {
                    var who = Game1.player;
                    int tx = (int)who.GetToolLocation().X;
                    int ty = (int)who.GetToolLocation().Y;
                    _holdingCast = true;
                    bool started = rod.beginUsing(who.currentLocation, tx, ty, who);
                    return Result(actionId, !started || rod.isTimingCast || rod.isCasting || who.UsingTool, level, actionType, repeatTicks, null, $"casting fishing rod timing={rod.isTimingCast} power={rod.castingPower:F2}");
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

    private static T? GetField<T>(object target, string fieldName)
    {
        var f = target.GetType().GetField(fieldName, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
        if (f == null) return default;
        return f.GetValue(target) is T val ? val : default;
    }

    private static void SetField(object target, string fieldName, object value)
    {
        var f = target.GetType().GetField(fieldName, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
        f?.SetValue(target, value);
    }

    private static bool CheckExpectedMenu(IClickableMenu? menu, JsonElement p, out string err)
    {
        err = "";
        if (menu == null)
        {
            err = "No active menu.";
            return false;
        }
        if (p.ValueKind == JsonValueKind.Object && p.TryGetProperty("expected_menu", out var emEl))
        {
            string expected = emEl.GetString() ?? "";
            string actual = menu.GetType().Name;
            if (!string.IsNullOrEmpty(expected) && !string.Equals(expected, actual, StringComparison.OrdinalIgnoreCase))
            {
                err = $"Stale menu: expected '{expected}', active is '{actual}'.";
                return false;
            }
        }
        return true;
    }

    private static Dictionary<string, object?> HandleMenuSelect(string actionId, string level, string actionType, JsonElement p)
    {
        var menu = Game1.activeClickableMenu;
        if (!CheckExpectedMenu(menu, p, out string err))
            return Result(actionId, false, level, actionType, 0, "STALE_MENU", err);
        if (menu is not DialogueBox db || !GetField<bool>(db, "isQuestion"))
            return Result(actionId, false, level, actionType, 0, "NOT_QUESTION_MENU", "Active menu is not a question dialogue.");
        if (GetField<bool>(db, "transitioning") || GetField<int>(db, "safetyTimer") > 0)
            return Result(actionId, false, level, actionType, 0, "MENU_NOT_READY", "Dialogue is transitioning or in safety timer.");
        var responses = GetField<Response[]>(db, "responses") ?? Array.Empty<Response>();
        int idx = -1;
        if (p.ValueKind == JsonValueKind.Object && p.TryGetProperty("choice_key", out var ckEl))
        {
            string key = ckEl.GetString() ?? "";
            for (int i = 0; i < responses.Length; i++)
            {
                if (string.Equals(responses[i].responseKey, key, StringComparison.OrdinalIgnoreCase))
                {
                    idx = i;
                    break;
                }
            }
        }
        else if (p.ValueKind == JsonValueKind.Object && p.TryGetProperty("index", out var iEl) && iEl.TryGetInt32(out int rawIdx))
        {
            idx = rawIdx;
        }
        if (idx < 0 || idx >= responses.Length)
            return Result(actionId, false, level, actionType, 0, "INVALID_CHOICE", $"Choice index {idx} out of range (0..{responses.Length - 1}).");
        if (p.ValueKind == JsonValueKind.Object && p.TryGetProperty("expected_choice_key", out var eckEl))
        {
            string expKey = eckEl.GetString() ?? "";
            if (!string.IsNullOrEmpty(expKey) && !string.Equals(responses[idx].responseKey, expKey, StringComparison.OrdinalIgnoreCase))
                return Result(actionId, false, level, actionType, 0, "CHOICE_MISMATCH", $"Choice key mismatch: expected '{expKey}', got '{responses[idx].responseKey}'.");
        }
        SetField(db, "selectedResponse", idx);
        return Result(actionId, true, level, actionType, 1, null, $"selected index={idx} key={responses[idx].responseKey}");
    }

    private static Dictionary<string, object?> HandleMenuConfirm(string actionId, string level, string actionType, JsonElement p)
    {
        var menu = Game1.activeClickableMenu;
        if (!CheckExpectedMenu(menu, p, out string err))
            return Result(actionId, false, level, actionType, 0, "STALE_MENU", err);

        if (menu is DialogueBox db)
        {
            if (GetField<bool>(db, "transitioning") || GetField<int>(db, "safetyTimer") > 0)
                return Result(actionId, false, level, actionType, 0, "MENU_NOT_READY", "Dialogue is transitioning or in safety timer.");
            bool isQuestion = GetField<bool>(db, "isQuestion");
            if (isQuestion)
            {
                if (GetField<int>(db, "questionFinishPauseTimer") > 0)
                    return Result(actionId, false, level, actionType, 0, "MENU_NOT_READY", "Question dialogue is paused.");
                var responses = GetField<Response[]>(db, "responses") ?? Array.Empty<Response>();
                int idx = GetField<int>(db, "selectedResponse");
                if (p.ValueKind == JsonValueKind.Object && p.TryGetProperty("choice_key", out var ckEl))
                {
                    string want = ckEl.GetString() ?? "";
                    idx = -1;
                    for (int i = 0; i < responses.Length; i++)
                    {
                        if (string.Equals(responses[i].responseKey, want, StringComparison.OrdinalIgnoreCase))
                        {
                            idx = i;
                            break;
                        }
                    }
                    if (idx >= 0)
                        SetField(db, "selectedResponse", idx);
                }
                else if (p.ValueKind == JsonValueKind.Object && p.TryGetProperty("index", out var iEl) && iEl.TryGetInt32(out int rawIdx))
                {
                    idx = rawIdx;
                    if (idx >= 0 && idx < responses.Length)
                        SetField(db, "selectedResponse", idx);
                }
                if (idx < 0 || idx >= responses.Length)
                    return Result(actionId, false, level, actionType, 0, "NO_CHOICE_SELECTED", $"selectedResponse={idx} out of range.");
                string chosenKey = responses[idx].responseKey ?? "";
                if (p.ValueKind == JsonValueKind.Object && p.TryGetProperty("expected_choice_key", out var eckEl))
                {
                    string expKey = eckEl.GetString() ?? "";
                    if (!string.IsNullOrEmpty(expKey) && !string.Equals(chosenKey, expKey, StringComparison.OrdinalIgnoreCase))
                        return Result(actionId, false, level, actionType, 0, "CHOICE_MISMATCH", $"Expected '{expKey}', selected '{chosenKey}'.");
                }
                var ccs = GetField<List<ClickableComponent>>(db, "responseCC");
                if (ccs != null && idx < ccs.Count && ccs[idx] != null && ccs[idx].bounds.Width > 0 && ccs[idx].bounds.Height > 0)
                {
                    var center = ccs[idx].bounds.Center;
                    db.receiveLeftClick(center.X, center.Y, playSound: false);
                    return Result(actionId, true, level, actionType, 1, null, $"confirmed question click idx={idx} key={chosenKey}");
                }
                var actKey = Game1.options?.actionButton?.Length > 0 ? Game1.options.actionButton[0].key : Microsoft.Xna.Framework.Input.Keys.E;
                db.receiveKeyPress(actKey);
                return Result(actionId, true, level, actionType, 1, null, $"confirmed question key={actKey} idx={idx} key={chosenKey}");
            }
            db.receiveLeftClick(db.xPositionOnScreen + db.width / 2, db.yPositionOnScreen + db.height / 2, playSound: false);
            return Result(actionId, true, level, actionType, 1, null, "advanced dialogue");
        }

        if (menu is ShippingMenu sm)
        {
            if (GetField<bool>(sm, "outro"))
                return Result(actionId, false, level, actionType, 0, "MENU_NOT_READY", "Shipping menu already in outro.");
            if (GetField<int>(sm, "introTimer") > 0)
                return Result(actionId, false, level, actionType, 0, "MENU_NOT_READY", "Shipping menu intro not finished.");
            var okBtn = GetField<ClickableTextureComponent>(sm, "okButton");
            if (okBtn == null)
                return Result(actionId, false, level, actionType, 0, "MENU_NOT_READY", "Shipping menu okButton unavailable.");
            var c = okBtn.bounds.Center;
            sm.receiveLeftClick(c.X, c.Y, playSound: false);
            return Result(actionId, true, level, actionType, 1, null, "clicked ShippingMenu okButton");
        }

        if (menu is LevelUpMenu lum)
        {
            if (GetField<bool>(lum, "isProfessionChooser"))
                return Result(actionId, false, level, actionType, 0, "PROFESSION_CHOICE_REQUIRED", "LevelUpMenu requires explicit profession choice.");
            if (!GetField<bool>(lum, "isActive") || GetField<int>(lum, "timerBeforeStart") > 0)
                return Result(actionId, false, level, actionType, 0, "MENU_NOT_READY", "LevelUpMenu not ready.");
            var okBtn = GetField<ClickableTextureComponent>(lum, "okButton");
            if (okBtn == null)
                return Result(actionId, false, level, actionType, 0, "MENU_NOT_READY", "LevelUpMenu okButton unavailable.");
            var c = okBtn.bounds.Center;
            lum.receiveLeftClick(c.X, c.Y, playSound: false);
            return Result(actionId, true, level, actionType, 1, null, "clicked LevelUpMenu okButton");
        }

        return Result(actionId, false, level, actionType, 0, "MENU_CONFIRM_UNSUPPORTED", $"menu_confirm unsupported for {menu!.GetType().Name}.");
    }

    private static Dictionary<string, object?> HandleMenuCancel(string actionId, string level, string actionType, JsonElement p)
    {
        var menu = Game1.activeClickableMenu;
        if (!CheckExpectedMenu(menu, p, out string err))
            return Result(actionId, false, level, actionType, 0, "STALE_MENU", err);

        if (menu is SaveGameMenu or ShippingMenu or LevelUpMenu)
            return Result(actionId, false, level, actionType, 0, "MENU_NOT_CLOSABLE", $"Cannot cancel {menu.GetType().Name}.");

        if (menu is DialogueBox db && GetField<bool>(db, "isQuestion"))
        {
            if (GetField<bool>(db, "transitioning") || GetField<int>(db, "safetyTimer") > 0)
                return Result(actionId, false, level, actionType, 0, "MENU_NOT_READY", "Dialogue is transitioning or in safety timer.");
            var responses = GetField<Response[]>(db, "responses") ?? Array.Empty<Response>();
            int noIdx = -1;
            for (int i = 0; i < responses.Length; i++)
            {
                if (string.Equals(responses[i].responseKey, "No", StringComparison.OrdinalIgnoreCase))
                {
                    noIdx = i;
                    break;
                }
            }
            if (noIdx < 0)
                return Result(actionId, false, level, actionType, 0, "NO_CANCEL_CHOICE", "Question dialogue has no 'No' response.");
            SetField(db, "selectedResponse", noIdx);
            var ccs = GetField<List<ClickableComponent>>(db, "responseCC");
            if (ccs != null && noIdx < ccs.Count && ccs[noIdx] != null && ccs[noIdx].bounds.Width > 0 && ccs[noIdx].bounds.Height > 0)
            {
                var center = ccs[noIdx].bounds.Center;
                db.receiveLeftClick(center.X, center.Y, playSound: false);
                return Result(actionId, true, level, actionType, 1, null, $"cancelled dialogue via click idx={noIdx}");
            }
            db.receiveKeyPress(Microsoft.Xna.Framework.Input.Keys.Escape);
            return Result(actionId, true, level, actionType, 1, null, "cancelled dialogue via Escape");
        }

        if (!menu!.readyToClose())
            return Result(actionId, false, level, actionType, 0, "MENU_NOT_CLOSABLE", $"Menu {menu.GetType().Name} is not ready to close.");
        menu.receiveKeyPress(Microsoft.Xna.Framework.Input.Keys.Escape);
        return Result(actionId, true, level, actionType, 1, null, $"sent Escape to {menu.GetType().Name}");
    }
}
