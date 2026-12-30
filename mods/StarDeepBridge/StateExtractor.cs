using System.Reflection;
using Microsoft.Xna.Framework;
using StardewModdingAPI;
using StardewValley;
using StardewValley.Locations;
using StardewValley.Menus;
using StardewValley.Monsters;
using StardewValley.TerrainFeatures;
using StardewValley.Tools;

namespace StarDeepBridge;

/// <summary>
/// Extracts layered structured GameState snapshots matching protocol v0.1.0.
/// Never exposes Game1.random internal state or unannounced future RNG events.
/// </summary>
public sealed class StateExtractor
{
    private readonly BridgeConfig _config;
    private readonly RunModeController _runMode;
    private Func<long>? _eventSeqProvider;
    private Func<bool>? _adminLockedProvider;

    public StateExtractor(BridgeConfig config, RunModeController runMode)
    {
        _config = config;
        _runMode = runMode;
    }

    public void SetRuntimeProviders(Func<long> eventSeqProvider, Func<bool> adminLockedProvider)
    {
        _eventSeqProvider = eventSeqProvider;
        _adminLockedProvider = adminLockedProvider;
    }

    public static string GetWeatherName()
    {
        if (Game1.isGreenRain) return "GreenRain";
        if (Game1.isLightning) return "Storm";
        if (Game1.isRaining) return "Rain";
        if (Game1.isSnowing) return "Snow";
        if (Game1.isDebrisWeather) return "Wind";
        if (Utility.isFestivalDay(Game1.dayOfMonth, Game1.season)) return "Festival";
        return "Sun";
    }

    public Dictionary<string, object?> Extract(string scope = "compact")
    {
        scope = string.IsNullOrWhiteSpace(scope) ? "compact" : scope.Trim().ToLowerInvariant();
        var state = new Dictionary<string, object?>
        {
            ["schema_version"] = ProtocolConstants.Version,
            ["tick"] = _runMode.LogicTicksTotal,
            ["run_mode"] = _runMode.Mode,
            ["paused"] = _runMode.Paused,
            ["observation_scope"] = scope,
            ["player"] = ExtractPlayer(includeInventory: scope != "minimal"),
            ["time"] = ExtractTime(),
            ["menu"] = ExtractMenu(),
            ["event"] = ExtractEvent(),
            ["metadata"] = ExtractMetadata(),
        };

        if (!Context.IsWorldReady)
            return state;

        switch (scope)
        {
            case "minimal":
                break;
            case "compact":
                state["fishing"] = ExtractFishing();
                state["quests"] = ExtractQuests();
                break;
            case "fishing":
                state["fishing"] = ExtractFishing();
                break;
            case "farming":
                state["farm"] = ExtractFarm();
                state["map"] = ExtractLocalMap();
                break;
            case "mine":
                state["mine"] = ExtractMine();
                state["map"] = ExtractLocalMap();
                break;
            case "social":
                state["npcs"] = ExtractNpcs();
                state["quests"] = ExtractQuests();
                break;
            case "full":
                state["map"] = ExtractLocalMap();
                state["npcs"] = ExtractNpcs();
                state["farm"] = ExtractFarm();
                state["fishing"] = ExtractFishing();
                state["mine"] = ExtractMine();
                state["quests"] = ExtractQuests();
                break;
            default:
                state["fishing"] = ExtractFishing();
                break;
        }

        return state;
    }

    private static Dictionary<string, object?> ExtractPlayer(bool includeInventory)
    {
        if (!Context.IsWorldReady || Game1.player == null)
        {
            return new Dictionary<string, object?>
            {
                ["name"] = "",
                ["location"] = "TitleScreen",
                ["can_move"] = false,
            };
        }

        var p = Game1.player;
        var inv = new List<Dictionary<string, object?>>();
        if (includeInventory)
        {
            for (int i = 0; i < p.Items.Count; i++)
            {
                var item = p.Items[i];
                if (item == null) continue;
                inv.Add(new Dictionary<string, object?>
                {
                    ["slot"] = i,
                    ["item_id"] = item.QualifiedItemId ?? item.ItemId,
                    ["name"] = item.Name,
                    ["category"] = item.Category.ToString(),
                    ["quantity"] = item.Stack,
                    ["quality"] = item.Quality,
                    ["sell_price"] = item.salePrice(),
                    ["is_tool"] = item is Tool,
                    ["upgrade_level"] = item is Tool t ? t.UpgradeLevel : 0,
                });
            }
        }

        return new Dictionary<string, object?>
        {
            ["name"] = p.Name,
            ["location"] = p.currentLocation?.NameOrUniqueName ?? "",
            ["x"] = Math.Round(p.Position.X, 2),
            ["y"] = Math.Round(p.Position.Y, 2),
            ["tile_x"] = (int)p.Tile.X,
            ["tile_y"] = (int)p.Tile.Y,
            ["facing"] = p.FacingDirection,
            ["stamina"] = Math.Round(p.Stamina, 2),
            ["max_stamina"] = p.MaxStamina,
            ["health"] = p.health,
            ["max_health"] = p.maxHealth,
            ["money"] = p.Money,
            ["total_earnings"] = p.totalMoneyEarned,
            ["current_tool_index"] = p.CurrentToolIndex,
            ["active_tool"] = p.CurrentTool?.Name,
            ["using_tool"] = p.UsingTool,
            ["water_left"] = p.Items.OfType<WateringCan>().FirstOrDefault()?.WaterLeft,
            ["is_moving"] = p.isMoving(),
            ["can_move"] = p.CanMove,
            ["is_in_bed"] = p.isInBed.Value,
            ["passed_out"] = p.passedOut,
            ["skills"] = new Dictionary<string, object?>
            {
                ["farming"] = p.FarmingLevel,
                ["fishing"] = p.FishingLevel,
                ["foraging"] = p.ForagingLevel,
                ["mining"] = p.MiningLevel,
                ["combat"] = p.CombatLevel,
                ["farming_xp"] = p.experiencePoints[0],
                ["fishing_xp"] = p.experiencePoints[1],
                ["foraging_xp"] = p.experiencePoints[2],
                ["mining_xp"] = p.experiencePoints[3],
                ["combat_xp"] = p.experiencePoints[4],
            },
            ["inventory"] = inv,
            ["equipment"] = new Dictionary<string, object?>
            {
                ["hat"] = p.hat.Value?.Name,
                ["boots"] = p.boots.Value?.Name,
                ["left_ring"] = p.leftRing.Value?.Name,
                ["right_ring"] = p.rightRing.Value?.Name,
            },
        };
    }

    private static Dictionary<string, object?> ExtractTime()
    {
        if (!Context.IsWorldReady)
            return new Dictionary<string, object?>();

        return new Dictionary<string, object?>
        {
            ["year"] = Game1.year,
            ["season"] = Game1.currentSeason,
            ["day_of_month"] = Game1.dayOfMonth,
            ["days_played"] = (int)Game1.stats.DaysPlayed,
            ["time_of_day"] = Game1.timeOfDay,
            ["weather"] = GetWeatherName(),
            ["is_raining"] = Game1.isRaining || Game1.isGreenRain,
            ["tomorrow_weather"] = Game1.weatherForTomorrow,
            ["daily_luck"] = Math.Round(Game1.player?.DailyLuck ?? 0.0, 4),
            ["is_outdoor"] = Game1.currentLocation?.IsOutdoors ?? false,
        };
    }

    private Dictionary<string, object?> ExtractLocalMap()
    {
        var loc = Game1.currentLocation;
        if (loc == null)
            return new Dictionary<string, object?>();

        int r = Math.Clamp(_config.LocalMapWindowRadius, 4, 24);
        int px = (int)Game1.player.Tile.X;
        int py = (int)Game1.player.Tile.Y;
        int ox = Math.Max(0, px - r);
        int oy = Math.Max(0, py - r);
        int mapW = loc.Map?.Layers.Count > 0 ? loc.Map.Layers[0].LayerWidth : 0;
        int mapH = loc.Map?.Layers.Count > 0 ? loc.Map.Layers[0].LayerHeight : 0;
        int w = Math.Min(mapW - ox, r * 2 + 1);
        int h = Math.Min(mapH - oy, r * 2 + 1);

        var grid = new List<List<int>>();
        var digGrid = new List<List<int>>();
        var interactables = new List<Dictionary<string, object?>>();
        var refill = new List<int[]>();
        var fishable = new List<int[]>();

        for (int y = oy; y < oy + h; y++)
        {
            var row = new List<int>(Math.Max(w, 0));
            var digRow = new List<int>(Math.Max(w, 0));
            for (int x = ox; x < ox + w; x++)
            {
                var tileVec = new Vector2(x, y);
                if (loc.CanRefillWateringCanOnTile(x,y))
                    refill.Add(new[] {x,y});
                if (loc.isTileFishable(x, y))
                    fishable.Add(new[] { x, y });
                bool passable = IsWalkableTile(loc, x, y);
                bool diggable = passable
                    && loc.doesTileHaveProperty(x, y, "Diggable", "Back") != null
                    && !loc.terrainFeatures.ContainsKey(tileVec);
                row.Add(passable ? 1 : 0);
                digRow.Add(diggable ? 1 : 0);

                if (loc.Objects.TryGetValue(tileVec, out var obj))
                {
                    interactables.Add(new Dictionary<string, object?>
                    {
                        ["tile_x"] = x,
                        ["tile_y"] = y,
                        ["object_id"] = obj.QualifiedItemId ?? obj.ItemId,
                        ["name"] = obj.Name,
                        ["kind"] = obj.bigCraftable.Value ? "machine" : (obj.IsSpawnedObject ? "forage" : "object"),
                        ["interactable"] = true,
                    });
                }
            }
            grid.Add(row);
            digGrid.Add(digRow);
        }

        var doors = new List<Dictionary<string, object?>>();
        foreach (var dp in loc.doors.Pairs)
        {
            doors.Add(new Dictionary<string, object?>
            {
                ["x"] = dp.Key.X,
                ["y"] = dp.Key.Y,
                ["target"] = dp.Value,
            });
        }
        var warps = new List<Dictionary<string, object?>>();
        foreach (var wp in loc.warps)
        {
            warps.Add(new Dictionary<string, object?>
            {
                ["x"] = wp.X,
                ["y"] = wp.Y,
                ["target_name"] = wp.TargetName,
                ["target_x"] = wp.TargetX,
                ["target_y"] = wp.TargetY,
            });
        }

        var mapData = new Dictionary<string, object?>
        {
            ["name"] = loc.NameOrUniqueName,
            ["width"] = Math.Max(w, 0),
            ["height"] = Math.Max(h, 0),
            ["origin_x"] = ox,
            ["origin_y"] = oy,
            ["passable_grid"] = grid,
            ["diggable_grid"] = digGrid,
            ["refill_tiles"] = refill,
            ["fishable_tiles"] = fishable,
            ["interactables"] = interactables,
            ["doors"] = doors,
            ["warps"] = warps,
        };

        if (loc is FarmHouse fh)
        {
            mapData["is_farm_house"] = true;
            var bedSpot = fh.GetPlayerBedSpot();
            mapData["bed_spot"] = new[] { bedSpot.X, bedSpot.Y };
            var bedTiles = new List<int[]>();
            var bed = fh.GetPlayerBed();
            if (bed != null)
            {
                var bb = bed.GetBoundingBox();
                int x0 = bb.Left / 64;
                int y0 = bb.Top / 64;
                int x1 = (bb.Right - 1) / 64;
                int y1 = (bb.Bottom - 1) / 64;
                for (int by = y0; by <= y1; by++)
                    for (int bx = x0; bx <= x1; bx++)
                        bedTiles.Add(new[] { bx, by });
                mapData["bed_bounds"] = new[] { bb.Left, bb.Top, bb.Right, bb.Bottom };
            }
            mapData["bed_tiles"] = bedTiles;
        }

        return mapData;
    }

    private static List<Dictionary<string, object?>> ExtractNpcs()
    {
        var result = new List<Dictionary<string, object?>>();
        foreach (var npc in Utility.getAllCharacters())
        {
            if (npc == null || !npc.IsVillager) continue;
            Game1.player.friendshipData.TryGetValue(npc.Name, out var fs);
            result.Add(new Dictionary<string, object?>
            {
                ["name"] = npc.Name,
                ["location"] = npc.currentLocation?.NameOrUniqueName ?? "",
                ["tile_x"] = (int)npc.Tile.X,
                ["tile_y"] = (int)npc.Tile.Y,
                ["facing"] = npc.FacingDirection,
                ["friendship_points"] = fs?.Points ?? 0,
                ["hearts"] = (fs?.Points ?? 0) / 250,
                ["talked_today"] = fs?.TalkedToToday ?? false,
                ["gifts_today"] = fs?.GiftsToday ?? 0,
                ["known_schedule"] = npc.ScheduleKey,
            });
        }
        return result;
    }

    private static Dictionary<string, object?> ExtractFarm()
    {
        var farm = Game1.getFarm();
        if (farm == null)
            return new Dictionary<string, object?>();

        var tilled = new List<int[]>();
        var watered = new List<int[]>();
        var crops = new List<Dictionary<string, object?>>();
        var sprinklers = new List<object[]>();
        var machines = new List<Dictionary<string, object?>>();
        var buildings = new List<Dictionary<string, object?>>();

        foreach (var pair in farm.terrainFeatures.Pairs)
        {
            if (pair.Value is not HoeDirt dirt) continue;
            int tx = (int)pair.Key.X;
            int ty = (int)pair.Key.Y;
            tilled.Add(new[] { tx, ty });
            if (dirt.state.Value == HoeDirt.watered)
                watered.Add(new[] { tx, ty });

            if (dirt.crop != null)
            {
                var c = dirt.crop;
                bool ready = c.currentPhase.Value >= c.phaseDays.Count - 1 && !c.dead.Value;
                crops.Add(new Dictionary<string, object?>
                {
                    ["tile_x"] = tx,
                    ["tile_y"] = ty,
                    ["crop_id"] = c.indexOfHarvest.Value ?? "",
                    ["harvest_item_id"] = c.indexOfHarvest.Value ?? "",
                    ["seed_id"] = c.netSeedIndex.Value ?? "",
                    ["name"] = c.indexOfHarvest.Value ?? "Crop",
                    ["phase"] = c.currentPhase.Value,
                    ["days_in_phase"] = c.dayOfCurrentPhase.Value,
                    ["phase_days"] = c.phaseDays.ToList(),
                    ["full_grown"] = c.fullyGrown.Value,
                    ["fertilizer"] = dirt.fertilizer.Value ?? "",
                    ["watered"] = dirt.state.Value == HoeDirt.watered,
                    ["ready_to_harvest"] = ready,
                    ["dead"] = c.dead.Value,
                });
            }
        }

        foreach (var pair in farm.Objects.Pairs)
        {
            var obj = pair.Value;
            int tx = (int)pair.Key.X;
            int ty = (int)pair.Key.Y;
            if (obj.IsSprinkler())
                sprinklers.Add(new object[] { tx, ty, obj.Name });
            else if (obj.bigCraftable.Value)
                machines.Add(new Dictionary<string, object?>
                {
                    ["tile_x"] = tx,
                    ["tile_y"] = ty,
                    ["name"] = obj.Name,
                    ["held_item"] = obj.heldObject.Value?.Name,
                    ["minutes_remaining"] = obj.MinutesUntilReady,
                    ["ready_for_harvest"] = obj.readyForHarvest.Value,
                });
        }

        foreach (var b in farm.buildings)
        {
            buildings.Add(new Dictionary<string, object?>
            {
                ["name"] = b.buildingType.Value,
                ["building_type"] = b.buildingType.Value,
                ["tile_x"] = b.tileX.Value,
                ["tile_y"] = b.tileY.Value,
                ["width"] = b.tilesWide.Value,
                ["height"] = b.tilesHigh.Value,
            });
        }

        var shippingItems = new List<Dictionary<string, object?>>();
        int shippingValue = 0;
        foreach (var item in farm.getShippingBin(Game1.player))
        {
            if (item == null) continue;
            shippingValue += item.salePrice() * item.Stack;
            shippingItems.Add(new Dictionary<string, object?>
            {
                ["item_id"] = item.QualifiedItemId ?? item.ItemId,
                ["name"] = item.Name,
                ["quantity"] = item.Stack,
                ["quality"] = item.Quality,
                ["sell_price"] = item.salePrice(),
            });
        }

        var binLoc = farm.GetStarterShippingBinLocation();
        var fhEntry = farm.GetMainFarmHouseEntry();
        return new Dictionary<string, object?>
        {
            ["tilled_tiles"] = tilled,
            ["watered_tiles"] = watered,
            ["crops"] = crops,
            ["sprinklers"] = sprinklers,
            ["machines"] = machines,
            ["buildings"] = buildings,
            ["shipping_bin_location"] = new[] { (int)binLoc.X, (int)binLoc.Y },
            ["farmhouse_entry"] = new[] { fhEntry.X, fhEntry.Y },
            ["shipping_bin_value"] = shippingValue,
            ["shipping_bin_items"] = shippingItems,
        };
    }

    private static Dictionary<string, object?> ExtractFishing()
    {
        var rod = Game1.player?.CurrentTool as FishingRod;
        bool barActive = Game1.activeClickableMenu is BobberBar;
        var data = new Dictionary<string, object?>
        {
            ["active"] = barActive || (rod != null && (rod.isFishing || rod.isCasting || rod.isNibbling || rod.isReeling || rod.isTimingCast || rod.castedButBobberStillInAir || rod.hit || rod.fishCaught)),
            ["casting"] = rod?.isCasting ?? false,
            ["timing_cast"] = rod?.isTimingCast ?? false,
            ["casted_in_air"] = rod?.castedButBobberStillInAir ?? false,
            ["is_fishing"] = rod?.isFishing ?? false,
            ["nibbling"] = rod?.isNibbling ?? false,
            ["hit"] = rod?.hit ?? false,
            ["fish_caught"] = rod?.fishCaught ?? false,
            ["showing_treasure"] = rod?.showingTreasure ?? false,
            ["reeling"] = barActive || (rod?.isReeling ?? false),
            ["bobber_tile_x"] = rod != null ? (int)(rod.bobber.X / 64f) : -1,
            ["bobber_tile_y"] = rod != null ? (int)(rod.bobber.Y / 64f) : -1,
        };

        if (Game1.activeClickableMenu is BobberBar bar)
        {
            data["bobber_pos"] = ReadField<float>(bar, "bobberPosition");
            data["bobber_bar_pos"] = ReadField<float>(bar, "bobberBarPos");
            data["bobber_bar_height"] = ReadField<int>(bar, "bobberBarHeight");
            data["bobber_bar_speed"] = ReadField<float>(bar, "bobberBarSpeed");
            data["distance_from_catching"] = ReadField<float>(bar, "distanceFromCatching");
            data["bobber_in_bar"] = ReadField<bool>(bar, "bobberInBar");
            data["fish_id"] = ReadField<string>(bar, "whichFish");
            data["difficulty"] = ReadField<float>(bar, "difficulty");
            int motionType = ReadField<int>(bar, "motionType");
            data["motion_type"] = motionType switch
            {
                1 => "dart",
                2 => "smooth",
                3 => "sink",
                4 => "floater",
                _ => "mixed",
            };
            data["treasure_present"] = ReadField<bool>(bar, "treasure");
            data["treasure_pos"] = ReadField<float>(bar, "treasurePosition");
            data["treasure_catch_level"] = ReadField<float>(bar, "treasureCatchLevel");
            data["treasure_caught"] = ReadField<bool>(bar, "treasureCaught");
            data["perfect"] = ReadField<bool>(bar, "perfect");
            data["handle_fish"] = ReadField<bool>(bar, "handledFishResult");
        }

        return data;
    }

    private static Dictionary<string, object?> ExtractMine()
    {
        if (Game1.currentLocation is not MineShaft mine)
            return new Dictionary<string, object?> { ["in_mine"] = false };

        var monsters = new List<Dictionary<string, object?>>();
        foreach (var npc in mine.characters)
        {
            if (npc is not Monster m) continue;
            monsters.Add(new Dictionary<string, object?>
            {
                ["monster_id"] = m.Name,
                ["name"] = m.Name,
                ["tile_x"] = Math.Round(m.Tile.X, 2),
                ["tile_y"] = Math.Round(m.Tile.Y, 2),
                ["health"] = m.Health,
                ["max_health"] = m.MaxHealth,
                ["damage"] = m.DamageToFarmer,
            });
        }

        return new Dictionary<string, object?>
        {
            ["in_mine"] = true,
            ["mine_level"] = mine.mineLevel,
            ["ladder_found"] = mine.ladderHasSpawned,
            ["monsters"] = monsters,
        };
    }

    private Dictionary<string, object?> ExtractMetadata()
    {
        bool worldReady = Context.IsWorldReady;
        bool isSaving = Game1.game1?.IsSaving ?? false;
        bool newDay = Game1.newDay;
        bool fadeToBlack = Game1.fadeToBlack;
        bool inSaveMenu = Game1.activeClickableMenu is SaveGameMenu;
        // Guard newDaySync.hasStarted(): it calls NetSynchronizer.processMessages() which blocks ~16.7ms during daytime!
        var nds = Game1.newDaySync;
        bool syncActive = (newDay || isSaving || inSaveMenu)
            && nds != null
            && nds.hasStarted()
            && !nds.hasFinished();
        string saveStage = !worldReady ? "title"
            : (isSaving || inSaveMenu) ? "saving"
            : syncActive ? "day_sync"
            : newDay ? "new_day"
            : fadeToBlack ? "fade"
            : "ready";

        return new Dictionary<string, object?>
        {
            ["world_ready"] = worldReady,
            ["harmony_applied"] = _runMode.HarmonyApplied,
            ["save_folder_name"] = Constants.SaveFolderName,
            ["is_saving"] = isSaving || inSaveMenu,
            ["new_day"] = newDay,
            ["new_day_sync_active"] = syncActive,
            ["showing_end_of_night"] = Game1.showingEndOfNightStuff,
            ["end_of_night_menus_count"] = Game1.endOfNightMenus?.Count ?? 0,
            ["fade_to_black"] = fadeToBlack,
            ["fade_to_black_alpha"] = Math.Round(Game1.fadeToBlackAlpha, 3),
            ["save_stage"] = saveStage,
            ["admin_locked"] = _adminLockedProvider?.Invoke() ?? false,
            ["event_seq"] = _eventSeqProvider?.Invoke() ?? 0,
            ["pending_steps"] = _runMode.PendingSteps,
            ["mailbox_count"] = Game1.mailbox?.Count ?? 0,
            ["mailbox_next"] = Game1.mailbox?.Count > 0 ? Game1.mailbox[0] : null,
        };
    }

    private static Dictionary<string, object?> ExtractMenu()
    {
        var menu = Game1.activeClickableMenu;
        var info = new Dictionary<string, object?>
        {
            ["active_menu"] = menu?.GetType().Name,
            ["is_dialogue"] = menu is DialogueBox,
            ["is_question"] = false,
            ["is_shop"] = menu is ShopMenu,
            ["is_title_screen"] = menu is TitleMenu,
            ["is_shipping_screen"] = menu is ShippingMenu,
            ["is_level_up"] = menu is LevelUpMenu,
            ["is_save_menu"] = menu is SaveGameMenu,
            ["choices"] = Array.Empty<string>(),
            ["choice_keys"] = Array.Empty<string>(),
        };

        if (menu is DialogueBox db)
        {
            bool isQuestion = ReadField<bool>(db, "isQuestion");
            var responses = ReadField<Response[]>(db, "responses") ?? Array.Empty<Response>();
            info["is_question"] = isQuestion;
            info["dialogue_text"] = db.getCurrentString() ?? "";
            info["selected_response"] = ReadField<int>(db, "selectedResponse");
            info["transitioning"] = ReadField<bool>(db, "transitioning");
            info["safety_timer"] = ReadField<int>(db, "safetyTimer");
            info["question_finish_pause_timer"] = ReadField<int>(db, "questionFinishPauseTimer");
            info["choices"] = responses.Select(r => r.responseText ?? "").ToList();
            info["choice_keys"] = responses.Select(r => r.responseKey ?? "").ToList();
        }
        else if (menu is ShippingMenu sm)
        {
            int introTimer = ReadField<int>(sm, "introTimer");
            bool outro = ReadField<bool>(sm, "outro");
            bool savedYet = ReadField<bool>(sm, "savedYet");
            var totals = ReadField<List<int>>(sm, "categoryTotals") ?? new List<int>();
            var catItems = ReadField<List<List<Item>>>(sm, "categoryItems") ?? new List<List<Item>>();
            var shipped = new List<Dictionary<string, object?>>();
            for (int c = 0; c < catItems.Count && c < ShippingMenu.total_category; c++)
            {
                if (catItems[c] == null) continue;
                foreach (var it in catItems[c])
                {
                    if (it == null) continue;
                    shipped.Add(new Dictionary<string, object?>
                    {
                        ["category_index"] = c,
                        ["item_id"] = it.QualifiedItemId ?? it.ItemId,
                        ["name"] = it.Name,
                        ["quantity"] = it.Stack,
                        ["quality"] = it.Quality,
                        ["sell_price"] = it.salePrice(),
                    });
                }
            }
            info["shipping_intro_done"] = introTimer <= 0;
            info["shipping_intro_timer"] = introTimer;
            info["shipping_outro"] = outro;
            info["shipping_saved_yet"] = savedYet;
            info["shipping_totals"] = totals;
            info["shipping_items"] = shipped;
        }
        else if (menu is LevelUpMenu lum)
        {
            info["level_up_is_active"] = ReadField<bool>(lum, "isActive");
            info["level_up_profession_chooser"] = ReadField<bool>(lum, "isProfessionChooser");
            info["level_up_timer"] = ReadField<int>(lum, "timerBeforeStart");
        }
        else if (menu is ShopMenu shop)
        {
            info["shop_id"] = shop.ShopId ?? "";
            info["shop_currency"] = shop.currency;
            var shopItems = new List<Dictionary<string, object?>>();
            for (int i = 0; i < shop.forSale.Count; i++)
            {
                var sal = shop.forSale[i];
                if (sal == null) continue;
                int price = 0;
                int stock = 0;
                if (shop.itemPriceAndStock != null && shop.itemPriceAndStock.TryGetValue(sal, out var stInfo))
                {
                    price = stInfo.Price;
                    stock = stInfo.Stock;
                }
                string itemId = sal is Item it ? (it.QualifiedItemId ?? it.ItemId) : sal.Name;
                shopItems.Add(new Dictionary<string, object?>
                {
                    ["index"] = i,
                    ["item_id"] = itemId,
                    ["name"] = sal.Name ?? "",
                    ["display_name"] = sal.DisplayName ?? "",
                    ["price"] = price,
                    ["stock"] = stock,
                });
            }
            info["shop_items"] = shopItems;
        }
        else if (menu is SaveGameMenu sgm)
        {
            info["save_complete_pause"] = ReadField<int>(sgm, "completePause");
            info["save_quit"] = ReadField<bool>(sgm, "quit");
        }

        return info;
    }

    private static List<Dictionary<string, object?>> ExtractQuests()
    {
        var list = new List<Dictionary<string, object?>>();
        foreach (var q in Game1.player.questLog)
        {
            list.Add(new Dictionary<string, object?>
            {
                ["quest_id"] = q.id.Value ?? "",
                ["title"] = q.GetName(),
                ["quest_type"] = q.GetType().Name,
                ["progress"] = q.currentObjective ?? "",
                ["completed"] = q.completed.Value,
            });
        }
        return list;
    }

    private static Dictionary<string, object?> ExtractEvent()
    {
        return new Dictionary<string, object?>
        {
            ["in_event"] = Game1.eventUp,
            ["event_id"] = Game1.CurrentEvent?.id,
            ["skippable"] = Game1.CurrentEvent?.skippable ?? false,
        };
    }

    public Dictionary<string, object?> ExtractFullMap()
    {
        var loc = Game1.currentLocation;
        if (loc == null || loc.Map == null || loc.Map.Layers.Count == 0)
            return new Dictionary<string, object?> { ["available"] = false, ["reason"] = "no_location" };
        // Keep procedural/unknown mine floors local-only.
        string typeName = loc.GetType().Name;
        if (typeName is "MineShaft" or "VolcanoDungeon")
            return new Dictionary<string, object?> { ["available"] = false, ["reason"] = "procedural_floor" };
        int mapW = loc.Map.Layers[0].LayerWidth;
        int mapH = loc.Map.Layers[0].LayerHeight;
        if (mapW <= 0 || mapH <= 0 || mapW * mapH > 40000)
            return new Dictionary<string, object?> { ["available"] = false, ["reason"] = "map_too_large" };
        var bits = new char[mapW * mapH];
        for (int y = 0; y < mapH; y++)
        {
            int rowOff = y * mapW;
            for (int x = 0; x < mapW; x++)
            {
                bool passable = IsWalkableTile(loc, x, y);
                bits[rowOff + x] = passable ? '1' : '0';
            }
        }
        var warps = new List<Dictionary<string, object?>>();
        foreach (var wp in loc.warps)
        {
            warps.Add(new Dictionary<string, object?>
            {
                ["x"] = wp.X,
                ["y"] = wp.Y,
                ["target_name"] = wp.TargetName,
                ["target_x"] = wp.TargetX,
                ["target_y"] = wp.TargetY,
            });
        }
        var doors = new List<Dictionary<string, object?>>();
        foreach (var dp in loc.doors.Pairs)
        {
            doors.Add(new Dictionary<string, object?>
            {
                ["x"] = dp.Key.X,
                ["y"] = dp.Key.Y,
                ["target"] = dp.Value,
            });
        }
        return new Dictionary<string, object?>
        {
            ["available"] = true,
            ["name"] = loc.NameOrUniqueName,
            ["width"] = mapW,
            ["height"] = mapH,
            ["passable_bits"] = new string(bits),
            ["warps"] = warps,
            ["doors"] = doors,
        };
    }

    private static bool IsWalkableTile(GameLocation loc, int x, int y)
    {
        var tileVec = new Vector2(x, y);
        // SDV 1.6 IsTileBlockedBy with CollisionMask.TerrainFeatures blocks Grass and HoeDirt.
        // Check non-terrain collisions normally, then honor TerrainFeature.isPassable(Game1.player)
        // so Trees/raised trellis stay blocked while Grass and Parsnip HoeDirt remain walkable.
        if (loc.IsTileBlockedBy(
            tileVec,
            CollisionMask.All & ~CollisionMask.TerrainFeatures,
            CollisionMask.Characters | CollisionMask.Farmers))
            return false;
        if (loc.terrainFeatures.TryGetValue(tileVec, out var tf) && tf != null && !tf.isPassable(Game1.player))
            return false;
        return true;
    }

    private static T? ReadField<T>(object target, string fieldName)
    {
        var f = target.GetType().GetField(fieldName, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
        if (f == null) return default;
        object? val = f.GetValue(target);
        return val is T typed ? typed : default;
    }
}
