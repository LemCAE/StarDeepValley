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

    public StateExtractor(BridgeConfig config, RunModeController runMode)
    {
        _config = config;
        _runMode = runMode;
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
            ["metadata"] = new Dictionary<string, object?>
            {
                ["world_ready"] = Context.IsWorldReady,
                ["harmony_applied"] = _runMode.HarmonyApplied,
            },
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
            ["weather"] = Game1.isRaining ? (Game1.isLightning ? "Storm" : "Rain") : "Sun",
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
        var interactables = new List<Dictionary<string, object?>>();
        var refill = new List<int[]>();

        for (int y = oy; y < oy + h; y++)
        {
            var row = new List<int>(Math.Max(w, 0));
            for (int x = ox; x < ox + w; x++)
            {
                var tileVec = new Vector2(x, y);
                if (loc.CanRefillWateringCanOnTile(x,y))
                    refill.Add(new[] {x,y});
                bool passable = loc.isTilePassable(new xTile.Dimensions.Location(x, y), Game1.viewport)
                    && !loc.Objects.ContainsKey(tileVec);
                row.Add(passable ? 1 : 0);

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
        }

        return new Dictionary<string, object?>
        {
            ["name"] = loc.NameOrUniqueName,
            ["width"] = Math.Max(w, 0),
            ["height"] = Math.Max(h, 0),
            ["origin_x"] = ox,
            ["origin_y"] = oy,
            ["passable_grid"] = grid,
            ["refill_tiles"] = refill,
            ["interactables"] = interactables,
        };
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
                    ["name"] = c.indexOfHarvest.Value ?? "Crop",
                    ["phase"] = c.currentPhase.Value,
                    ["days_in_phase"] = c.dayOfCurrentPhase.Value,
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

        int shippingValue = 0;
        foreach (var item in farm.getShippingBin(Game1.player))
            shippingValue += item.salePrice() * item.Stack;

        return new Dictionary<string, object?>
        {
            ["tilled_tiles"] = tilled,
            ["watered_tiles"] = watered,
            ["crops"] = crops,
            ["sprinklers"] = sprinklers,
            ["machines"] = machines,
            ["buildings"] = buildings,
            ["shipping_bin_value"] = shippingValue,
        };
    }

    private static Dictionary<string, object?> ExtractFishing()
    {
        var rod = Game1.player?.CurrentTool as FishingRod;
        bool barActive = Game1.activeClickableMenu is BobberBar;
        var data = new Dictionary<string, object?>
        {
            ["active"] = barActive || (rod != null && (rod.isFishing || rod.isCasting || rod.isNibbling || rod.isReeling)),
            ["casting"] = rod?.isCasting ?? false,
            ["nibbling"] = rod?.isNibbling ?? false,
            ["reeling"] = barActive || (rod?.isReeling ?? false),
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

    private static Dictionary<string, object?> ExtractMenu()
    {
        var menu = Game1.activeClickableMenu;
        return new Dictionary<string, object?>
        {
            ["active_menu"] = menu?.GetType().Name,
            ["is_dialogue"] = menu is DialogueBox,
            ["is_shop"] = menu is ShopMenu,
            ["is_title_screen"] = menu is TitleMenu,
            ["is_shipping_screen"] = menu is ShippingMenu,
            ["choices"] = Array.Empty<string>(),
        };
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

    private static T? ReadField<T>(object target, string fieldName)
    {
        var f = target.GetType().GetField(fieldName, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic);
        if (f == null) return default;
        object? val = f.GetValue(target);
        return val is T typed ? typed : default;
    }
}
