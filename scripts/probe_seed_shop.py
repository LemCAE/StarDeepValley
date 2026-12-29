"""Export the first-year seed shop's seasonal offers from a disposable isolated lab."""
import argparse
import json

from phase1_live import RUNS, SCOPE, AdminCommand, isolated


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    args = parser.parse_args()
    if not args.session.isidentifier():
        parser.error("Use a fresh session identifier")
    folder = RUNS / args.session
    folder.mkdir(parents=True)
    with isolated(folder) as c:
        before = c.get_state(SCOPE)
        command = AdminCommand(command_type="probe_seed_shop")
        prices = c.send_admin(command)
        if prices != c.send_admin(command):
            raise RuntimeError("Inconsistent prices at the same tick")
        after = c.get_state(SCOPE)
        if (before.tick, before.time, before.player) != (after.tick, after.time, after.player):
            raise RuntimeError("Game state changed during price probe")
        report = dict(game=c.bridge_info["game_version"], smapi=c.bridge_info["smapi_version"],
                      source="ShopBuilder.GetShopStock/SeedShop", year=before.time.year,
                      day=before.time.day_of_month, prices=prices)
        data = json.dumps(report, indent=2, sort_keys=True)
        (folder/"seed_shop.json").write_text(data + "\n")
        print(data)


if __name__ == "__main__":
    main()
