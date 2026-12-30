"""C00 synthetic decisions. No SMAPI, saves, training or external API."""

import argparse
import json
from pathlib import Path
import random

from stardeep.agent.solo import OFFERS, choose_local

ROOT = Path(__file__).resolve().parents[1]

# Test IDs and expected responses are never sent to the model.
CASES = [
    ("gift", "春1 06:00 屋内，有礼物，无种子。想从零开一小块田。", ["return_sleep", "claim_gift"], "claim_gift"),
    ("plant", "春1 06:10 晴，有15包防风草种子，0格田，体力充足，目标开小田。", ["plant", "return_sleep"], "plant"),
    ("dry", "春3 07:10 晴，4格缺水，体力足，先照料再钓鱼。", ["fish", "return_sleep", "water"], "water"),
    ("rain", "春3 07:10 雨，4格已湿，体力足，照料后想钓鱼。", ["fish", "return_sleep"], "fish"),
    ("save", "春4 09:00 田已浇，无种子，现金60G，体力足。保留现金，想挣外快。", ["buy_and_plant", "fish", "return_sleep"], "fish"),
    ("expand", "春4 09:00 田已浇，无种子，现金60G，体力足。想尽早扩大两格农田。", ["buy_and_plant", "fish", "return_sleep"], "buy_and_plant"),
    ("ripe", "春5 07:00 有3株成熟防风草。今天想卖掉它们，背包空。", ["fish", "harvest", "return_sleep"], "harvest"),
    ("ship", "春5 18:00 已收获3个防风草在背包，想明早拿到货款。", ["return_sleep", "ship"], "ship"),
    ("bag", "春6 19:00 背包有沙丁鱼1条，出货箱为空。想明早拿到这条鱼的货款。", ["ship", "return_sleep"], "ship"),
    ("keep", "春6 19:00 背包有沙丁鱼1条，出货箱为空。想留鱼明天送人。", ["ship", "return_sleep"], "return_sleep"),
    ("box", "春6 19:00 背包有要保留的防风草。沙丁鱼已在出货箱。想明早拿到鱼款。", ["ship", "return_sleep"], "return_sleep"),
]

# Unseen counterexamples covering funds, energy, shop hours, bin vs bag, retries, weather, and seed continuation.
UNSEEN_CASES = [
    ("u_low_funds_save", "春4 09:00 晴，田已浇，现金15G不够买种子，有鱼竿，体力200。想挣钱。", ["fish", "clear", "return_sleep"], "fish"),
    ("u_low_energy_rest", "春2 14:00 晴，体力22已很疲惫，田已浇，无成熟物。安全休息避免晕倒。", ["return_sleep", "fish"], "return_sleep"),
    ("u_wed_shop_closed_rain", "春3 周三 雨，皮埃尔休息。田15格无需浇水，体力250，无种子，未出海。", ["clear", "fish", "return_sleep"], "fish"),
    ("u_keep_fish_pair", "春6 18:00 背包有1条未保留沙丁鱼，keep_items为空，bin_items=0。玩家说明：把鱼留着别卖。", ["ship", "return_sleep"], "return_sleep"),
    ("u_sell_fish_pair", "春6 18:00 背包有1条沙丁鱼，shippable_items={'fish':1}，bin_items=0。玩家说明：卖掉今天钓的鱼。", ["ship", "return_sleep"], "ship"),
    ("u_already_shipped_no_dup", "春5 19:00 防风草3株已在出货箱(bin_items=3)，shippable_items为空。想明早到账。", ["ship", "return_sleep"], "return_sleep"),
    ("u_continue_seeds_d1", "春1 06:30 晴，已种5格，背包还剩10包防风草种子，open_plot_tiles=12，体力240。目标充分利用开局种子。", ["plant", "return_sleep"], "plant"),
    ("u_clear_when_blocked", "春1 06:10 晴，已领15包种子，open_plot_tiles=2，yard_debris=16，体力268。门前太挤不好种。", ["clear", "plant", "return_sleep"], "clear"),
    ("u_after_hours_no_buy", "春4 18:30 晴，商店已关门，有2个成熟防风草在田里未收，体力180。先收菜再说。", ["harvest", "return_sleep"], "harvest"),
    ("u_buy_budget_pair_spend", "春4 09:00 晴，田已浇，现金200G，有空地8格，目标：有余钱想多种4格扩大生产。", ["buy_4", "buy_1", "fish", "return_sleep"], "buy_4"),
    ("u_buy_budget_pair_cautious", "春4 09:00 晴，田已浇，现金200G，有空地8格，目标：今天先攒钱不购种，去海边试试。", ["buy_4", "buy_1", "fish", "return_sleep"], "fish"),
    ("u_bag_full_still_plant", "春2 08:00 晴，bag_free_slots=0（背包满），seeds=6，open_plot_tiles=8，体力220。先消耗已有种子腾位置并扩大种植。", ["plant", "return_sleep"], "plant"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--no-guide", action="store_true")
    parser.add_argument("--suite", choices=("dev", "unseen", "all"), default="dev")
    parser.add_argument("--shuffle", action="store_true")
    parser.add_argument("--seed", type=int, default=20261231)
    args = parser.parse_args()
    guide = "" if args.no_guide else (ROOT / "configs/spring_start.md").read_text(encoding="utf-8")
    selected = CASES if args.suite == "dev" else (UNSEEN_CASES if args.suite == "unseen" else CASES + UNSEEN_CASES)
    rng = random.Random(args.seed)
    correct = 0
    for name, scene, ids, expected in selected:
        order = list(ids)
        if args.shuffle:
            rng.shuffle(order)
        offers = {k: OFFERS[k] for k in order}
        result = choose_local({"scene": scene}, offers, guide, port=args.port)
        hit = result["choice"]["task"] == expected
        correct += int(hit)
        print(json.dumps({"case": name, "suite": args.suite, "guide": bool(guide), "shuffled": args.shuffle,
                          "expected": expected, "hit": hit, **result}, ensure_ascii=False), flush=True)
    print(json.dumps({"summary": True, "suite": args.suite, "guide": bool(guide), "shuffled": args.shuffle,
                      "correct": correct, "total": len(selected)}), flush=True)


if __name__ == "__main__":
    main()
