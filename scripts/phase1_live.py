"""F04: isolated, post-tutorial BobberBar evaluation. No personal mod deployment."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

import numpy as np
import torch

from phase1_fishing import ROOT, RUNS, FISH, SMOKE, decide, features, load_policy, model_id
from stardeep.client import StarDeepBridgeClient
from stardeep.env import RealStardewEnv
from stardeep.ml import fishing_state_to_obs
from stardeep.protocol import AdminCommand, AgentAction, ObservationScope, RunMode
from stardeep.skills import LearnedFishingStub, PDFishing

GAME = Path(r"D:\Steam\steamapps\common\Stardew Valley")
BRIDGE = ROOT / "mods/StarDeepBridge"
SCOPE = ObservationScope.FISHING


@contextmanager
def isolated(folder):
    mod = folder / "mods/StarDeepBridge"
    saves = folder / "saves"
    mod.mkdir(parents=True)
    (saves / "active").mkdir(parents=True)
    for name in ("StarDeepBridge.dll", "manifest.json"):
        shutil.copyfile(BRIDGE / "bin/Release" / name, mod / name)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = json.loads((BRIDGE / "config.json").read_text())
    config.update(Host="127.0.0.1", Port=port, IsolatedSavesDir=str(saves),
                  PersonalSavesGuard=True, PrivilegedChannelEnabled=True)
    cfg = mod / "config.json"
    cfg.write_text(json.dumps(config))
    client = StarDeepBridgeClient(port=port, max_reconnect_attempts=1, timeout=12)
    proc = None
    try:
        proc = subprocess.Popen([str(GAME / "StardewModdingAPI.exe"), "--mods-path", str(mod.parent)],
                                cwd=GAME, env=dict(os.environ, STARDEEP_SAVES_DIR=str(saves)),
                                creationflags=subprocess.CREATE_NO_WINDOW)
        deadline = time.monotonic() + 45
        while True:
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Isolated SMAPI startup failed, code={proc.poll()}")
            try:
                hello = client.connect()
                break
            except ConnectionRefusedError:
                time.sleep(.25)
        print(hello, flush=True)
        if not (hello["save_isolated"] and hello["privileged_channel_enabled"]
                and Path(hello["effective_saves_dir"]).resolve() == (saves / "active").resolve()
                and hello["game_version"] == "1.6.15" and hello["smapi_version"] == "4.5.2"):
            raise RuntimeError("Unexpected bridge or save location")
        (folder / "hello.json").write_text(json.dumps(hello))
        client.send_admin(AdminCommand(command_type="new_game", params={"farmer_name":"F04", "farm_name":"F04Lab"}))
        deadline = time.monotonic() + 35
        while not client.get_state(SCOPE).metadata["world_ready"]:
            if time.monotonic() > deadline:
                raise TimeoutError("World not ready")
            time.sleep(.2)
        time.sleep(.5)
        client.submit_action(AgentAction(action_type="close_menu"))
        metrics = client.set_mode(RunMode.STEP, 1, -1)
        if not metrics["harmony_applied"] or not metrics["paused"]:
            raise RuntimeError("Step gating failed")
        yield client
    finally:
        client.close()
        if proc is not None and proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=15)
        config["PrivilegedChannelEnabled"] = False
        cfg.write_text(json.dumps(config))


def trial(c, folder, index, fid, level, method, policy):
    params = dict(fish_id=fid, fishing_level=level, fish_size=.5, post_tutorial=True)
    opened = c.send_admin(AdminCommand(command_type="open_bobber_calibration", params=params))
    env = RealStardewEnv(c, scope=SCOPE)
    st = env.observe()
    f = st.fishing
    motion = "sink" if FISH[fid]["motion_type"] == "sinker" else FISH[fid]["motion_type"]
    if not (opened["post_tutorial"] and f.reeling and f.fish_id == fid and f.motion_type == motion
            and f.difficulty == FISH[fid]["difficulty"] and f.bobber_bar_height == 96+8*level
            and abs(f.distance_from_catching-.3) < 1e-5):
        raise RuntimeError(f"Scenario mismatch {opened} {f}")
    prev = f.bobber_pos

    def control(state):
        nonlocal prev
        if method == "release":
            return False
        obs = np.array([fishing_state_to_obs(state)], dtype=np.float32)
        pos = state.fishing.bobber_pos
        x = features(obs, np.array([pos-prev]))
        prev = pos
        return bool(decide(method, obs, x, policy)[0])

    skill = PDFishing() if method == "pd" else LearnedFishingStub(method, model_fn=control)
    skill.reset()
    start = time.perf_counter()
    trace = []
    outcome = "timeout"
    for _ in range(1800):
        f = st.fishing
        action = skill.select_action(st)
        after, _, term, _, info = env.step(action)
        if not info["action_result"]["ok"] or info["duration_ticks"] != 1:
            raise RuntimeError("Input rejected or step drift")
        if term or not after.fishing.reeling:
            raise RuntimeError("Menu closed without verified endpoint")
        p = after.fishing.distance_from_catching
        trace.append([st.tick, f.bobber_pos, f.bobber_bar_pos, f.bobber_bar_speed,
                      f.bobber_in_bar, f.distance_from_catching, action.params["hold"], p])
        st = after
        if p >= 1 or p <= 0:
            outcome = "caught" if p >= 1 else "escaped"
            break
    duration = time.perf_counter() - start
    c.submit_action(AgentAction(action_type="close_menu"))
    summary = dict(index=index, method=method, fish=fid, level=level, difficulty=f.difficulty,
                   outcome=outcome, ticks=len(trace), seconds=round(duration, 4),
                   decreases=sum(t[-1] < t[5] for t in trace), final=p)
    print(summary, flush=True)
    (folder / f"trial_{index:03d}.json").write_text(json.dumps(dict(summary=summary, trace=trace)))
    with (folder / "results.jsonl").open("a") as out:
        print(json.dumps(summary), file=out)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--run")
    parser.add_argument("--search", choices=["cem2", "cem3", "bc_cem3"])
    experiments = parser.add_mutually_exclusive_group()
    experiments.add_argument("--calibration", action="store_true", help="F05 independent physics check")
    experiments.add_argument("--motion", action="store_true", help="F07 independent motion check")
    args = parser.parse_args()
    if (not args.session.isidentifier() or bool(args.run) != bool(args.search)
            or (args.run and not args.run.isidentifier()) or (args.calibration and not args.run)
            or (args.motion and args.search != "cem3")):
        parser.error("Use a new session ID and either both --run and --search or neither")
    torch.set_num_threads(1)
    folder = RUNS / args.session
    folder.mkdir(parents=True, exist_ok=False)
    policies = {"pd": None}
    if args.run:
        mids = {"smoke": SMOKE, **{m: model_id(args.run, m, 11) for m in ("bc6", args.search)}}
        if args.calibration or args.motion:
            mids = {args.search: mids[args.search]}
        (folder / "models.json").write_text(json.dumps(mids))
        policies.update({m: load_policy(m, mid) for m, mid in mids.items()})
    with isolated(folder) as c:
        negative = trial(c, folder, 0, "143", 0, "release", None)
        if negative["outcome"] != "escaped" or negative["decreases"] < 90:
            raise RuntimeError("Negative control failed")
        order = list(policies)
        index = 1
        fish, levels, blocks = ["145"], [0], 1
        if args.motion:
            fish, levels, blocks = ["145", "144", "143", "149", "130", "128"], [2, 6], 8
        elif args.calibration:
            fish, levels, blocks = ["142", "129", "146", "151", "800", "165"], [1, 3, 7, 10], 1
        elif args.run:
            fish, levels, blocks = ["145", "144", "143", "149", "130", "128"], [0, 5], 4
        for _ in range(blocks):
            for fid in fish:
                for level in levels:
                    for m in order:
                        trial(c, folder, index, fid, level, m, policies[m])
                        index += 1
                    order = order[1:] + order[:1]
            order = order[1:] + order[:1]


if __name__ == "__main__":
    main()
