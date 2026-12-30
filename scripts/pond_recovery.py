"""K09 stress probe. No resets after consuming the last water and hitting a stone."""
import argparse
import json

from pond_live import (Board, PondEnv, isolated, AgentAction, AdminCommand, ObservationScope,
                       RUNS, POND, PondJob, prepare, snapshot, seed_stocks)
from stardeep.sim.pond import HARVEST


def run(env):
    s = prepare(env,Board((64,30),(),(),640,3,1,True))
    env.start_trace()
    initial = snapshot(s)
    events = []
    def event(name):
        events.append(dict(name=name,after=snapshot(s),stocks=seed_stocks(s)))

    def perform(stance,crop=None,restart=False):
        nonlocal s
        params = dict(stance=stance,crop=crop)
        def start():
            job = PondJob()
            job.reset(params)
            if not job.can_initiate(s):
                raise RuntimeError("Cannot initiate option")
            return job
        job = start()
        reset = set()
        while not job.is_terminated(s)[0]:
            phase = job.phase(s)
            if restart and phase in ("plant","water") and phase not in reset and s.player.can_move:
                reset.add(phase)
                event("restart_before_"+phase)
                job = start()
            s = env.step(job.select_action(s))[0]
        if not job.is_terminated(s)[1] or (restart and len(reset)!=2):
            raise RuntimeError(job.is_terminated(s))

    perform((64,30),0)
    event("empty")
    if s.player.water_left!=0:
        raise RuntimeError("Expected empty can")
    s = env.step(AgentAction(action_type="move",params={"direction":1},repeat_ticks=24))[0]
    event("collision")
    if (s.player.tile_x,s.player.tile_y)!=(64,30):
        raise RuntimeError("Expected a blocked step")
    perform(POND)
    event("refilled")
    perform((63,29),3,True)
    event("recovered")
    if (set(s.farm.watered_tiles)!={(64,29),(63,28)}
            or {(c.tile_x,c.tile_y,c.crop_id) for c in s.farm.crops}!={(64,29,HARVEST[0]),(63,28,HARVEST[3])}
            or s.player.water_left!=39 or seed_stocks(s)!=(14,15,15,14) or s.player.stamina!=24):
        raise RuntimeError("Unexpected resources or crops")
    return dict(events=events,initial=initial,trace=env.trace,ticks=s.tick-initial["tick"])


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    args = parser.parse_args()
    if not args.session.isidentifier():
        parser.error("Expected session identifier")
    folder = RUNS/args.session
    folder.mkdir(parents=True)
    with isolated(folder) as c:
        env = PondEnv(c,scope=ObservationScope.FARMING)
        if c.send_admin(AdminCommand(command_type="prepare_farm_trial"))["stage"]!="entering":
            raise RuntimeError("Expected a new farmhouse")
        env.observe()
        env.step(AgentAction(action_type="noop",repeat_ticks=110))
        result = run(env)
        (folder/"recovery.json").write_text(json.dumps(result))
        print(result["ticks"],[(e["name"],e["after"]["tick"],e["after"]["water"]) for e in result["events"]])
