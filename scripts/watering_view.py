"""Build a standalone K03 explorer from recorded decisions and frozen weights."""
import argparse
import json

import numpy as np
import torch

from watering_risk import ROOT, RUNS, SOURCE, ModelHub, encode, evaluate, network, price

NAMES = dict(zip(
    "299 301 302 425 427 429 431 453 455 472 473 474 475 477 479 480 481 482 483 484 487 488 490 491 492 493".split(),
    "苋菜 葡萄 啤酒花 玫瑰仙子 郁金香 蓝爵 向日葵 虞美人 夏季亮片 防风草 四季豆 花椰菜 土豆 羽衣甘蓝 甜瓜 西红柿 蓝莓 辣椒 小麦 萝卜 玉米 茄子 南瓜 小白菜 山药 蔓越莓".split()))


def build(run):
    folder = RUNS/run
    rows = list(map(json.loads,(folder/"test.jsonl").read_text().splitlines()))
    records = dict(np.load(folder/"decisions.npz"))
    data = encode(rows)
    hub = ModelHub(ROOT/"data/experiments/models")
    scores = {}
    pmfs = {}
    for key,v in records.items():
        if key.endswith("_pmf"):
            pmfs[key[:-4]] = v
            scores[key[:-4]] = price(data,v)
        elif key.startswith("direct_"):
            _,ckpt = hub.load_checkpoint(f"{run}_{key}")
            net = network("direct")
            net.load_state_dict(ckpt["model_state"])
            scores[key],_ = evaluate(net.eval(),"direct",data)
    for key,v in scores.items():
        np.testing.assert_array_equal(v.argmax(1),records[key])
    np.testing.assert_allclose(scores["oracle"],records["truth"])
    # Only D, p and rho affect the distribution. Share it across equivalent cases.
    dist = {}
    cases = []
    for i,r in enumerate(rows):
        d = 28-r["day"]
        group = f"{d}/{r['p']}/{r['rho']}"
        if group not in dist:
            dist[group] = {k:v[i,:d+1].round(8).tolist() for k,v in pmfs.items()}
        ids = r.pop("ids")
        actions = [j for j in range(len(ids)) if data["qty"][i,j]>0]+[len(data["qty"][i])]
        cases.append(dict(**r,group=group,
            ids=[ids[j] for j in actions[:-1]]+["hold"],
            qty=[int(data["qty"][i,j]) for j in actions[:-1]]+[0],
            picks={k:actions.index(records[k][i]) for k in scores},
            estimates={k:v[i,actions].round(4).tolist() for k,v in scores.items()}))
    offers = {k:dict(name=NAMES[k],price=o.price,net=[o.unit_profit(28-w) for w in range(28)])
              for stock in SOURCE.values() for k,o in stock.items()}
    offers["hold"] = dict(name="保留现金",price=0,net=[0]*28)
    payload = json.dumps(dict(run=run,cases=cases,dist=dist,offers=offers),
                         allow_nan=False,separators=(",",":")).replace("<",r"\u003c")
    template = ROOT/"src/stardeep/monitor/static/watering.html"
    html = template.read_text(encoding="utf8").replace("/*K03*/null",payload)
    output = folder/"K03.html"
    output.write_text(html,encoding="utf8")
    return output


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error("Expected run identifier")
    torch.set_num_threads(1)
    print(build(args.run))
