"""W8: every closed job shop in Weise's table (lower bound = best known) that is neither in our 57-instance
JSP set nor in the W7 hard set of 32. CP-SAT (8 workers, 10 s) is then run once; instances it proves optimal are dropped.
  python -I build_jsp_hard2.py
"""
import csv, json, os
import pandas as pd
RAW = "./data/raw/weise/jsspInstancesAndResults-master/data-raw"
OUT = "./data/jsp_hard2"; os.makedirs(OUT, exist_ok=True)
EXCL = set(pd.read_csv("./data/processed/index_factory_lp.csv").query("family == 'jsp'").task_id.str[4:])
EXCL |= set(json.load(open("./data/jsp_hard_optima.json")))
meta = {r["inst.id"]: r for r in csv.DictReader(open(RAW + "/instances/instances_with_bks.txt", encoding="utf-8"))}
want = [i for i, r in meta.items() if r["inst.opt.bound.lower"] == r["inst.bks"]
        and i not in EXCL]
lines = open(RAW + "/instance-data/instance_data.txt", encoding="utf-8").read().splitlines()
opt = {}
for i, l in enumerate(lines):
    if l.strip().startswith("instance ") and l.split()[1] in want:
        name = l.split()[1]; j = i + 1
        while not lines[j].strip() or lines[j].strip().startswith("+") or "lower bound" in lines[j]:
            j += 1
        nj, nm = map(int, lines[j].split()); ops = []; k = 0
        for r in range(nj):
            p = list(map(int, lines[j + 1 + r].split()))
            for s in range(nm):
                ops.append(dict(operation=k, job=r, step=s, option=0, machine=p[2 * s], duration=p[2 * s + 1])); k += 1
        json.dump(dict(instance=name, jobs=nj, machines=nm, operations=ops), open(f"{OUT}/{name}.json", "w"))
        opt[name] = int(meta[name]["inst.bks"])
json.dump(opt, open(OUT + "_optima.json", "w"), indent=0)
print(len(opt), sorted(opt))
