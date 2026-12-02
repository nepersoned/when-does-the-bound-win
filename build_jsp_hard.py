"""W6 (post-hoc, after the third review round): harder closed job-shop instances (Taillard ta01-ta39 and dmu13-18 that are
closed in Weise's instance table: lower bound = best known), converted to the ScheduleOpt-style JSON read by factory_gen.
  python build_jsp_hard.py
"""
import csv, json, os
RAW = "./data/raw/weise/jsspInstancesAndResults-master/data-raw"
OUT = "./data/jsp_hard"; os.makedirs(OUT, exist_ok=True)
meta = {r["inst.id"]: r for r in csv.DictReader(open(RAW + "/instances/instances_with_bks.txt", encoding="utf-8"))}
want = [i for i, r in meta.items() if r["inst.opt.bound.lower"] == r["inst.bks"]
        and ((i.startswith("ta") and int(i[2:]) <= 39) or i in ("dmu13", "dmu14", "dmu15", "dmu18"))]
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
