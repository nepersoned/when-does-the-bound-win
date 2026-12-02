"""Secondary test bed (P5): COCO bbob 2009 repeated runs.

Task = (algorithm, function, dimension); attempts = final best f - f_opt of each run (about 15).
The problem optimum is 0, but a budgeted algorithm's result distribution may end above 0,
so this tests 'endpoint above optimum'. Values at or below the 1e-8 precision
count as reaching the floor.
"""
import csv, os, re, tarfile
import numpy as np

RAW = "./raw/coco_bbob"
OUT = "./raw/processed"
os.makedirs(os.path.join(OUT, "coco_tasks"), exist_ok=True)
rows = []
for f in sorted(os.listdir(RAW)):
    if not f.endswith(".tgz"):
        continue
    alg = f.replace("_noiseless.tgz", "")
    with tarfile.open(os.path.join(RAW, f)) as tar:
        for m in tar.getmembers():
            if not m.name.endswith(".info"):
                continue
            text = tar.extractfile(m).read().decode("utf-8", "ignore")
            head = None
            for line in text.splitlines():
                h = re.match(r"funcId\s*=\s*(\d+),\s*DIM\s*=\s*(\d+)", line)
                if h:
                    head = (int(h.group(1)), int(h.group(2)))
                    continue
                if head and line.startswith("data_"):
                    vals = [float(x.split("|")[1]) for x in line.split(",")[1:] if "|" in x]
                    v = np.maximum(np.array(vals) + 1e-8, 0.0)  # recorded as delta-f minus precision
                    if v.size < 10:
                        continue
                    tid = f"coco_{alg}_f{head[0]}_d{head[1]}"
                    np.save(os.path.join(OUT, "coco_tasks", tid + ".npy"), v, allow_pickle=False)
                    rows.append(dict(task_id=tid, alg=alg, func=head[0], dim=head[1], n=v.size,
                                     hit_frac=float(np.mean(v <= 1e-8))))
with open(os.path.join(OUT, "index_coco.csv"), "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
print(len(rows), "coco tasks;", sum(r["hit_frac"] == 1 for r in rows), "always solved")
