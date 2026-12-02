"""Build the v1 test bed: one task = a finite table of objective values (minimization).

Output (./raw/processed):
  tasks/<task_id>.npy   float64 values, minimization sense (max metrics are negated)
  index.csv             task_id, source, family, cluster, n, floor, grade, sense, note

An attempt = one value drawn uniformly at random from the table, so the table minimum
is the exact lower endpoint (grade A for exhaustive tables).
Run with the project venv:  python -I build_tasks.py
"""
import csv, io, json, os, re, zipfile
import numpy as np
import pandas as pd

RAW = "./raw"
OUT = os.path.join(RAW, "processed")
TASKS = os.path.join(OUT, "tasks")
os.makedirs(TASKS, exist_ok=True)
rows = []


def add(task_id, values, source, family, cluster, sense, grade="A", note=""):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if sense == "max":
        v = -v
    if v.size < 50:
        return
    task_id = re.sub(r"[^A-Za-z0-9_.-]", "_", task_id)
    np.save(os.path.join(TASKS, task_id + ".npy"), v, allow_pickle=False)
    rows.append(dict(task_id=task_id, source=source, family=family, cluster=cluster,
                     n=v.size, floor=float(v.min()), grade=grade, sense=sense, note=note))


# 1. GraphFLA BioSequence: one landscape per CSV, column 'fitness' (higher is better)
bio = os.path.join(RAW, "graphfla_full/data/BioSequence")
for f in sorted(os.listdir(bio)):
    if not f.endswith(".csv"):
        continue
    df = pd.read_csv(os.path.join(bio, f))
    if "fitness" not in df.columns:
        continue
    stem = f[:-4].replace("NEW_", "")
    cluster = stem.split("_")[0]
    add("bio_" + stem[:80], df["fitness"], "graphfla", "biosequence", cluster, "max",
        note="measured fitness, noisy")

# 2. GraphFLA tutorial tables not covered by the collections
tut = os.path.join(RAW, "graphfla")
for name, col, sense, fam in [("suzuki", "response_uv_pct", "max", "chemistry"),
                              ("llvm", "compile_time_raw", "min", "compiler"),
                              ("flow_semihydrogenation", "integrated_index_pct", "max", "chemistry"),
                              ("almanac", "mean_percent_growth", "min", "pharmacology")]:
    df = pd.read_csv(os.path.join(tut, name + ".csv"))
    if col in df.columns:
        add("tut_" + name, df[col], "graphfla_tutorial", fam, name, sense)

# 3. EDBO reaction grids (yield, higher is better)
for d in ["suzuki", "aryl_amination", "direct_arylation"]:
    df = pd.read_csv(os.path.join(RAW, "edbo", d, "experiment_index.csv"))
    add("edbo_" + d, df["yield"], "edbo", "chemistry", "edbo_" + d, "max")

# 4. HPOBench tabular: highest fidelity, attempt = one (config, seed) entry, value = validation loss
for model in ["lr", "svm", "rf", "xgb", "nn"]:
    z = zipfile.ZipFile(os.path.join(RAW, "hpobench_tabular", model + ".tar.gz"))
    for m in z.namelist():
        if not m.endswith("_data.parquet.gzip"):
            continue
        tid = m.split("/")[0]
        meta = json.loads(z.read(m.replace("_data.parquet.gzip", "_metadata.json")))
        zcols = [h["name"] for h in json.loads(meta["config_spaces"]["z_discrete"])["hyperparameters"]]
        try:
            with z.open(m) as fh:
                df = pd.read_parquet(io.BytesIO(fh.read()))
        except OSError as e:
            print("SKIP (read error)", model, m, e)
            continue
        for c in zcols:
            if c in df.columns:
                df = df[df[c] == df[c].max()]
        vals = df["result"].map(lambda r: r["function_value"])
        add(f"hpobench_{model}_{tid}", vals, "hpobench", "hpo", f"hpobench_{model}", "min",
            note="validation loss at max fidelity, one seed per attempt")

# 5. TFBind8 (binding score, higher is better); exhaustive over 8-mers
y = np.load(os.path.join(RAW, "tfbind8", "tf_bind_8-y-0.npy"), allow_pickle=False).ravel()
add("tfbind8_SIX6", y, "design_bench", "dna", "tfbind8", "max", note="third-party HF mirror")

with open(os.path.join(OUT, "index.csv"), "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)
idx = pd.DataFrame(rows)
print(len(idx), "tasks")
print(idx.groupby("family").agg(tasks=("task_id", "size"), clusters=("cluster", "nunique"),
                                median_n=("n", "median")).to_string())
