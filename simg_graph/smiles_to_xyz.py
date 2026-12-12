import os, pickle as pkl
from joblib import Parallel, delayed
from tqdm import tqdm
import subprocess

def convert2xyz(smi):
    proc = subprocess.run(
        ["obabel", "-ismi", "-", "-oxyz", "--gen3d"], 
        input=(smi + "\n").encode("utf-8"),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    xyz = proc.stdout.decode("utf-8", errors="replace")
    if proc.returncode != 0 or not xyz.strip():
        raise RuntimeError(f"Open Babel failed for {smi}: {proc.stderr.decode('utf-8', errors='replace')}")
    return (smi, xyz)

with open('smiles.txt', 'r', encoding='utf-8') as f:
    all_smiles = [l.strip() for l in f if l.strip()]

N_JOBS = 1
BATCH = 200

os.makedirs("xyzs_shards", exist_ok=True)

for i in range(0, len(all_smiles), BATCH):
    batch = all_smiles[i:i+BATCH]
    results = Parallel(n_jobs=N_JOBS)(delayed(convert2xyz)(smi) for smi in tqdm(batch, desc=f"batch {i//BATCH}"))

    shard_path = f"xyzs_shards/xyzs_{i//BATCH:05d}.pkl"
    with open(shard_path, "wb") as f:
        pkl.dump(results, f)

print("shards written to ./xyzs_shards")

merge = True
if merge:
    import glob
    all_data = []
    for fn in sorted(glob.glob("xyzs_shards/xyzs_*.pkl")):
        with open(fn, "rb") as f:
            all_data.extend(pkl.load(f))
    with open("xyzs.pkl", "wb") as f:
        pkl.dump(all_data, f)
    print(f"merged {len(all_data)} entries to xyzs.pkl")

