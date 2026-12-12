import pickle as pkl
import numpy as np
from tqdm import tqdm
from rdkit import Chem
import torch

from simg.model_utils import pipeline
from simg.data import get_connectivity_info, block_diagonal

DEBUG_N = 0
debug_printed = 0


FEAT_DTYPE = np.float16
EDGE_INDEX_DTYPE = np.int32


def to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def edge_count(arr):
    arr = np.asarray(arr)
    if arr.ndim != 2:
        return 0
    if arr.shape[0] == 2:
        return arr.shape[1]
    if arr.shape[1] == 2:
        return arr.shape[0]
    return 0


with open("xyzs.pkl", "rb") as f:
    data = pkl.load(f)

simg_index = {}
failed_smiles = []

open("failed_smiles.txt", "w", encoding="utf-8").close()

if len(data) > 0:
    smi, mol = data[0]
    print("SMILES:", smi)
    print("XYZ (前几行):")
    for line in mol.splitlines()[:10]:
        print(line)

    try:
        lines = mol.splitlines()
        atom_lines = [l for l in lines[2:] if l.strip()]
        xyz_data = [l + "\n" for l in atom_lines]
        symbols = [l.split()[0] for l in atom_lines]
        coordinates = np.array(
            [[float(num) for num in l.split()[1:4]] for l in atom_lines],
            dtype=np.float32
        )
        connectivity = get_connectivity_info(xyz_data)
        print("Preview connectivity size:", len(connectivity))
    except Exception as e:
        print(f"[WARN] preview sample invalid, skip preview connectivity")
        print(f"[WARN] {type(e).__name__}: {e}")

for i in range(0, len(data), 10_000):
    mols = data[i: i + 10_000]

    for j, (smi, mol) in enumerate(tqdm(mols, desc=f"batch_{i//10000}")):
        try:
            lines = mol.splitlines()
            atom_lines = [l for l in lines[2:] if l.strip()]
            xyz_data = [l + "\n" for l in atom_lines]

            if len(xyz_data) == 0:
                raise ValueError("empty xyz_data")

            symbols = [l.split()[0] for l in atom_lines]
            coordinates = np.array(
                [[float(num) for num in l.strip().split()[1:4]] for l in atom_lines],
                dtype=np.float32
            )

            connectivity = get_connectivity_info(xyz_data)
            connectivity = [(int(a), int(b), int(o)) for (a, b, o) in connectivity]

            if len(connectivity) == 0:
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    raise ValueError("Chem.MolFromSmiles returned None")

                m = Chem.AddHs(m)
                Chem.Kekulize(m, clearAromaticFlags=True)
                connectivity = []
                for b in m.GetBonds():
                    u = int(b.GetBeginAtomIdx())
                    v = int(b.GetEndAtomIdx())
                    order = int(b.GetBondTypeAsDouble())
                    connectivity.append((u, v, order))

            if len(symbols) == 0:
                raise ValueError("empty symbols")

            if len(connectivity) == 0:
                raise ValueError("empty connectivity after fallback")

            n = len(symbols)
            mx = max(max(a, b) for a, b, _ in connectivity)
            mn = min(min(a, b) for a, b, _ in connectivity)
            if mx == n and mn >= 1:
                connectivity = [(a - 1, b - 1, o) for (a, b, o) in connectivity]

            connectivity = [(a, b, o) for (a, b, o) in connectivity if 0 <= a < n and 0 <= b < n]

            if len(connectivity) == 0:
                raise ValueError("connectivity becomes empty after index filtering")

            heavy_mask = np.array([sym != "H" for sym in symbols], dtype=bool)
            if not heavy_mask.any():
                heavy_mask[:] = True

            old2new = -np.ones(n, dtype=int)
            old2new[heavy_mask] = np.arange(heavy_mask.sum(), dtype=int)

            symbols_heavy = [sym for sym, keep in zip(symbols, heavy_mask) if keep]
            coordinates_heavy = coordinates[heavy_mask]

            new_connectivity = []
            for a, b, o in connectivity:
                if heavy_mask[a] and heavy_mask[b]:
                    a_new = int(old2new[a])
                    b_new = int(old2new[b])
                    new_connectivity.append((a_new, b_new, o))
            connectivity_heavy = new_connectivity

            if len(symbols_heavy) == 0:
                raise ValueError("empty symbols_heavy")

            ret = pipeline(symbols_heavy, coordinates_heavy, connectivity_heavy)
            graph, _, _, (a2b_preds, node_preds, int_preds) = ret

            # 仅改 dtype，逻辑不改
            x_graph = to_numpy(graph.x).astype(FEAT_DTYPE, copy=False)
            node_preds = to_numpy(node_preds).astype(FEAT_DTYPE, copy=False)
            x = np.hstack([x_graph, node_preds]).astype(FEAT_DTYPE, copy=False)

            ei0 = to_numpy(graph.edge_index)
            a2b = to_numpy(graph.a2b_index)
            inter = to_numpy(graph.interaction_edge_index)

            ea0 = to_numpy(graph.edge_attr).astype(FEAT_DTYPE, copy=False)
            a2b_preds = to_numpy(a2b_preds).astype(FEAT_DTYPE, copy=False)
            int_preds = to_numpy(int_preds).astype(FEAT_DTYPE, copy=False)

            # 保留 pipeline 原始 interaction
            inter_keep = inter
            int_keep = int_preds

            inter_dir = np.hstack([inter_keep, inter_keep[::-1]])
            int_dir = np.vstack([int_keep, int_keep]).astype(FEAT_DTYPE, copy=False)

            edge_index = np.hstack([ei0, a2b, a2b[::-1], inter_dir]).T.astype(EDGE_INDEX_DTYPE, copy=False)

            ea = block_diagonal(
                ea0,
                np.vstack([a2b_preds, a2b_preds]).astype(FEAT_DTYPE, copy=False),
                ea0.shape[1] + a2b_preds.shape[1]
            ).astype(FEAT_DTYPE, copy=False)

            edge_attr = block_diagonal(
                ea,
                int_dir,
                ea.shape[1] + int_keep.shape[1]
            ).astype(FEAT_DTYPE, copy=False)

            simg_index[smi] = {
                "x": x,
                "edge_index": edge_index,
                "edge_attr": edge_attr
            }

            if debug_printed < DEBUG_N:
                idx = i + j
                E_ei0 = edge_count(ei0)
                E_a2b = edge_count(a2b)
                E_inter_raw = edge_count(inter)
                E_inter_final = edge_count(inter_dir)
                E_total_final = edge_index.shape[0]

                print("=" * 100)
                print("idx:", idx)
                print("SMILES:", smi)
                print("n_heavy:", len(symbols_heavy))
                print("E_ei0:", E_ei0)
                print("E_a2b:", E_a2b)
                print("E_inter_raw:", E_inter_raw)
                print("E_inter_final:", E_inter_final)
                print("E_total_final:", E_total_final)
                print("int_preds shape:", np.asarray(int_preds).shape)
                print("x shape:", x.shape, x.dtype)
                print("edge_index shape:", edge_index.shape, edge_index.dtype)
                print("edge_attr shape:", edge_attr.shape, edge_attr.dtype)

                debug_printed += 1

            del ret, graph, a2b_preds, node_preds, int_preds
            del x_graph, ei0, a2b, inter, ea0, inter_keep, int_keep
            del inter_dir, int_dir, ea, x, edge_index, edge_attr

        except Exception as e:
            failed_smiles.append(smi)

            with open("failed_smiles.txt", "a", encoding="utf-8") as f:
                f.write(smi + "\n")

            print(f"[WARN] skip bad sample at global_idx={i+j}, smiles={smi}")
            print(f"[WARN] {type(e).__name__}: {e}")
            continue

with open("simg.pkl", "wb") as f:
    pkl.dump(simg_index, f, protocol=pkl.HIGHEST_PROTOCOL)

print(f"Done. total molecules saved: {len(simg_index)}")
print("Saved: simg.pkl")
print(f"Failed molecules: {len(failed_smiles)}")
print("Saved: failed_smiles.txt")
if not simg_index:
    raise RuntimeError("No SIMG graphs were generated; inspect failed_smiles.txt and the warnings above.")
