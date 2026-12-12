#   Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Modified from PaddleHelix for EmiQ-Net.

"""
| Splitters
"""
import os
import random
import numpy as np
from itertools import compress
from rdkit.Chem.Scaffolds import MurckoScaffold
from collections import defaultdict
from sklearn.model_selection import StratifiedKFold

__all__ = [
    'RandomSplitter',
    'IndexSplitter',
    'ScaffoldSplitter',
    'RandomScaffoldSplitter',
    'SmilesGroupSplitter',
    'ScaffoldSolventBalancedSplitter',
]


def generate_scaffold(smiles, include_chirality=False):
    """
    Obtain Bemis-Murcko scaffold from smiles

    Args:
        smiles: smiles sequence
        include_chirality: Default=False
    
    Return: 
        the scaffold of the given smiles.
    """
    scaffold = MurckoScaffold.MurckoScaffoldSmiles(
        smiles=smiles, includeChirality=include_chirality)
    return scaffold


class Splitter(object):
    """
    The abstract class of splitters which split up dataset into train/valid/test 
    subsets.
    """
    def __init__(self):
        super(Splitter, self).__init__()

class SmilesGroupSplitter(Splitter):
    """
    Split dataset by grouping all samples with the same SMILES together.
    Ensures that the same molecule (same SMILES) will not appear across
    train/valid/test splits.
    """
    def __init__(self, train_frac=0.8, valid_frac=0.1, seed=42):
        super(SmilesGroupSplitter, self).__init__()
        self.train_frac = train_frac
        self.valid_frac = valid_frac
        self.seed = seed

    def split(self, dataset, frac_train=None, frac_valid=None, frac_test=None, seed=None):
        frac_train = frac_train or self.train_frac
        frac_valid = frac_valid or self.valid_frac
        frac_test = 1.0 - frac_train - frac_valid
        np.testing.assert_almost_equal(frac_train + frac_valid + frac_test, 1.0)

        save_dir = "./cached_data"
        os.makedirs(save_dir, exist_ok=True)
        split_file = os.path.join(save_dir, f"split_indices_seed42.npz")
        if os.path.exists(split_file):
            data = np.load(split_file)
            train_idx = data["train_idx"].tolist()
            valid_idx = data["valid_idx"].tolist()
            test_idx  = data["test_idx"].tolist()

            train_dataset = dataset[train_idx]
            valid_dataset = dataset[valid_idx]
            test_dataset  = dataset[test_idx]

            print(f"[INFO] Loaded existing split indices from: {split_file}")
            return train_dataset, valid_dataset, test_dataset


        N = len(dataset)
        rng = np.random.RandomState(seed or self.seed)

        # 1. Group all indices by SMILES
        smiles_to_indices = {}
        for idx in range(N):
            smi = dataset[idx]['smiles']
            if isinstance(smi, bytes):
                smi = smi.decode('utf-8')
            smiles_to_indices.setdefault(smi, []).append(idx)

        # 2. Shuffle unique SMILES
        smiles = list(smiles_to_indices.keys())
        rng.shuffle(smiles)

        # 3. Assign SMILES groups to train/valid/test
        n_total = len(smiles)
        n_train = int(frac_train * n_total)
        n_valid = int(frac_valid * n_total)

        smiles_train = smiles[:n_train]
        smiles_valid = smiles[n_train:n_train + n_valid]
        smiles_test  = smiles[n_train + n_valid:]

        # 4. Flatten indices for each split
        train_idx = [i for smi in smiles_train for i in smiles_to_indices[smi]]
        valid_idx = [i for smi in smiles_valid for i in smiles_to_indices[smi]]
        test_idx  = [i for smi in smiles_test  for i in smiles_to_indices[smi]]

        # 5. Create subset datasets
        train_dataset = dataset[train_idx]
        valid_dataset = dataset[valid_idx]
        test_dataset  = dataset[test_idx]

        save_path = os.path.join(save_dir, f"split_indices_seed{self.seed}.npz")

        np.savez_compressed(
            save_path,
            train_idx=np.array(train_idx, dtype=np.int32),
            valid_idx=np.array(valid_idx, dtype=np.int32),
            test_idx=np.array(test_idx, dtype=np.int32)
        )
        print(f"[INFO] Saved SMILES-group split indices to: {save_path}")

        return train_dataset, valid_dataset, test_dataset


class ScaffoldSolventBalancedSplitter(Splitter):
    """Split dataset with *two* coverage constraints:

    1) Solute Bemis–Murcko scaffold (computed from `item['smiles']`) should
       appear in train/valid/test *whenever possible*.
    2) Solvent category (by `solvent_key`, default: 'solvent_smiles') should
       also appear in train/valid/test *whenever possible*.

    Notes
    -----
    - If a scaffold/solvent has < 3 samples, it is impossible to cover all
      three splits. We fall back to best-effort (train/test first).
    """

    def __init__(self,
                 train_frac=0.8,
                 valid_frac=0.1,
                 seed=42,
                 solvent_key='solvent_smiles',
                 include_chirality=True,
                 cache_dir='./cached_data/splits'):
        super(ScaffoldSolventBalancedSplitter, self).__init__()
        self.train_frac = train_frac
        self.valid_frac = valid_frac
        self.seed = seed
        self.solvent_key = solvent_key
        self.include_chirality = include_chirality
        self.cache_dir = cache_dir

    @staticmethod
    def _dist_info():
        """Return (is_dist, rank) without hard dependency at import time."""
        try:
            import paddle.distributed as dist
            if dist.is_initialized() and dist.get_world_size() > 1:
                return True, dist.get_rank(), dist
        except Exception:
            pass
        return False, 0, None

    def split_indices(self, dataset,
                      frac_train=None,
                      frac_valid=None,
                      frac_test=None,
                      seed=None):
        frac_train = frac_train if frac_train is not None else self.train_frac
        frac_valid = frac_valid if frac_valid is not None else self.valid_frac
        frac_test = frac_test if frac_test is not None else (1.0 - frac_train - frac_valid)
        np.testing.assert_almost_equal(frac_train + frac_valid + frac_test, 1.0)

        seed = self.seed if seed is None else seed
        os.makedirs(self.cache_dir, exist_ok=True)
        cache_path = os.path.join(
            self.cache_dir,
            f"scafsolv_seed{seed}_tr{frac_train:.2f}_va{frac_valid:.2f}_te{frac_test:.2f}_{self.solvent_key}.npz"
        )

        is_dist, r, dist = self._dist_info()

        # rank0 creates cache
        if r == 0:
            if os.path.exists(cache_path):
                z = np.load(cache_path)
                train_idx = z['train_idx'].tolist()
                valid_idx = z['valid_idx'].tolist()
                test_idx = z['test_idx'].tolist()
                print(f"[Split] Loaded scaffold+solvent indices: {cache_path}", flush=True)
            else:
                N = len(dataset)
                rng = np.random.RandomState(seed)

                # ---- build scaffold/solvent ids (O(N), memory-light) ----
                scaffold_to_id = {}
                solvent_to_id = {}
                scaf_ids = np.empty(N, dtype=np.int32)
                solv_ids = np.empty(N, dtype=np.int32)

                scaf2indices = defaultdict(list)
                solv2indices = defaultdict(list)

                for i in range(N):
                    item = dataset[i]
                    smi = item.get('smiles', None)
                    sol = item.get(self.solvent_key, None)
                    if smi is None:
                        raise KeyError("ScaffoldSolventBalancedSplitter requires key 'smiles' in dataset items.")
                    if sol is None:
                        raise KeyError(f"ScaffoldSolventBalancedSplitter requires key '{self.solvent_key}' in dataset items.")
                    if isinstance(smi, bytes):
                        smi = smi.decode('utf-8')
                    if isinstance(sol, bytes):
                        sol = sol.decode('utf-8')

                    scaf = generate_scaffold(smi, include_chirality=self.include_chirality)
                    if scaf not in scaffold_to_id:
                        scaffold_to_id[scaf] = len(scaffold_to_id)
                    if sol not in solvent_to_id:
                        solvent_to_id[sol] = len(solvent_to_id)
                    sid = scaffold_to_id[scaf]
                    vid = solvent_to_id[sol]
                    scaf_ids[i] = sid
                    solv_ids[i] = vid
                    scaf2indices[sid].append(i)
                    solv2indices[vid].append(i)

                S = len(scaffold_to_id)
                V = len(solvent_to_id)

                # target sizes
                n_train_t = int(round(frac_train * N))
                n_valid_t = int(round(frac_valid * N))
                n_test_t = N - n_train_t - n_valid_t
                targets = np.array([n_train_t, n_valid_t, n_test_t], dtype=np.int32)

                # assign array: -1 unassigned, 0 train, 1 valid, 2 test
                assign = -np.ones(N, dtype=np.int8)
                split_sizes = np.zeros(3, dtype=np.int32)
                scaf_counts = np.zeros((S, 3), dtype=np.int32)
                solv_counts = np.zeros((V, 3), dtype=np.int32)

                def _assign_one(idx, split_id):
                    if assign[idx] != -1:
                        return False
                    assign[idx] = split_id
                    split_sizes[split_id] += 1
                    s = scaf_ids[idx]
                    v = solv_ids[idx]
                    scaf_counts[s, split_id] += 1
                    solv_counts[v, split_id] += 1
                    return True

                def _can_move(idx, from_split, to_split):
                    s = scaf_ids[idx]
                    v = solv_ids[idx]
                    # don't break the last presence in from_split
                    if scaf_counts[s, from_split] <= 1:
                        return False
                    if solv_counts[v, from_split] <= 1:
                        return False
                    return True

                def _move(idx, to_split):
                    from_split = int(assign[idx])
                    if from_split == to_split:
                        return
                    s = scaf_ids[idx]
                    v = solv_ids[idx]
                    split_sizes[from_split] -= 1
                    scaf_counts[s, from_split] -= 1
                    solv_counts[v, from_split] -= 1
                    assign[idx] = to_split
                    split_sizes[to_split] += 1
                    scaf_counts[s, to_split] += 1
                    solv_counts[v, to_split] += 1

                def _deficit():
                    return targets - split_sizes

                # ---- step A: scaffold coverage (prefer train/test, then valid) ----
                rare_scaf = 0
                for sid, idxs in scaf2indices.items():
                    idxs = idxs.copy()
                    rng.shuffle(idxs)

                    if len(idxs) >= 3:
                        # one each
                        for split_id in (0, 1, 2):
                            for idx in idxs:
                                if _assign_one(idx, split_id):
                                    break
                    elif len(idxs) == 2:
                        rare_scaf += 1
                        # train + test
                        _assign_one(idxs[0], 0)
                        _assign_one(idxs[1], 2)
                    else:
                        rare_scaf += 1
                        _assign_one(idxs[0], 0)

                # ---- step B: solvent coverage (prefer train/valid/test) ----
                rare_solv = 0
                for vid, idxs in solv2indices.items():
                    idxs = idxs.copy()
                    rng.shuffle(idxs)

                    if len(idxs) < 3:
                        rare_solv += 1

                    # ensure each split has at least one for this solvent when possible
                    for split_id in (0, 1, 2):
                        if solv_counts[vid, split_id] > 0:
                            continue

                        # first try: unassigned sample
                        picked = None
                        for idx in idxs:
                            if assign[idx] == -1:
                                picked = idx
                                break
                        if picked is not None:
                            _assign_one(picked, split_id)
                            continue

                        # second try: move from another split (without breaking both coverages)
                        moved = False
                        for idx in idxs:
                            if assign[idx] == -1:
                                continue
                            from_split = int(assign[idx])
                            if from_split == split_id:
                                continue
                            if _can_move(idx, from_split, split_id):
                                _move(idx, split_id)
                                moved = True
                                break
                        if not moved:
                            # cannot satisfy for this solvent in this split
                            pass

                # ---- step C: fill remaining to target sizes ----
                remaining = np.where(assign == -1)[0]
                rng.shuffle(remaining)
                for idx in remaining:
                    d = _deficit()
                    if (d > 0).any():
                        split_id = int(np.argmax(d))
                    else:
                        split_id = int(np.argmin(split_sizes))
                    _assign_one(idx, split_id)

                # ---- step D: small re-balance pass ----
                for _ in range(3):
                    d = _deficit()
                    over = np.where(d < 0)[0]
                    under = np.where(d > 0)[0]
                    if len(over) == 0 or len(under) == 0:
                        break
                    for to_split in under:
                        found = False
                        for from_split in over:
                            cand = np.where(assign == from_split)[0]
                            if cand.size == 0:
                                continue
                            rng.shuffle(cand)
                            for idx in cand[:500]:
                                if _can_move(idx, int(from_split), int(to_split)):
                                    _move(idx, int(to_split))
                                    found = True
                                    break
                            if found:
                                break

                train_idx = np.where(assign == 0)[0].astype(np.int32)
                valid_idx = np.where(assign == 1)[0].astype(np.int32)
                test_idx = np.where(assign == 2)[0].astype(np.int32)

                np.savez_compressed(cache_path,
                                    train_idx=train_idx,
                                    valid_idx=valid_idx,
                                    test_idx=test_idx)
                print(f"[Split] Saved scaffold+solvent indices: {cache_path}", flush=True)
                if rare_scaf > 0:
                    print(f"[Split][Warn] {rare_scaf} scaffolds have <3 samples -> cannot cover all 3 splits.", flush=True)
                if rare_solv > 0:
                    print(f"[Split][Warn] {rare_solv} solvents have <3 samples -> cannot cover all 3 splits.", flush=True)

        # barrier + load on all ranks
        if is_dist and dist is not None:
            dist.barrier()

        z = np.load(cache_path)
        return z['train_idx'].tolist(), z['valid_idx'].tolist(), z['test_idx'].tolist()

    def split(self, dataset, frac_train=None, frac_valid=None, frac_test=None, seed=None):
        """Compatibility method: returns dataset slices (may increase RAM)."""
        train_idx, valid_idx, test_idx = self.split_indices(dataset, frac_train, frac_valid, frac_test, seed)
        return dataset[train_idx], dataset[valid_idx], dataset[test_idx]



class RandomSplitter(Splitter):
    """
    Random splitter.
    """
    def __init__(self):
        super(RandomSplitter, self).__init__()

    def split(self, 
            dataset, 
            frac_train=None, 
            frac_valid=None, 
            frac_test=None,
            seed=420):
        """
        Args:
            dataset(InMemoryDataset): the dataset to split.
            frac_train(float): the fraction of data to be used for the train split.
            frac_valid(float): the fraction of data to be used for the valid split.
            frac_test(float): the fraction of data to be used for the test split.
            seed(int|None): the random seed.
        """
        np.testing.assert_almost_equal(frac_train + frac_valid + frac_test, 1.0)
        N = len(dataset)

        indices = list(range(N))
        rng = np.random.RandomState(seed)
        rng.shuffle(indices)
        train_cutoff = int(frac_train * N)
        valid_cutoff = int((frac_train + frac_valid) * N)

        train_dataset = dataset[indices[:train_cutoff]]
        valid_dataset = dataset[indices[train_cutoff:valid_cutoff]]
        test_dataset = dataset[indices[valid_cutoff:]]
        return train_dataset, valid_dataset, test_dataset


class IndexSplitter(Splitter):
    """
    Split daatasets that has already been orderd. The first `frac_train` proportion
    is used for train set, the next `frac_valid` for valid set and the final `frac_test` 
    for test set.
    """
    def __init__(self):
        super(IndexSplitter, self).__init__()

    def split(self, 
            dataset, 
            frac_train=None, 
            frac_valid=None, 
            frac_test=None):
        """
        Args:
            dataset(InMemoryDataset): the dataset to split.
            frac_train(float): the fraction of data to be used for the train split.
            frac_valid(float): the fraction of data to be used for the valid split.
            frac_test(float): the fraction of data to be used for the test split.
        """
        np.testing.assert_almost_equal(frac_train + frac_valid + frac_test, 1.0)
        N = len(dataset)

        indices = list(range(N))
        train_cutoff = int(frac_train * N)
        valid_cutoff = int((frac_train + frac_valid) * N)

        train_dataset = dataset[indices[:train_cutoff]]
        valid_dataset = dataset[indices[train_cutoff:valid_cutoff]]
        test_dataset = dataset[indices[valid_cutoff:]]
        return train_dataset, valid_dataset, test_dataset


class ScaffoldSplitter(Splitter):
    """
    Adapted from https://github.com/deepchem/deepchem/blob/master/deepchem/splits/splitters.py
    
    Split dataset by Bemis-Murcko scaffolds
    """
    def __init__(self):
        super(ScaffoldSplitter, self).__init__()
    
    def split(self, 
            dataset, 
            frac_train=None, 
            frac_valid=None, 
            frac_test=None):
        """
        Args:
            dataset(InMemoryDataset): the dataset to split. Make sure each element in
                the dataset has key "smiles" which will be used to calculate the 
                scaffold.
            frac_train(float): the fraction of data to be used for the train split.
            frac_valid(float): the fraction of data to be used for the valid split.
            frac_test(float): the fraction of data to be used for the test split.
        """
        np.testing.assert_almost_equal(frac_train + frac_valid + frac_test, 1.0)
        N = len(dataset)

        # create dict of the form {scaffold_i: [idx1, idx....]}
        all_scaffolds = {}
        for i in range(N):
            scaffold = generate_scaffold(dataset[i]['smiles'], include_chirality=True)
            if scaffold not in all_scaffolds:
                all_scaffolds[scaffold] = [i]
            else:
                all_scaffolds[scaffold].append(i)

        # sort from largest to smallest sets
        all_scaffolds = {key: sorted(value) for key, value in all_scaffolds.items()}
        all_scaffold_sets = [
            scaffold_set for (scaffold, scaffold_set) in sorted(
                all_scaffolds.items(), key=lambda x: (len(x[1]), x[1][0]), reverse=True)
        ]

        # get train, valid test indices
        train_cutoff = frac_train * N
        valid_cutoff = (frac_train + frac_valid) * N
        train_idx, valid_idx, test_idx = [], [], []
        for scaffold_set in all_scaffold_sets:
            if len(train_idx) + len(scaffold_set) > train_cutoff:
                if len(train_idx) + len(valid_idx) + len(scaffold_set) > valid_cutoff:
                    test_idx.extend(scaffold_set)
                else:
                    valid_idx.extend(scaffold_set)
            else:
                train_idx.extend(scaffold_set)

        assert len(set(train_idx).intersection(set(valid_idx))) == 0
        assert len(set(test_idx).intersection(set(valid_idx))) == 0

        # get train, valid test indices
        train_cutoff = frac_train * N
        valid_cutoff = (frac_train + frac_valid) * N
        train_idx, valid_idx, test_idx = [], [], []
        for scaffold_set in all_scaffold_sets:
            if len(train_idx) + len(scaffold_set) > train_cutoff:
                if len(train_idx) + len(valid_idx) + len(scaffold_set) > valid_cutoff:
                    test_idx.extend(scaffold_set)
                else:
                    valid_idx.extend(scaffold_set)
            else:
                train_idx.extend(scaffold_set)

        assert len(set(train_idx).intersection(set(valid_idx))) == 0
        assert len(set(test_idx).intersection(set(valid_idx))) == 0

        train_dataset = dataset[train_idx]
        valid_dataset = dataset[valid_idx]
        test_dataset = dataset[test_idx]
        return train_dataset, valid_dataset, test_dataset


class RandomScaffoldSplitter(Splitter):
    """
    Adapted from https://github.com/pfnet-research/chainer-chemistry/blob/master/chainer_chemistry/dataset/splitters/scaffold_splitter.py
    
    Split dataset by Bemis-Murcko scaffolds
    """
    def __init__(self):
        super(RandomScaffoldSplitter, self).__init__()
    
    def split(self, 
            dataset, 
            frac_train=None, 
            frac_valid=None, 
            frac_test=None,
            seed=None):
        """
        Args:
            dataset(InMemoryDataset): the dataset to split. Make sure each element in
                the dataset has key "smiles" which will be used to calculate the 
                scaffold.
            frac_train(float): the fraction of data to be used for the train split.
            frac_valid(float): the fraction of data to be used for the valid split.
            frac_test(float): the fraction of data to be used for the test split.
            seed(int|None): the random seed.
        """
        np.testing.assert_almost_equal(frac_train + frac_valid + frac_test, 1.0)
        N = len(dataset)

        rng = np.random.RandomState(seed)

        scaffolds = defaultdict(list)
        for ind in range(N):
            scaffold = generate_scaffold(dataset[ind]['smiles'], include_chirality=True)
            scaffolds[scaffold].append(ind)

        scaffold_sets = rng.permutation(np.array(list(scaffolds.values()), dtype=object))

        n_total_valid = int(np.floor(frac_valid * len(dataset)))
        n_total_test = int(np.floor(frac_test * len(dataset)))

        train_idx = []
        valid_idx = []
        test_idx = []

        for scaffold_set in scaffold_sets:
            if len(valid_idx) + len(scaffold_set) <= n_total_valid:
                valid_idx.extend(scaffold_set)
            elif len(test_idx) + len(scaffold_set) <= n_total_test:
                test_idx.extend(scaffold_set)
            else:
                train_idx.extend(scaffold_set)

        train_dataset = dataset[train_idx]
        valid_dataset = dataset[valid_idx]
        test_dataset = dataset[test_idx]
        return train_dataset, valid_dataset, test_dataset
        
