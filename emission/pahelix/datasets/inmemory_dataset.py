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
In-memory dataset.
"""

import os
from os.path import join, exists
from collections import OrderedDict
import numpy as np

from pgl.utils.data import Dataloader

from pahelix.utils.data_utils import save_data_list_to_npz, load_npz_to_data_list
from pahelix.utils.basic_utils import mp_pool_map


__all__ = ['InMemoryDataset']


class InMemoryDataset(object):
    """
    Description:
        The InMemoryDataset manages ``data_list`` which is a list of `data` and 
        the `data` is a dict of numpy ndarray. And each dict has the same keys.

        It works like a list: you can call `dataset[i] to get the i-th element of 
        the ``data_list`` and call `len(dataset)` to get the length of ``data_list``.
        
        The ``data_list`` can be cached in npz files by calling `dataset.save_data(data_path)` 
        and after that, call `InMemoryDataset(data_path)` to reload.

    Attributes:
        data_list(list): a list of dict of numpy ndarray.
    """
    def __init__(self, 
            data_list=None,
            npz_data_path=None,
            npz_data_files=None,
            lazy=False,
            ref_key=None,
            parent=None,
            subset_indices=None):
        """
        Users can either directly pass the ``data_list`` or pass the `data_path` from 
        which the cached ``data_list`` will be loaded.

        Args:
            data_list(list): a list of dict of numpy ndarray.
            data_path(str): the path to the cached npz path.
        """
        super(InMemoryDataset, self).__init__()
        self.data_list = data_list
        self.npz_data_path = npz_data_path
        self.npz_data_files = npz_data_files
        self._lazy = bool(lazy)
        self.ref_key = ref_key
        self._parent = parent
        self._subset_indices = subset_indices

        print("[DEBUG] InMemoryDataset initialized with lazy=True.")

        # ---------- Subset view: reuse parent metadata without copying ----------
        if (self._parent is not None) and (self._subset_indices is not None):
            # Reuse the parent's files, metadata, and global index.
            self._files = self._parent._files
            self._file_metas = self._parent._file_metas
            self._global_index = self._parent._global_index
            self._length = len(self._subset_indices)
            # Keep a separate file-handle cache.
            self._open_npz_cache = OrderedDict()
            self._max_open_files = getattr(self._parent, "_max_open_files", 4)
            return

        # ---------- Lazy dataset: initialize metadata and indices only ----------
        if self._lazy and self.data_list is None:
            assert self.npz_data_path is not None and os.path.isdir(self.npz_data_path)
            self._files = sorted([
                os.path.join(self.npz_data_path, x)
                for x in os.listdir(self.npz_data_path)
                if x.endswith('.npz')])

            self._file_metas = []
            self._global_index = []   # [(file_id, local_idx)]
            for fidx, fpath in enumerate(self._files):
                meta = self._scan_meta(fpath)
                self._file_metas.append(meta)
                for li in range(meta['n_samples']):
                    self._global_index.append((fidx, li))

            self._length = len(self._global_index)
            # Small LRU cache to reduce repeated np.load calls.
            self._open_npz_cache = OrderedDict()
            self._max_open_files = 4
            return

    # ---- Prefer memory-mapped .npy arrays for on-demand reads ----
    def _npy_path_for(self, fidx, key):
        npz_path = self._file_metas[fidx]['path']
        base = os.path.splitext(npz_path)[0]
        return f"{base}__{key}.npy"

    def _get_array(self, fidx, key, npz_handle):
        npy_path = self._npy_path_for(fidx, key)
        if os.path.exists(npy_path):
            return np.load(npy_path, mmap_mode='r')  # Read on demand.
        return npz_handle[key]                       # Fall back to the npz member.

    def _load_npz_data_path(self, data_path):
        data_list = []
        files = [f for f in os.listdir(data_path) if f.endswith('.npz')]
        files = sorted(files)
        for f in files:
            data_list += load_npz_to_data_list(join(data_path, f))
        return data_list

    def _load_npz_data_files(self, data_files):
        data_list = []
        for f in data_files:
            data_list += load_npz_to_data_list(f)
        return data_list

    def _save_npz_data(self, data_list, data_path, max_num_per_file=10000):
        if not exists(data_path):
            os.makedirs(data_path)
        n = len(data_list)
        
        num_parts = int((n - 1) / max_num_per_file) + 1
        for i in range(num_parts):
            filename = 'part-%06d.npz' % i
            npz_path = join(data_path, filename)
            sub_data_list = data_list[i * max_num_per_file: (i + 1) * max_num_per_file]
            save_data_list_to_npz(sub_data_list, npz_path)
            with np.load(npz_path, allow_pickle=False) as z:
                meta = {}
                for key in z.files:
                    if key.endswith('.seq_len') or key.endswith('.singular'):
                        continue    
                    arr = z[key]
                    npy_path = join(
                        data_path,
                        'part-%06d__%s.npy' % (i, key)
                    )
                    np.save(npy_path, arr)


    def save_data(self, data_path):
        self._save_npz_data(self.data_list, data_path)


    def __getitem__(self, key):
        # ---------- Slices return views without materializing data ----------
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self))
            if self._subset_indices is not None:
                base = self._subset_indices
                sub = [base[i] for i in range(start, stop, step)]
            else:
                sub = list(range(start, stop, step))
            return InMemoryDataset(parent=self, subset_indices=sub, lazy=True)

        # ---------- Individual sample ----------
        elif isinstance(key, int) or isinstance(key, np.int64) or isinstance(key, np.int32):
            # Map the view index to the parent's global index.
            idx = int(key)
            if self._subset_indices is not None:
                idx = self._subset_indices[idx]

            # Read one sample on demand from npz or npy data.
            if getattr(self, "_lazy", False) and getattr(self, "_global_index", None) is not None:
                fidx, local_idx = self._global_index[idx]
                meta = self._file_metas[fidx]
                z = self._get_npz(fidx)
                sample = {}
                for k in meta['base_keys']:
                    if meta['singular'].get(k, False):
                        arr = self._get_array(fidx, k, z)
                        if arr.ndim == 1:
                            sample[k] = arr[local_idx]
                        elif arr.shape[0] == meta['n_samples']:
                            sample[k] = arr[local_idx]
                        elif arr.ndim >= 2 and arr.shape[1] == meta['n_samples']:
                            sample[k] = arr[..., local_idx]
                        else:
                            raise ValueError(f"{k} shape {arr.shape} vs n={meta['n_samples']}")
                    else:
                        pref = meta['prefix'][k]
                        s = int(meta['seq_len'][k][local_idx])
                        st, ed = int(pref[local_idx]), int(pref[local_idx] + s)
                        arr = self._get_array(fidx, k, z)
                        sum_len = meta['sum_len'][k]
                        if arr.ndim == 1:
                            out = arr[st:ed]
                        elif arr.shape[0] == sum_len:
                            out = arr[st:ed, ...]
                        elif arr.ndim >= 2 and arr.shape[1] == sum_len:
                            out = arr[..., st:ed]
                        else:
                            out = arr[st:ed, ...]  # Fallback.
                        sample[k] = out
                return sample
            return self.data_list[idx]

        # ---------- Lists return views without materializing data ----------
        elif isinstance(key, list):
            if self._subset_indices is not None:
                base = self._subset_indices
                sub = [base[i] for i in key]
            else:
                sub = key
            return InMemoryDataset(parent=self, subset_indices=sub, lazy=True)

        else:
            raise TypeError('Invalid argument type: %s of %s' % (type(key), key))

    def __len__(self):
        if self._subset_indices is not None:
            return self._length
        if getattr(self, "_lazy", False) and getattr(self, "_global_index", None) is not None:
            return self._length
        return len(self.data_list)

    def transform(self, transform_fn, num_workers=4, drop_none=False):
        """
        Inplace apply `transform_fn` on the `data_list` with multiprocess.
        """
        data_list = mp_pool_map(self.data_list, transform_fn, num_workers)
        if drop_none:
            self.data_list = [data for data in data_list if not data is None]
        else:
            self.data_list = data_list

    def get_data_loader(self, batch_size, num_workers=4, shuffle=False, collate_fn=None):
        """
        It returns an batch iterator which yields a batch of data. Firstly, a sub-list of
        `data` of size ``batch_size`` will be draw from the ``data_list``, then 
        the function ``collate_fn`` will be applied to the sub-list to create a batch and 
        yield back. This process is accelerated by multiprocess.
        """
        return Dataloader(self, 
                batch_size=batch_size, 
                num_workers=num_workers, 
                shuffle=shuffle,
                collate_fn=collate_fn)
    
    def _get_npz(self, fidx):
        if fidx in self._open_npz_cache:
            z = self._open_npz_cache.pop(fidx)
            self._open_npz_cache[fidx] = z
            return z
        z = np.load(self._file_metas[fidx]['path'], allow_pickle=False)
        self._open_npz_cache[fidx] = z
        while len(self._open_npz_cache) > self._max_open_files:
            _, old = self._open_npz_cache.popitem(last=False)
            try:
                old.close()
            except Exception:
                pass
        return z
    
    def _scan_meta(self, fpath):
        meta = {
            'path': fpath,
            'base_keys': [],
            'singular': {},   # key -> bool
            'seq_len': {},    # key -> np.ndarray (int, shape=[N])
            'prefix': {},     # key -> np.ndarray (int64, shape=[N+1]) of cumulative offsets
            'n_samples': 0,
            'sum_len': {},    # key -> int(for var-length) or None
        }
        with np.load(fpath, allow_pickle=False) as z:
            all_keys = list(z.keys())
            base_keys = [k for k in all_keys if not (k.endswith('.seq_len') or k.endswith('.singular'))]
            base_keys.sort()
            meta['base_keys'] = base_keys

            ref_key = self.ref_key
            if ref_key is None:
                for k in base_keys:
                    if f"{k}.seq_len" in all_keys:
                        ref_key = k
                        break
                    
            ref_seq = z[f"{ref_key}.seq_len"].astype(np.int64)
            n_samples = int(ref_seq.shape[0])
            meta['n_samples'] = n_samples

            for k in base_keys:
                singular = False
                if f"{k}.singular" in all_keys:
                    try:
                        v = z[f"{k}.singular"]
                        singular = bool(np.array(v).astype(np.int64).item())
                    except Exception:
                        singular = bool(np.array(z[f"{k}.singular"]).squeeze())
                meta['singular'][k] = singular

                if singular:
                    meta['seq_len'][k] = None
                    meta['prefix'][k] = None
                    meta['sum_len'][k] = None
                else:
                    assert f"{k}.seq_len" in all_keys
                    s = z[f"{k}.seq_len"].astype(np.int64)
                    meta['seq_len'][k] = s
                    pref = np.zeros((n_samples + 1,), dtype=np.int64)
                    np.cumsum(s, out=pref[1:])
                    meta['prefix'][k] = pref
                    meta['sum_len'][k] = int(pref[-1])
        return meta
