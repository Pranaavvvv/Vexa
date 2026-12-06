"""Convert an ann-benchmarks HDF5 file to fvecs/ivecs.

Writes <out>/base.fvecs, <out>/query.fvecs and <out>/groundtruth.ivecs.
Usage: python3 hdf5_to_vecs.py in.hdf5 out_dir
"""
import os
import sys

import h5py
import numpy as np


def write_vecs(path, arr, dtype):
    arr = np.ascontiguousarray(arr, dtype=dtype)
    n, d = arr.shape
    out = np.empty((n, d + 1), dtype=np.int32 if dtype == np.int32 else np.float32)
    out.view(np.int32)[:, 0] = d
    out[:, 1:] = arr
    out.tofile(path)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    os.makedirs(dst, exist_ok=True)
    with h5py.File(src, "r") as f:
        write_vecs(os.path.join(dst, "base.fvecs"), f["train"][:], np.float32)
        write_vecs(os.path.join(dst, "query.fvecs"), f["test"][:], np.float32)
        write_vecs(os.path.join(dst, "groundtruth.ivecs"), f["neighbors"][:], np.int32)
        print(dict(metric=f.attrs.get("distance"), base=f["train"].shape, query=f["test"].shape))


if __name__ == "__main__":
    main()
