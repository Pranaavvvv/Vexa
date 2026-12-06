#!/usr/bin/env bash
# Downloads benchmark datasets into bench/data/ (git-ignored). Nothing in tests or CI needs them.
#
#   SIFT1M      ~161 MiB tar.gz  ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
#               1M x 128 base, 10k queries, 100-NN ground truth (L2), fvecs/ivecs.
#   GloVe-100   ~463 MiB HDF5    http://ann-benchmarks.com/glove-100-angular.hdf5
#               1.18M x 100 word vectors (angular / cosine), 10k queries, 100-NN ground truth.
#               Converted to fvecs/ivecs by bench/hdf5_to_vecs.py (needs python3 + h5py + numpy).
#
# Usage: bench/get_datasets.sh [sift] [glove]     (default: both)
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p data
want="${*:-sift glove}"

if [[ " $want " == *" sift "* ]] && [[ ! -f data/sift/sift_base.fvecs ]]; then
  echo "==> SIFT1M"
  curl -fL --retry 3 -o data/sift.tar.gz ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
  tar -xzf data/sift.tar.gz -C data
  rm data/sift.tar.gz
fi

if [[ " $want " == *" glove "* ]] && [[ ! -f data/glove-100/base.fvecs ]]; then
  echo "==> GloVe-100 (angular)"
  curl -fL --retry 3 -o data/glove-100-angular.hdf5 http://ann-benchmarks.com/glove-100-angular.hdf5
  python3 hdf5_to_vecs.py data/glove-100-angular.hdf5 data/glove-100
fi
ls -la data/*/ 2>/dev/null || true
