# P7 — mlpack C++ cover-tree mutual-reachability MST (UNTESTED SCAFFOLD)

**Status: written but NOT compiled or run.** It could not be built in the environment
it was authored in (no mlpack C++ headers, no Armadillo, no BLAS/LAPACK dev, no sudo).
Treat it as a starting point to compile and debug on a machine with an mlpack C++ toolchain.

## What it does

`covertree_mrd_boruvka` reads a dataset, builds an **mlpack cover tree**, computes HDBSCAN
core distances (mlpack KNN), and runs a **dual-tree Borůvka** that produces the exact
**mutual-reachability minimum spanning tree** (`mr(a,b) = max(d(a,b), core(a), core(b))`).
The traversal is a line-for-line port of the pure-Python cover-tree Borůvka that was
verified to match hdbscan's `boruvka_kdtree` bit-for-bit — only the tree/kNN calls are mlpack.

## Interface (used by `../pipeline7_mlpack_cpp.py`)

```
covertree_mrd_boruvka  in.csv  out.csv  min_samples
```
- `in.csv`  : dataset, n rows x d columns (loaded, then transposed to mlpack's column-major layout)
- `out.csv` : MST as (n-1) rows x 3 columns = [from_index, to_index, mrd_weight]
- `min_samples` : λ (from the reverse-plateau NNE search, computed on the Python side)

## Dependencies

- mlpack >= 4 (header-only C++), Armadillo, BLAS/LAPACK, a C++17 compiler.
- Linux:   `sudo apt-get install libmlpack-dev libarmadillo-dev libopenblas-dev`
- Windows: `vcpkg install mlpack armadillo openblas` (then point CMake at the vcpkg toolchain).

## Build

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
```
or a one-liner once headers are on the include path:
```
g++ -O3 -std=c++17 covertree_mrd_boruvka.cpp -o covertree_mrd_boruvka -larmadillo -fopenmp
```
Put the resulting `covertree_mrd_boruvka` (or `.exe`) in this folder; `pipeline7_mlpack_cpp.py`
looks for it here.

## THE ONE THING TO VERIFY FIRST

mlpack's cover tree may represent a node's own point as a child at a lower level (a
"self-child"). This port adds an explicit synthetic self-leaf for every internal node
(the trick the verified reference used). If mlpack already does this, pivots get counted
twice and the MST will be wrong. **Sanity check:** for a small dataset, compare the total
MST weight against a brute-force mutual-reachability MST (see `../CoverTree` demo or
scipy `minimum_spanning_tree` on `max(D, core_i, core_j)`). If they differ, remove the
synthetic self-leaf in `collect()` (drop the `flat.push_back({node, true})` line and its
handling) and re-check.

## Honest expectation

Even once it compiles and is correct, this cannot beat a KD-tree on full-rank data (e.g.
the make_blobs synthetic sets) — that is mathematical, not an implementation gap. It can
only win where intrinsic dim << ambient dim. Also note the CSV I/O here is a scaffold
simplification; for real timing use a binary format (Armadillo `arma_binary`) instead.
