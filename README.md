# palantir-scale

Drop-in replacement for `palantir.utils.run_magic_imputation` in [Palantir](https://github.com/dpeerlab/Palantir) on large datasets.

`run_magic_imputation` computes the same diffusion, `T^n X`, but as `T @ (T @ (T @ X))` in gene chunks (`chunk_size=500`) instead of `(T @ T @ T) @ X`. The two are equal by associativity; the second form builds the dense `T^n` matrix, which is what blows up memory. Supports `backend="auto" | "cpu" | "cupy" | "torch"`.

For large-N pseudotime (`_compute_pseudotime` NaN underflow and parallel Dijkstra), upgrade to `palantir>=1.4.6`.

## Install

```bash
pip install git+https://github.com/sam-taylor/palantir-scale.git
```

## Usage

```python
import palantir
import palantir_scale

palantir_scale.patch_palantir()
palantir.utils.run_magic_imputation(adata)
```

Or call `palantir_scale.run_magic_imputation(adata, backend="torch")` directly. See `benchmark.ipynb` for timing, peak memory, and parity checks.
