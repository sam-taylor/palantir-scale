# palantir-scale

Drop-in replacement for `palantir.utils.run_magic_imputation` in [Palantir](https://github.com/dpeerlab/Palantir) on large datasets.

Same function as Palantir's, including the joblib workers and gene chunks of 100. The worker receives `T` and computes `T @ (T @ (T @ block))` instead of being handed the prebuilt `(T @ T @ T)` and multiplying once. The two are equal by associativity; building `T^n` is what blows up memory.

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

Or call `palantir_scale.run_magic_imputation(adata)` directly. See `benchmark.ipynb` for timing, peak memory, and parity checks.
