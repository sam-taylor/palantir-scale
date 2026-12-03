# palantir-scale

Drop-in replacement for `palantir.utils.run_magic_imputation` in [Palantir](https://github.com/dpeerlab/Palantir) on large datasets.

Same function as Palantir's, except each worker receives `T` and computes `T @ (T @ (T @ block))` instead of multiplying by a prebuilt `(T @ T @ T)`. The two are equal by associativity, but avoiding `T^3` is faster and uses less memory.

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
