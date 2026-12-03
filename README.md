# palantir-scale

Two drop-in replacements for [Palantir](https://github.com/dpeerlab/Palantir) on large datasets:

- `run_magic_imputation`: applies `M = T @ M` iteratively in gene chunks (`chunk_size=500`) instead of forming `T ** n_steps`. Supports `backend="auto" | "cpu" | "cupy" | "torch"`.
- `compute_pseudotime`: shifts the waypoint Gaussian exponent by each cell's minimum distance so `exp(-0.5 * (D / sdv) ** 2)` does not underflow to `0 / 0` at large N.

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
palantir.core.run_palantir(adata, start_cell, terminal_states=terminal_states)
```

Or call `palantir_scale.run_magic_imputation(adata, backend="torch")` directly.
