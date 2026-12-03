import unittest

import anndata as ad
import numpy as np
import palantir
import pandas as pd
from scipy.sparse import csr_matrix

import palantir_scale


def make_data(n=150, g=55, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.gamma(1.5, 0.4, size=(n, g)).astype(np.float32)
    X[rng.random(X.shape) < 0.65] = 0
    A = rng.random((n, n))
    A[A < 0.85] = 0
    np.fill_diagonal(A, 1.0)
    T = csr_matrix((A / A.sum(axis=1, keepdims=True)).astype(np.float32))
    obs = pd.DataFrame(index=[f"c{i}" for i in range(n)])
    var = pd.DataFrame(index=[f"g{j}" for j in range(g)])
    return ad.AnnData(X=csr_matrix(X), obs=obs, var=var, obsp={"DM_Similarity": T}), T, X


class TestPalantirScale(unittest.TestCase):
    def test_magic_matches_palantir(self):
        a1, T, X = make_data()
        a2 = a1.copy()
        ref = palantir.utils.run_magic_imputation(a1, n_steps=3, n_jobs=1)
        got = palantir_scale.run_magic_imputation(a2, n_steps=3, chunk_size=17, backend="cpu")
        np.testing.assert_allclose(got.toarray(), ref.toarray(), rtol=1e-4, atol=1e-5)

        df = pd.DataFrame(X, index=a1.obs_names, columns=a1.var_names)
        ref_df = palantir.utils.run_magic_imputation(df, dm_res={"T": T}, n_steps=3, n_jobs=1)
        got_df = palantir_scale.run_magic_imputation(df, dm_res={"T": T}, n_steps=3, chunk_size=17, backend="cpu")
        np.testing.assert_allclose(got_df.values, ref_df.values, rtol=1e-4, atol=1e-5)

    def test_magic_torch(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        a1, _, _ = make_data(seed=1)
        a2 = a1.copy()
        ref = palantir_scale.run_magic_imputation(a1, chunk_size=20, backend="cpu")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        got = palantir_scale.run_magic_imputation(a2, chunk_size=20, backend="torch", device=dev)
        np.testing.assert_allclose(got.toarray(), ref.toarray(), rtol=1e-4, atol=1e-5)

    def test_pseudotime_matches_palantir(self):
        rng = np.random.default_rng(42)
        coords = np.column_stack([np.linspace(0, 1, 120), rng.normal(0, 0.05, 120), rng.normal(0, 0.05, 120)])
        df = pd.DataFrame(coords, index=[f"c{i}" for i in range(120)])
        wps = pd.Index([f"c{i}" for i in range(0, 120, 10)])
        pt_ref, W_ref = palantir.core._compute_pseudotime(df, "c0", knn=15, waypoints=wps, n_jobs=1)
        pt_got, W_got = palantir_scale.compute_pseudotime(df, "c0", knn=15, waypoints=wps, n_jobs=1)
        np.testing.assert_allclose(pt_got.values, pt_ref.values, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(W_got.values, W_ref.values, rtol=1e-12, atol=1e-12)

    def test_patch_palantir(self):
        orig_magic = palantir.utils.run_magic_imputation
        orig_pt = palantir.core._compute_pseudotime
        try:
            palantir_scale.patch_palantir(backend="cpu", chunk_size=20)
            a, _, _ = make_data(n=50, g=30, seed=2)
            out = palantir.utils.run_magic_imputation(a, n_steps=3)
            self.assertEqual(out.shape, (50, 30))
        finally:
            palantir.utils.run_magic_imputation = orig_magic
            palantir.core._compute_pseudotime = orig_pt


if __name__ == "__main__":
    unittest.main()
