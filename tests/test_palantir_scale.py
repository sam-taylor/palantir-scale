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
        got = palantir_scale.run_magic_imputation(a2, n_steps=3, n_jobs=1)
        np.testing.assert_allclose(got.toarray(), ref.toarray(), rtol=1e-4, atol=1e-5)

        df = pd.DataFrame(X, index=a1.obs_names, columns=a1.var_names)
        ref_df = palantir.utils.run_magic_imputation(df, dm_res={"T": T}, n_steps=3, n_jobs=1)
        got_df = palantir_scale.run_magic_imputation(df, dm_res={"T": T}, n_steps=3, n_jobs=1)
        np.testing.assert_allclose(got_df.values, ref_df.values, rtol=1e-4, atol=1e-5)

    def test_clip_zero_matches_palantir(self):
        a1, T, X = make_data(n=60, g=20, seed=3)
        X_neg = X - 0.5
        ref = palantir.utils.run_magic_imputation(X_neg, dm_res={"T": T}, n_steps=2, n_jobs=1, sparse=False, clip_threshold=0.0)
        got = palantir_scale.run_magic_imputation(X_neg, dm_res={"T": T}, n_steps=2, n_jobs=1, sparse=False, clip_threshold=0.0)
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5)

    def test_patch_palantir(self):
        orig = palantir.utils.run_magic_imputation
        try:
            palantir_scale.patch_palantir()
            a, _, _ = make_data(n=50, g=30, seed=2)
            out = palantir.utils.run_magic_imputation(a, n_steps=3)
            self.assertEqual(out.shape, (50, 30))
        finally:
            palantir.utils.run_magic_imputation = orig


if __name__ == "__main__":
    unittest.main()
