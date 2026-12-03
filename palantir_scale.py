import gc

import numpy as np
import pandas as pd
from anndata import AnnData
from joblib import Parallel, delayed
from scipy.sparse import csr_matrix, hstack, issparse


def _dot_steps(T, block, n_steps):
    for _ in range(n_steps):
        block = T.dot(block)
    return block


def run_magic_imputation(
    data,
    dm_res=None,
    n_steps=3,
    sim_key="DM_Similarity",
    expression_key=None,
    imputation_key="MAGIC_imputed_data",
    n_jobs=-1,
    sparse=True,
    clip_threshold=1e-2,
):
    from palantir.utils import _get_joblib_backend

    if isinstance(data, AnnData):
        if expression_key is not None:
            if expression_key not in data.layers.keys():
                raise ValueError(f"expression_key '{expression_key}' not found in .layers.")
            X = data.layers[expression_key]
        else:
            X = data.X
        if dm_res is None:
            T = data.obsp[sim_key]
    elif isinstance(data, pd.DataFrame):
        X = data.values
    elif issparse(data):
        X = data
    else:
        X = data

    if dm_res is not None:
        T = dm_res["T"]
    elif not isinstance(data, AnnData):
        raise ValueError("Diffusion map results (dm_res) must be provided if data is not AnnData")

    T = T.astype(np.float32)
    chunks = np.append(np.arange(0, X.shape[1], 100), [X.shape[1]])
    parallel_kwargs = {"n_jobs": n_jobs}
    backend = _get_joblib_backend()
    if backend is not None:
        parallel_kwargs["backend"] = backend
    res = Parallel(**parallel_kwargs)(
        delayed(_dot_steps)(T, X[:, chunks[i - 1] : chunks[i]], n_steps)
        for i in range(1, len(chunks))
    )

    if issparse(X):
        imputed_data = hstack(res)
        if not sparse:
            imputed_data = imputed_data.todense()
    else:
        imputed_data = np.hstack(res)

    if sparse:
        if issparse(imputed_data):
            imputed_data.data[imputed_data.data < clip_threshold] = 0
            imputed_data.eliminate_zeros()
        else:
            imputed_data = np.where(imputed_data < clip_threshold, 0, imputed_data)
            imputed_data = csr_matrix(imputed_data)
    elif not issparse(imputed_data):
        imputed_data[imputed_data < clip_threshold] = 0

    gc.collect()

    if isinstance(data, AnnData):
        if issparse(imputed_data):
            data.layers[imputation_key] = imputed_data
        else:
            data.layers[imputation_key] = np.asarray(imputed_data)

    if isinstance(data, pd.DataFrame):
        if issparse(imputed_data):
            imputed_data = pd.DataFrame(imputed_data.todense(), index=data.index, columns=data.columns)
        else:
            imputed_data = pd.DataFrame(imputed_data, index=data.index, columns=data.columns)

    return imputed_data


def patch_palantir():
    import palantir

    palantir.utils.run_magic_imputation = run_magic_imputation
