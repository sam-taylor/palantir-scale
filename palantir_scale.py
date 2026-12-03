from contextlib import nullcontext
from functools import partial

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix, hstack, issparse


def _pick_backend(backend, device):
    if backend != "auto":
        return backend
    if device == "cpu":
        return "cpu"
    try:
        import cupy as cp
        if cp.cuda.runtime.getDeviceCount() > 0:
            return "cupy"
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            return "torch"
    except Exception:
        pass
    return "cpu"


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
    chunk_size=500,
    dtype=np.float32,
    backend="auto",
    device=None,
):
    del n_jobs
    if isinstance(data, AnnData):
        X = data.layers[expression_key] if expression_key is not None else data.X
        T = dm_res["T"] if dm_res is not None else data.obsp[sim_key]
    else:
        X = data.values if isinstance(data, pd.DataFrame) else data
        T = dm_res["T"]

    T = T.tocsr().astype(dtype) if issparse(T) else csr_matrix(T, dtype=dtype)
    T.sort_indices()
    if issparse(X):
        X = X.tocsc()

    backend = _pick_backend(backend, device)
    return_sparse = sparse and not isinstance(data, pd.DataFrame)

    ctx = nullcontext()
    if backend == "cupy":
        import cupy as cp
        import cupyx.scipy.sparse as cpx_sp
        dev_id = 0 if device in (None, "cuda") else int(str(device).split(":")[-1])
        ctx = cp.cuda.Device(dev_id)
    elif backend == "torch":
        import torch
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        tdtype = torch.float32 if np.dtype(dtype) == np.float32 else torch.float64

    chunks = []
    with ctx:
        if backend == "cupy":
            T_dev = cpx_sp.csr_matrix(T)
        elif backend == "torch":
            T_dev = torch.sparse_csr_tensor(T.indptr, T.indices, T.data, size=T.shape, dtype=tdtype, device=dev)

        for i in range(0, X.shape[1], chunk_size):
            block = X[:, i : i + chunk_size]
            M = block.toarray().astype(dtype, copy=False) if issparse(block) else np.asarray(block, dtype=dtype)
            M = np.ascontiguousarray(M, dtype=dtype)

            if backend == "cpu":
                for _ in range(n_steps):
                    M = T @ M
                if clip_threshold is not None:
                    M[M < clip_threshold] = 0
            elif backend == "cupy":
                M_gpu = cp.asarray(M)
                for _ in range(n_steps):
                    M_gpu = T_dev @ M_gpu
                if clip_threshold is not None:
                    M_gpu[M_gpu < clip_threshold] = 0
                M = cp.asnumpy(M_gpu)
            elif backend == "torch":
                with torch.no_grad():
                    M_dev = torch.as_tensor(M, dtype=tdtype, device=dev)
                    for _ in range(n_steps):
                        M_dev = torch.sparse.mm(T_dev, M_dev)
                    if clip_threshold is not None:
                        M_dev.masked_fill_(M_dev < clip_threshold, 0)
                    M = M_dev.cpu().numpy()

            chunks.append(csr_matrix(M) if return_sparse else M)

    imputed = hstack(chunks, format="csr") if return_sparse else np.hstack(chunks)
    if isinstance(data, AnnData):
        data.layers[imputation_key] = imputed
        return imputed
    if isinstance(data, pd.DataFrame):
        return pd.DataFrame(imputed, index=data.index, columns=data.columns)
    return imputed


def patch_palantir(backend="auto", chunk_size=500, device=None):
    import palantir

    palantir.utils.run_magic_imputation = partial(
        run_magic_imputation, backend=backend, chunk_size=chunk_size, device=device
    )
