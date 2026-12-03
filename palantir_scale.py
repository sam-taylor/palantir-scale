from functools import partial
import time

import numpy as np
import pandas as pd
from anndata import AnnData
from scipy.sparse import csr_matrix, csgraph, hstack, issparse
from scipy.stats import pearsonr
from sklearn.neighbors import NearestNeighbors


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
    if issparse(X):
        X = X.tocsc()

    backend = _pick_backend(backend, device)
    return_sparse = sparse and not isinstance(data, pd.DataFrame)

    if backend == "cupy":
        import cupy as cp
        import cupyx.scipy.sparse as cpx_sp
        dev_id = 0 if device in (None, "cuda") else int(str(device).split(":")[-1])
        cp.cuda.Device(dev_id).use()
        T_dev = cpx_sp.csr_matrix(T)
    elif backend == "torch":
        import torch
        dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        tdtype = torch.float32 if np.dtype(dtype) == np.float32 else torch.float64
        T_dev = torch.sparse_csr_tensor(T.indptr, T.indices, T.data, size=T.shape, dtype=tdtype, device=dev)

    chunks = []
    for i in range(0, X.shape[1], chunk_size):
        block = X[:, i : i + chunk_size]
        M = block.toarray().astype(dtype, copy=False) if issparse(block) else np.asarray(block, dtype=dtype)
        M = np.ascontiguousarray(M, dtype=dtype)

        if backend == "cpu":
            for _ in range(n_steps):
                M = T @ M
            if clip_threshold:
                M[M < clip_threshold] = 0
        elif backend == "cupy":
            M_gpu = cp.asarray(M)
            for _ in range(n_steps):
                M_gpu = T_dev @ M_gpu
            if clip_threshold:
                M_gpu[M_gpu < clip_threshold] = 0
            M = cp.asnumpy(M_gpu)
        elif backend == "torch":
            with torch.no_grad():
                M_dev = torch.as_tensor(M, dtype=tdtype, device=dev)
                for _ in range(n_steps):
                    M_dev = torch.sparse.mm(T_dev, M_dev)
                if clip_threshold:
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


def compute_pseudotime(data, start_cell, knn, waypoints, n_jobs, max_iterations=25):
    from palantir.core import _connect_graph

    print(f"Shortest path distances using {knn}-nearest neighbor graph...")
    start = time.time()
    nbrs = NearestNeighbors(n_neighbors=knn, metric="euclidean", n_jobs=n_jobs).fit(data)
    adj = nbrs.kneighbors_graph(data, mode="distance")
    adj = _connect_graph(adj, data, np.where(data.index == start_cell)[0][0])

    wp_indices = data.index.get_indexer(waypoints)
    D_vals = np.asarray(csgraph.dijkstra(adj, directed=False, indices=wp_indices), dtype=float)
    print(f"Time for shortest paths: {(time.time() - start) / 60} minutes")

    print("Iteratively refining the pseudotime...")
    sdv = np.std(D_vals.ravel()) * 1.06 * len(D_vals.ravel()) ** (-1 / 5)
    # Shift by nearest-waypoint distance per cell to prevent exp() underflow to 0/0
    scaled = D_vals / sdv
    W_vals = np.exp(-0.5 * (scaled**2 - scaled.min(axis=0, keepdims=True) ** 2))
    W_vals /= W_vals.sum(axis=0, keepdims=True)

    start_row = waypoints.get_loc(start_cell)
    pseudotime = D_vals[start_row, :].copy()
    converged = False
    iteration = 1
    while not converged and iteration < max_iterations:
        t_wp = pseudotime[wp_indices][:, None]
        signs = np.where(pseudotime[None, :] < t_wp, -1.0, 1.0)
        t_wp[start_row] = 0.0
        signs[start_row, :] = 1.0
        new_traj = np.sum((D_vals * signs + t_wp) * W_vals, axis=0)

        corr = pearsonr(pseudotime, new_traj)[0]
        print(f"Correlation at iteration {iteration}: {corr:.4f}")
        if corr > 0.9999:
            converged = True
        pseudotime = new_traj
        iteration += 1

    pseudotime -= np.min(pseudotime)
    pseudotime /= np.max(pseudotime)
    return pd.Series(pseudotime, index=data.index), pd.DataFrame(W_vals, index=waypoints, columns=data.index)


def patch_palantir(backend="auto", chunk_size=500, device=None):
    import palantir

    palantir.utils.run_magic_imputation = partial(
        run_magic_imputation, backend=backend, chunk_size=chunk_size, device=device
    )
    palantir.core._compute_pseudotime = compute_pseudotime
