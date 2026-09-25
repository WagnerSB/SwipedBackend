"""
Índice esparso normalizado para busca vetorizada de vizinhos.
Sem dependência de banco de dados — opera só em memória e disco.
"""

import json
import math
import os
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp


class UserIndex:
    def __init__(
        self,
        userIds: list[int],
        matrix: sp.csr_matrix,
        movieIds: list[int],
        method: str,
    ) -> None:
        self.userIds    = userIds
        self.matrix      = matrix
        self.movieIds   = movieIds
        self.method      = method
        self._uid_to_row = {uid: i for i, uid in enumerate(userIds)}

    @classmethod
    def build(cls, user_matrix: dict[int, dict[int, float]], method: str) -> "UserIndex":
        t0 = time.perf_counter()
        print("[índice] Construindo índice esparso...", flush=True)

        # userId é misto (int dos usuários importados do MovieLens, str
        # ObjectId dos cadastrados via /auth/signup) — sorted() puro não
        # compara str com int, então ordena pela representação em string.
        # A ordem em si não importa pro resultado, só precisa ser
        # determinística pra bater com save_user_matrix().
        userIds  = sorted(user_matrix.keys(), key=str)
        movieIds = sorted({mid for r in user_matrix.values() for mid in r})
        movieIdx = {mid: i for i, mid in enumerate(movieIds)}
        uid_idx   = {uid: i for i, uid in enumerate(userIds)}

        rows_list, cols_list, data_list = [], [], []
        for uid, ratings in user_matrix.items():
            r = uid_idx[uid]
            for mid, rating in ratings.items():
                rows_list.append(r)
                cols_list.append(movieIdx[mid])
                data_list.append(rating)

        n_users, n_movies = len(userIds), len(movieIds)
        sparse = sp.csr_matrix(
            (np.array(data_list, dtype=np.float32),
             (np.array(rows_list, dtype=np.int32),
              np.array(cols_list, dtype=np.int32))),
            shape=(n_users, n_movies),
        )
        print(
            f"[índice] {n_users} usuários × {n_movies} filmes, "
            f"{sparse.nnz:,} ratings ({sparse.nnz/(n_users*n_movies)*100:.2f}% denso)",
            flush=True,
        )
        sparse = _normalize_rows(_center_rows(sparse) if method == "pearson" else sparse)
        print(f"[índice] Pronto em {time.perf_counter()-t0:.1f}s", flush=True)
        return cls(userIds, sparse, movieIds, method)

    def save(self, cache_dir: str, key: str) -> None:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        sp.save_npz(os.path.join(cache_dir, f"{key}.npz"), self.matrix)
        with open(os.path.join(cache_dir, f"{key}.json"), "w") as f:
            json.dump({"userIds": self.userIds, "movieIds": self.movieIds, "method": self.method}, f)
        mb = os.path.getsize(os.path.join(cache_dir, f"{key}.npz")) / 1_048_576
        print(f"[cache] Índice salvo ({mb:.1f} MB)", flush=True)

    @classmethod
    def load(cls, cache_dir: str, key: str) -> "UserIndex | None":
        npz  = os.path.join(cache_dir, f"{key}.npz")
        meta = os.path.join(cache_dir, f"{key}.json")
        if not (os.path.exists(npz) and os.path.exists(meta)):
            return None
        t0 = time.perf_counter()
        print("[cache] Carregando índice...", flush=True)
        matrix = sp.load_npz(npz)
        with open(meta) as f:
            m = json.load(f)
        print(f"[cache] Índice carregado em {time.perf_counter()-t0:.2f}s", flush=True)
        return cls(m["userIds"], matrix, m["movieIds"], m["method"])

    def find_neighbors_base(self, target_id: int, k: int) -> list[tuple[int, float]]:
        if target_id not in self._uid_to_row:
            return []
        row  = self._uid_to_row[target_id]
        vec  = self.matrix[row]
        sims = (self.matrix @ vec.T).toarray().ravel()
        sims[row] = -2.0
        if k >= len(self.userIds) - 1:
            top_idx = np.argsort(sims)[::-1][:k]
        else:
            top_idx = np.argpartition(sims, -k)[-k:]
            top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]
        return [(self.userIds[i], float(sims[i])) for i in top_idx]


def _normalize_rows(m: sp.csr_matrix) -> sp.csr_matrix:
    norms = np.sqrt(np.array(m.power(2).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    row_indices = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
    m = m.copy()
    m.data /= norms[row_indices]
    return m


def _center_rows(m: sp.csr_matrix) -> sp.csr_matrix:
    m = m.copy()
    for i in range(m.shape[0]):
        s, e = m.indptr[i], m.indptr[i + 1]
        if e > s:
            m.data[s:e] -= m.data[s:e].mean()
    return m


def save_user_matrix(user_matrix: dict[int, dict[int, float]], cache_dir: str, key: str) -> None:
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    path = os.path.join(cache_dir, f"{key}_umatrix.npz")

    # userId misto (int ou str ObjectId) — dtype int32 quebra/corrompe
    # pra ObjectId, então guarda como string de largura fixa; convertido
    # de volta em load_user_matrix() pela mesma regra de
    # app/api/recommendations.py._normalize_user_id (dígito -> int,
    # senão -> str).
    original_ids = sorted(user_matrix.keys(), key=str)
    userIds_arr  = np.array([str(uid) for uid in original_ids], dtype="<U32")

    mids_cat, rats_cat, offsets = [], [], [0]
    for uid in original_ids:
        mids_cat.extend(user_matrix[uid].keys())
        rats_cat.extend(user_matrix[uid].values())
        offsets.append(len(mids_cat))
    np.savez_compressed(
        path,
        userIds  = userIds_arr,
        movieIds = np.array(mids_cat, dtype=np.int32),
        ratings   = np.array(rats_cat,  dtype=np.float32),
        offsets   = np.array(offsets,    dtype=np.int32),
    )
    mb = os.path.getsize(path) / 1_048_576
    print(f"[cache] user_matrix salvo ({mb:.1f} MB)", flush=True)


def load_user_matrix(cache_dir: str, key: str) -> "dict[int, dict[int, float]] | None":
    path = os.path.join(cache_dir, f"{key}_umatrix.npz")
    if not os.path.exists(path):
        return None
    t0 = time.perf_counter()
    print("[cache] Carregando user_matrix...", flush=True)
    d = np.load(path)

    userIds  = d["userIds"]
    movieIds = d["movieIds"]
    ratings   = d["ratings"]
    offsets   = d["offsets"]

    split_points  = offsets[1:-1].tolist()
    movie_chunks  = np.split(movieIds, split_points)
    rating_chunks = np.split(ratings,   split_points)

    def _to_key(raw: str) -> int | str:
        return int(raw) if raw.isdigit() else raw

    user_matrix = {
        _to_key(uid): dict(zip(mids.tolist(), rats.tolist()))
        for uid, mids, rats in zip(userIds.tolist(), movie_chunks, rating_chunks)
    }

    print(f"[cache] user_matrix carregado em {time.perf_counter()-t0:.2f}s", flush=True)
    return user_matrix