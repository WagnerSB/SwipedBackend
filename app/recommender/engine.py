"""
Engine de recomendação - adaptado para MongoDB (Motor async).

Diferenças em relação à versão PostgreSQL:
  - _load_ratings_from_db usa find() com cursor em lotes (batch_size)
    em vez de SELECT com LIMIT/OFFSET
  - _make_cache_key consulta estimated_document_count() + find_one(sort desc)
    para detectar mudanças na coleção sem varrer tudo
  - merge usa update_one com upsert=True em vez de INSERT ... ON CONFLICT
  - bulk_write com UpdateOne(upsert=True) para inserções em lote eficientes

Frescor das recomendações (swipes novos valem na próxima chamada):
  - Vizinhos da base são buscados com o vetor ATUAL do usuário (base +
    delta) via UserIndex.find_neighbors_for_vector, não com a linha
    congelada do startup. Usuário criado depois do startup também ganha
    vizinhos da base na hora.
  - Predição com média suavizada (damping) — ver _predict.
"""

import hashlib
import math
import os
import time
from collections import defaultdict

from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import UpdateOne

from app.config import settings
from app.recommender.delta import Delta
from app.recommender.index import (
    UserIndex,
    load_user_matrix,
    save_user_matrix,
)


# ---------------------------------------------------------------------------
# Estado global
# ---------------------------------------------------------------------------

class RecommenderState:
    def __init__(self) -> None:
        self.index:       UserIndex | None             = None
        self.base_matrix: dict[int, dict[int, float]] = {}
        self.delta:       Delta | None                 = None
        self.global_mean: float                        = 3.5  # prior do damping em _predict

    def ready(self) -> bool:
        return self.index is not None and bool(self.base_matrix)


state = RecommenderState()


def _global_mean(user_matrix: dict) -> float:
    """Média de todos os ratings da base — prior da média suavizada em _predict."""
    total, n = 0.0, 0
    for ratings in user_matrix.values():
        total += sum(ratings.values())
        n     += len(ratings)
    return total / n if n else 3.5


# ---------------------------------------------------------------------------
# Cache key - baseada no total de documentos e no maior timestamp
# ---------------------------------------------------------------------------

async def _make_cache_key(db: AsyncIOMotorDatabase, method: str) -> str:
    """
    Detecta mudanças na coleção ratings sem varrer todos os documentos.
    Usa estimated_document_count (O(1)) + o maior timestamp existente.
    """
    count = await db.ratings.estimated_document_count()
    last  = await db.ratings.find_one(sort=[("timestamp", -1)], projection={"timestamp": 1})
    last_ts = last["timestamp"] if last else 0
    raw = f"mongo:{count}:{last_ts}:{method}"
    return "idx_" + hashlib.md5(raw.encode()).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Carrega ratings do MongoDB
# ---------------------------------------------------------------------------

async def _load_ratings_from_db(db: AsyncIOMotorDatabase) -> dict[int, dict[int, float]]:
    """
    Lê todos os ratings em lotes via cursor e constrói o user_matrix.
    batch_size controla quantos documentos o servidor envia por vez.
    """
    print("[db] Carregando ratings do MongoDB...", flush=True)
    t0 = time.perf_counter()

    user_matrix: dict[int, dict[int, float]] = defaultdict(dict)
    total = 0

    cursor = db.ratings.find(
        {},
        projection={"userId": 1, "movieId": 1, "rating": 1, "_id": 0},
        batch_size=100_000,
    )

    async for doc in cursor:
        user_matrix[doc["userId"]][doc["movieId"]] = float(doc["rating"])
        total += 1
        if total % 500_000 == 0:
            print(f"[db] {total:,} ratings carregados...", flush=True, end="\r")

    elapsed = time.perf_counter() - t0
    print(
        f"\n[db] {total:,} ratings de {len(user_matrix):,} usuários em {elapsed:.1f}s",
        flush=True,
    )
    return dict(user_matrix)


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

async def startup(db: AsyncIOMotorDatabase) -> None:
    state.delta = Delta(settings.delta_path)
    key = await _make_cache_key(db, settings.rec_method)

    index       = UserIndex.load(settings.cache_dir, key)
    user_matrix = load_user_matrix(settings.cache_dir, key)

    if index is not None and user_matrix is not None:
        state.index       = index
        state.base_matrix = user_matrix
        state.global_mean = _global_mean(user_matrix)
        print("[engine] Pronto (cache).", flush=True)
        return

    print("[engine] Cache não encontrado. Lendo do banco...", flush=True)
    user_matrix = await _load_ratings_from_db(db)

    if not user_matrix:
        print("[engine] Nenhum rating no banco. Índice não construído.", flush=True)
        return

    index = UserIndex.build(user_matrix, settings.rec_method)
    index.save(settings.cache_dir, key)
    save_user_matrix(user_matrix, settings.cache_dir, key)

    state.index       = index
    state.base_matrix = user_matrix
    state.global_mean = _global_mean(user_matrix)
    print("[engine] Pronto.", flush=True)


# ---------------------------------------------------------------------------
# Rebuild
# ---------------------------------------------------------------------------

async def rebuild(db: AsyncIOMotorDatabase) -> dict:
    print("[engine] Rebuild solicitado...", flush=True)
    t0 = time.perf_counter()

    user_matrix = await _load_ratings_from_db(db)
    if not user_matrix:
        return {"status": "error", "detail": "Nenhum rating encontrado no banco."}

    index = UserIndex.build(user_matrix, settings.rec_method)
    key   = await _make_cache_key(db, settings.rec_method)
    index.save(settings.cache_dir, key)
    save_user_matrix(user_matrix, settings.cache_dir, key)

    state.index       = index
    state.base_matrix = user_matrix
    state.global_mean = _global_mean(user_matrix)

    return {
        "status":    "ok",
        "users":     len(user_matrix),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Merge - upsert do delta no MongoDB + rebuild
# ---------------------------------------------------------------------------

async def merge(db: AsyncIOMotorDatabase) -> dict:
    if state.delta is None:
        return {"status": "error", "detail": "Delta não inicializado."}

    delta_matrix = state.delta.load()
    if not delta_matrix:
        return {"status": "ok", "detail": "Delta vazio, nada a fazer.", "merged": 0}

    print("[merge] Inserindo delta no MongoDB...", flush=True)
    t0     = time.perf_counter()
    ts_now = int(time.time())

    # bulk_write com upsert é muito mais eficiente que update_one em loop
    ops = [
        UpdateOne(
            {"userId": uid, "movieId": mid},
            {"$set": {"rating": rating, "timestamp": ts_now}},
            upsert=True,
        )
        for uid, movies in delta_matrix.items()
        for mid, rating in movies.items()
    ]

    result  = await db.ratings.bulk_write(ops, ordered=False)
    merged  = result.upserted_count + result.modified_count
    state.delta.clear()
    print(f"[merge] {merged:,} ratings em {time.perf_counter()-t0:.1f}s", flush=True)

    rebuild_result = await rebuild(db)
    rebuild_result["merged"] = merged
    return rebuild_result


# ---------------------------------------------------------------------------
# Similaridade para o delta
# ---------------------------------------------------------------------------

def _cosine(a: dict[int, float], b: dict[int, float]) -> float:
    common = set(a) & set(b)
    if not common:
        return 0.0
    dot = sum(a[k] * b[k] for k in common)
    na  = math.sqrt(sum(v*v for v in a.values()))
    nb  = math.sqrt(sum(v*v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def _pearson(a: dict[int, float], b: dict[int, float]) -> float:
    common = list(set(a) & set(b))
    if len(common) < 2:
        return 0.0
    ma = sum(a[k] for k in common) / len(common)
    mb = sum(b[k] for k in common) / len(common)
    num = sum((a[k]-ma)*(b[k]-mb) for k in common)
    da  = math.sqrt(sum((a[k]-ma)**2 for k in common))
    db  = math.sqrt(sum((b[k]-mb)**2 for k in common))
    return num / (da * db) if da and db else 0.0


# ---------------------------------------------------------------------------
# Busca combinada base + delta
# ---------------------------------------------------------------------------

def _find_neighbors(
    target_id: int,
    k: int,
    delta_matrix: dict[int, dict[int, float]],
) -> list[tuple[int, float]]:
    sim_fn = _cosine if settings.rec_method == "cosine" else _pearson

    target_vec: dict[int, float] = {}
    if target_id in state.base_matrix:
        target_vec.update(state.base_matrix[target_id])
    if target_id in delta_matrix:
        target_vec.update(delta_matrix[target_id])
    if not target_vec:
        return []

    sim_scores: dict[int, float] = {}

    # Base: usa o vetor ATUAL do alvo (base + delta), não a linha do startup.
    if state.index:
        for uid, sim in state.index.find_neighbors_for_vector(
            target_vec, k * 2, exclude_id=target_id
        ):
            sim_scores[uid] = sim

    # Delta: quem avaliou algo depois do startup. A similaridade aqui usa o
    # vetor completo e atual dos DOIS lados, então sempre sobrescreve a da
    # base (que enxerga o candidato só como estava no startup). O código
    # antigo mantinha o maior valor (`sim > sim_scores[uid]`), o que
    # preservava um valor defasado quando a similaridade real tinha caído.
    for uid, d_ratings in delta_matrix.items():
        if uid == target_id:
            continue
        candidate: dict[int, float] = {}
        if uid in state.base_matrix:
            candidate.update(state.base_matrix[uid])
        candidate.update(d_ratings)
        sim_scores[uid] = sim_fn(target_vec, candidate)

    return sorted(sim_scores.items(), key=lambda x: x[1], reverse=True)[:k]


def _predict(
    target_id: int,
    neighbors: list[tuple[int, float]],
    delta_matrix: dict[int, dict[int, float]],
) -> dict[int, float]:
    seen: set[int] = set()
    if target_id in state.base_matrix:
        seen.update(state.base_matrix[target_id])
    if target_id in delta_matrix:
        seen.update(delta_matrix[target_id])

    # Média suavizada (damping): encolhe a previsão em direção à média global
    # quando poucos vizinhos sustentam o filme.
    #     previsão = (Σ sim·r + λ·μ) / (Σ|sim| + λ)
    # λ=0 reproduz exatamente a média ponderada antiga. Sem isso, um filme
    # que UM vizinho avaliou com 5 empata em 5.0 com um que 15 vizinhos
    # avaliaram com 5, e o top-N vira uma fatia arbitrária dos empatados.
    lam = getattr(settings, "cf_damping", 1.0)
    mu  = state.global_mean

    weighted_sum: dict[int, float] = defaultdict(float)
    sim_sum:      dict[int, float] = defaultdict(float)

    for uid, sim in neighbors:
        if sim <= 0:
            continue
        neighbor: dict[int, float] = {}
        if uid in state.base_matrix:
            neighbor.update(state.base_matrix[uid])
        if uid in delta_matrix:
            neighbor.update(delta_matrix[uid])
        for mid, rating in neighbor.items():
            if mid not in seen:
                weighted_sum[mid] += sim * rating
                sim_sum[mid]      += abs(sim)

    return {
        mid: (ws + lam * mu) / (sim_sum[mid] + lam)
        for mid, ws in weighted_sum.items()
        if sim_sum[mid] > 0
    }


# ---------------------------------------------------------------------------
# Ponto de entrada para as rotas
# ---------------------------------------------------------------------------

def user_ratings(userId: int) -> dict[int, float]:
    """Ratings conhecidos do usuário (base + delta) — usado pelo motor híbrido."""
    ratings: dict[int, float] = {}
    if userId in state.base_matrix:
        ratings.update(state.base_matrix[userId])
    if state.delta:
        delta_matrix = state.delta.load()
        if userId in delta_matrix:
            ratings.update(delta_matrix[userId])
    return ratings


def cf_scores(userId: int, k: int | None = None) -> dict[int, float]:
    """
    Predições colaborativas para TODOS os filmes ainda não vistos do
    usuário (sem cortar em top_n) — usado pelo motor híbrido para
    combinar com o score de conteúdo antes de rankear.
    """
    if not state.ready() or userId not in state.base_matrix and (
        not state.delta or userId not in state.delta.load()
    ):
        return {}

    k = k or settings.rec_k_neighbors
    delta_matrix = state.delta.load() if state.delta else {}
    neighbors = _find_neighbors(userId, k, delta_matrix)
    return _predict(userId, neighbors, delta_matrix)


def recommend(userId: int, k: int | None = None, top_n: int | None = None) -> dict:
    if not state.ready():
        return {"error": "Índice não inicializado. Aguarde o startup ou chame /admin/rebuild."}

    k     = k     or settings.rec_k_neighbors
    top_n = top_n or settings.rec_top_n

    delta_matrix = state.delta.load() if state.delta else {}

    if userId not in state.base_matrix and userId not in delta_matrix:
        return {"error": f"Usuário {userId} não encontrado."}

    t0        = time.perf_counter()
    neighbors = _find_neighbors(userId, k, delta_matrix)
    preds     = _predict(userId, neighbors, delta_matrix)
    recs      = sorted(preds.items(), key=lambda x: x[1], reverse=True)[:top_n]
    elapsed   = time.perf_counter() - t0

    return {
        "userId":         userId,
        "method":          settings.rec_method,
        "k_neighbors":     k,
        "elapsed_ms":      round(elapsed * 1000, 2),
        "recommendations": [{"movieId": mid, "score": round(s, 4)} for mid, s in recs],
        "neighbors":       [{"userId": uid, "similarity": round(s, 4)} for uid, s in neighbors],
    }
