"""
Motor de recomendação por popularidade - adaptado para MongoDB.

Terceira contrapartida do padrão `engine.py` (colaborativo) /
`content.py` (conteúdo): em vez de vizinhos por rating ou similaridade
de conteúdo, gera um ranking global via média bayesiana ponderada
(mesma fórmula do "weighted rating" do IMDB), equilibrando a nota média
de um filme com o volume de avaliações que ele recebeu - evita que um
filme com poucas notas altas (ex.: 2 notas 5.0) fique acima de um filme
com milhares de notas 4.5:

    score = (v / (v + m)) * R + (m / (v + m)) * C

    v = nº de votos do filme        R = média de nota do filme
    m = nº mínimo de votos "confiável" (percentil settings.popularity_min_count_quantile)
    C = média de nota de todo o catálogo

Não personaliza - o ranking é o mesmo para todo mundo - mas
`recommend_for_user` filtra os filmes que o usuário-alvo já avaliou,
igual ao protótipo offline. Serve também como fallback de cold-start
para os outros dois motores: usuário ou filme novo sem histórico
suficiente pode cair neste ranking.
"""

import time

import numpy as np
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.config import settings


# ---------------------------------------------------------------------------
# Estado global
# ---------------------------------------------------------------------------

class PopularityState:
    def __init__(self) -> None:
        self.ranking: list[dict] = []  # já ordenado por score desc
        self.global_mean: float = 3.0

    def ready(self) -> bool:
        return bool(self.ranking)


state = PopularityState()


# ---------------------------------------------------------------------------
# Agregação no MongoDB
# ---------------------------------------------------------------------------

async def _aggregate_ratings(db: AsyncIOMotorDatabase) -> list[dict]:
    """
    $group direto no MongoDB: 1 documento por filme com {movieId, mean,
    count} - evita trazer cada rating individual pra agregar em Python
    (equivalente ao `ratings.groupby("movieId")["rating"].agg(...)` do
    protótipo offline).
    """
    pipeline = [
        {"$group": {"_id": "$movieId", "mean": {"$avg": "$rating"}, "count": {"$sum": 1}}},
    ]
    stats = []
    async for doc in db.ratings.aggregate(pipeline, batchSize=10_000):
        stats.append({"movieId": doc["_id"], "mean": doc["mean"], "count": doc["count"]})
    return stats


async def _load_titles(db: AsyncIOMotorDatabase) -> dict[int, str]:
    cursor = db.movies.find({}, projection={"title": 1})
    docs = await cursor.to_list(length=None)
    return {d["_id"]: d.get("title", "") for d in docs}


# ---------------------------------------------------------------------------
# Construção do ranking
# ---------------------------------------------------------------------------

def _build_ranking(stats: list[dict], titles: dict[int, str]) -> None:
    if not stats:
        state.ranking = []
        return

    counts = np.array([s["count"] for s in stats], dtype=np.float64)
    means  = np.array([s["mean"]  for s in stats], dtype=np.float64)

    C = float(means.mean())
    m = float(np.quantile(counts, settings.popularity_min_count_quantile))

    scores = (counts / (counts + m)) * means + (m / (counts + m)) * C

    rows = [
        {
            "movieId": s["movieId"],
            "title":   titles.get(s["movieId"], ""),
            "mean":    round(float(s["mean"]), 2),
            "count":   int(s["count"]),
            "score":   round(float(score), 4),
        }
        for s, score in zip(stats, scores)
    ]
    rows.sort(key=lambda r: r["score"], reverse=True)

    state.ranking     = rows
    state.global_mean = C


# ---------------------------------------------------------------------------
# Startup / rebuild
# ---------------------------------------------------------------------------

async def startup(db: AsyncIOMotorDatabase) -> None:
    stats = await _aggregate_ratings(db)
    if not stats:
        print("[popularity] Nenhum rating no banco. Ranking não construído.", flush=True)
        return
    titles = await _load_titles(db)
    _build_ranking(stats, titles)
    print(f"[popularity] Ranking pronto: {len(state.ranking):,} filmes.", flush=True)


async def rebuild(db: AsyncIOMotorDatabase) -> dict:
    print("[popularity] Rebuild solicitado...", flush=True)
    t0 = time.perf_counter()

    stats = await _aggregate_ratings(db)
    if not stats:
        return {"status": "error", "detail": "Nenhum rating encontrado no banco."}

    titles = await _load_titles(db)
    _build_ranking(stats, titles)

    return {
        "status":     "ok",
        "movies":     len(state.ranking),
        "global_mean": round(state.global_mean, 2),
        "elapsed_s":  round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Pontos de entrada para as rotas
# ---------------------------------------------------------------------------

def recommend(top_n: int = 10, exclude: set[int] | None = None) -> dict:
    """Ranking global - não depende de usuário nem de banco (usa o estado já construído)."""
    if not state.ready():
        return {"error": "Ranking de popularidade não inicializado. Aguarde o startup ou chame /admin/popularity/rebuild."}

    exclude = exclude or set()
    top = [row for row in state.ranking if row["movieId"] not in exclude][:top_n]
    return {"recommendations": top}


async def recommend_for_user(db: AsyncIOMotorDatabase, user_id: int, top_n: int = 10) -> dict:
    """
    Não personaliza o score em si (é o mesmo ranking pra todo mundo), só
    tira da lista os filmes que esse usuário específico já avaliou -
    mesmo comportamento do `recommend_for_user` do protótipo offline.
    """
    if not state.ready():
        return {"error": "Ranking de popularidade não inicializado. Aguarde o startup ou chame /admin/popularity/rebuild."}

    cursor = db.ratings.find({"userId": user_id}, projection={"movieId": 1, "_id": 0})
    docs = await cursor.to_list(length=None)
    exclude = {d["movieId"] for d in docs}

    top = [row for row in state.ranking if row["movieId"] not in exclude][:top_n]
    return {"userId": user_id, "recommendations": top}
