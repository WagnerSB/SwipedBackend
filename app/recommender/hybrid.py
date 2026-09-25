"""
Motor de recomendação híbrido - combina colaborativo + conteúdo, com
popularidade como fallback de cold-start.

    score_final = alpha * score_colaborativo_normalizado + (1 - alpha) * score_conteúdo_normalizado

    alpha = 1.0 -> equivalente ao motor puramente colaborativo
    alpha = 0.0 -> equivalente ao motor puramente baseado em conteúdo

Os dois scores vêm de escalas diferentes (rating previsto ~1-5 vs.
similaridade de cosseno ~0-1), então cada um é normalizado (min-max)
antes de combinar - mesma lógica do protótipo offline (hybrid_model.py).

Cold-start: usuário sem nenhuma avaliação conhecida, ou sem vizinhos
colaborativos e sem perfil de conteúdo suficiente, cai no ranking de
popularidade - mesmo comportamento do protótipo offline.

Não mantém estado próprio: é uma camada fina sobre `engine.state`,
`content.state` e `popularity.state`, cada um construído/reconstruído
de forma independente pelos seus próprios /admin/*/rebuild. Por isso
não tem `startup()`/`rebuild()` aqui - nada pra (re)construir além do
que os três motores de base já fazem sozinhos.
"""

from motor.motor_asyncio import AsyncIOMotorDatabase

from app.config import settings
from app.recommender import content, engine, popularity


def _normalize_scores(scores: dict[int, float]) -> dict[int, float]:
    """Min-max simples, pra poder somar similaridade de conteúdo com rating previsto (escalas diferentes)."""
    if not scores:
        return {}
    values = list(scores.values())
    lo, hi = min(values), max(values)
    if hi == lo:
        return {mid: 1.0 for mid in scores}
    return {mid: (s - lo) / (hi - lo) for mid, s in scores.items()}


async def recommend(
    db: AsyncIOMotorDatabase,
    user_id: int,
    k: int | None = None,
    top_n: int | None = None,
    alpha: float | None = None,
) -> dict:
    top_n = top_n or settings.rec_top_n
    alpha = settings.hybrid_alpha if alpha is None else alpha

    cursor = db.ratings.find({"userId": user_id}, projection={"movieId": 1, "_id": 0})
    seen = {d["movieId"] for d in await cursor.to_list(length=None)}

    # --- cold-start: usuário sem nenhuma avaliação conhecida -> popularidade pura ---
    if not seen:
        pop = popularity.recommend(top_n=top_n)
        if "error" in pop:
            return pop
        return {"userId": user_id, "source": "popularity_cold_start", "alpha": alpha, **pop}

    cf_raw = engine.cf_scores(user_id, k=k)
    cb_raw = await content.profile_scores(db, user_id)

    cf_norm = _normalize_scores(cf_raw)
    cb_norm = _normalize_scores(cb_raw)

    candidates = (set(cf_norm) | set(cb_norm)) - seen

    # --- sem vizinhos colaborativos nem perfil de conteúdo suficiente -> popularidade ---
    if not candidates:
        pop = popularity.recommend(top_n=top_n, exclude=seen)
        if "error" in pop:
            return pop
        return {"userId": user_id, "source": "popularity_no_candidates", "alpha": alpha, **pop}

    combined = {
        mid: alpha * cf_norm.get(mid, 0.0) + (1 - alpha) * cb_norm.get(mid, 0.0)
        for mid in candidates
    }
    ranked = sorted(combined.items(), key=lambda x: x[1], reverse=True)[:top_n]

    titles = content.state.titles

    return {
        "userId": user_id,
        "source": "hybrid",
        "alpha": alpha,
        "recommendations": [
            {
                "movieId":  mid,
                "title":    titles.get(mid),
                "score":    round(score, 4),
                "cf_score": round(cf_norm.get(mid, 0.0), 4),
                "cb_score": round(cb_norm.get(mid, 0.0), 4),
            }
            for mid, score in ranked
        ],
    }
