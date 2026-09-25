"""
Histórico de interações do usuário com filmes - modelo swipe.

Cada documento na coleção `history` representa a relação de um usuário
com um filme e guarda a ação do swipe + o rating derivado dela:

Documento:
    {
        userId:    str  (ObjectId do usuário),
        movieId:   int,
        action:    "liked" | "saved" | "not_interested" | "disliked",
        rating:    float,   # derivado automaticamente da ação (ver ACTION_RATING)
        createdAt: int,     # timestamp da primeira interação
        updatedAt: int      # timestamp da última atualização
    }

Tabela de ações → ratings:
    liked           → 5.0   (já assistiu e gostou)
    saved           → 4.0   (não assistiu, salvou para depois)
    not_interested  → 2.0   (não assistiu, não quer ver)
    disliked        → 1.0   (já assistiu e não gostou)

Regras de negócio:
    - Um filme tem no máximo um documento por usuário (upsert).
    - O rating é sempre derivado da ação - não é informado manualmente.
    - Qualquer ação pode sobrescrever qualquer outra (transições livres).
    - Caso de uso principal: "saved" → "liked" ou "disliked" após assistir.

Estatísticas retornadas em GET /history/stats:
    {
        total:          int,
        liked:          int,
        saved:          int,
        not_interested: int,
        disliked:       int,
        avgRating:      float | None
    }
"""

import time

from fastapi import APIRouter, Depends, HTTPException, Query, status
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel, Field

from app.auth.dependencies import get_current_user
from app.db.connection import get_db
from app.recommender.engine import state
from app.recommender import movie_info

router = APIRouter(prefix="/history", tags=["history"])

# ---------------------------------------------------------------------------
# Mapeamento canônico: ação → rating
# ---------------------------------------------------------------------------

ACTION_RATING: dict[str, float] = {
    "liked":          5.0,  # já assistiu e gostou
    "saved":          4.0,  # nunca assistiu, salvou para depois
    "not_interested": 2.0,  # nunca assistiu, não quer ver
    "disliked":       1.0,  # já assistiu e não gostou
}

VALID_ACTIONS = set(ACTION_RATING.keys())

# Ações que indicam que o usuário já assistiu ao filme
WATCHED_ACTIONS = {"liked", "disliked"}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class SwipeIn(BaseModel):
    movieId: int = Field(..., gt=0)
    action:  str = Field(
        ...,
        description="liked | saved | not_interested | disliked",
    )

    model_config = {"json_schema_extra": {
        "examples": [
            {"movieId": 318, "action": "liked"},
            {"movieId": 527, "action": "saved"},
            {"movieId": 100, "action": "not_interested"},
            {"movieId": 200, "action": "disliked"},
        ]
    }}


class SwipeOut(BaseModel):
    movieId:   int
    action:    str
    rating:    float
    watched:   bool   # True quando a ação implica que o usuário já assistiu
    updatedAt: int


class StatsOut(BaseModel):
    total:          int
    liked:          int
    saved:          int
    not_interested: int
    disliked:       int
    avgRating:      float | None


# ---------------------------------------------------------------------------
# Rotas
# ---------------------------------------------------------------------------

@router.post("", response_model=SwipeOut, status_code=201)
async def swipe(
    body: SwipeIn,
    current_user: dict = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Registra ou atualiza a interação de swipe do usuário com um filme.

    O rating é derivado automaticamente da ação:
        liked           → 5.0
        saved           → 4.0
        not_interested  → 2.0
        disliked        → 1.0

    Permite atualizar a qualquer momento - ex.: "saved" → "liked" após assistir.
    """
    if body.action not in VALID_ACTIONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Ação inválida. Use: {', '.join(sorted(VALID_ACTIONS))}",
        )

    ts     = int(time.time())
    uid    = current_user["id"]
    rating = ACTION_RATING[body.action]

    await db.history.update_one(
        {"userId": uid, "movieId": body.movieId},
        {
            "$set": {
                "action":    body.action,
                "rating":    rating,
                "updatedAt": ts,
            },
            "$setOnInsert": {"createdAt": ts},
        },
        upsert=True,
    )

    # Sincroniza na coleção ratings para o motor de recomendação
    await db.ratings.update_one(
        {"userId": uid, "movieId": body.movieId},
        {"$set": {"rating": rating, "timestamp": ts}},
        upsert=True,
    )

    # Atualiza delta em memória para recomendações imediatas. uid é
    # ObjectId (str) pra usuário real — delta.py já normaliza sozinho
    # (int quando dígito, str senão), não precisa mais converter aqui.
    if state.delta:
        state.delta.append([{
            "userId":    uid,
            "movieId":   body.movieId,
            "rating":    rating,
            "timestamp": ts,
        }])

    return SwipeOut(
        movieId=body.movieId,
        action=body.action,
        rating=rating,
        watched=body.action in WATCHED_ACTIONS,
        updatedAt=ts,
    )


@router.get("", response_model=list[SwipeOut])
async def get_history(
    action: str | None = Query(None, description="Filtra por ação: liked | saved | not_interested | disliked"),
    skip:   int        = Query(0,    ge=0),
    limit:  int        = Query(50,   ge=1, le=200),
    current_user: dict = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Retorna o histórico de swipes do usuário autenticado.

    Filtre por ação: ?action=liked, ?action=saved, etc.
    """
    if action and action not in VALID_ACTIONS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Ação inválida. Use: {', '.join(sorted(VALID_ACTIONS))}",
        )

    query: dict = {"userId": current_user["id"]}
    if action:
        query["action"] = action

    cursor = (
        db.history
        .find(query, projection={"_id": 0, "userId": 0})
        .sort("updatedAt", -1)
        .skip(skip)
        .limit(limit)
    )
    docs = await cursor.to_list(length=limit)

    return [
        SwipeOut(
            movieId=d["movieId"],
            action=d["action"],
            rating=d["rating"],
            watched=d["action"] in WATCHED_ACTIONS,
            updatedAt=d["updatedAt"],
        )
        for d in docs
    ]

@router.get("/saved")
async def get_saved_movies(
    skip:  int = Query(default=0, ge=0),
    limit: int = Query(default=25, ge=1, le=200),
    current_user: dict = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Filmes salvos do usuário, já com os campos de exibição (poster/ano/gênero/duração/nota) — mesmo formato das rotas de /recommendations."""
    user_id = current_user["id"]

    total = await db.history.count_documents({"userId": user_id, "action": "saved"})

    cursor = (
        db.history
        .find({"userId": user_id, "action": "saved"})
        .sort("updatedAt", -1)
        .skip(skip)
        .limit(limit)
    )
    docs = await cursor.to_list(length=None)

    movies = []
    for d in docs:
        item = {"movieId": d["movieId"], "savedAt": d.get("updatedAt")}
        item.update(movie_info.get(d["movieId"]))
        movies.append(item)

    return {"total": total, "skip": skip, "limit": limit, "movies": movies}

@router.get("/stats", response_model=StatsOut)
async def get_stats(
    current_user: dict = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Retorna estatísticas de swipe do usuário:
        total, liked, saved, not_interested, disliked, avgRating
    """
    uid = current_user["id"]

    pipeline = [
        {"$match": {"userId": uid}},
        {"$group": {
            "_id": None,
            "total":          {"$sum": 1},
            "liked":          {"$sum": {"$cond": [{"$eq": ["$action", "liked"]},          1, 0]}},
            "saved":          {"$sum": {"$cond": [{"$eq": ["$action", "saved"]},          1, 0]}},
            "not_interested": {"$sum": {"$cond": [{"$eq": ["$action", "not_interested"]}, 1, 0]}},
            "disliked":       {"$sum": {"$cond": [{"$eq": ["$action", "disliked"]},       1, 0]}},
            "avgRating":      {"$avg": "$rating"},
        }},
    ]

    results = await db.history.aggregate(pipeline).to_list(length=1)

    if not results:
        return StatsOut(
            total=0, liked=0, saved=0, not_interested=0, disliked=0, avgRating=None,
        )

    r = results[0]
    return StatsOut(
        total=r["total"],
        liked=r["liked"],
        saved=r["saved"],
        not_interested=r["not_interested"],
        disliked=r["disliked"],
        avgRating=round(r["avgRating"], 2) if r.get("avgRating") else None,
    )


@router.delete("/{movie_id}", status_code=204)
async def delete_history(
    movie_id: int,
    current_user: dict = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Remove o swipe do usuário em um filme específico."""
    result = await db.history.delete_one(
        {"userId": current_user["id"], "movieId": movie_id}
    )
    if result.deleted_count == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Interação não encontrada.",
        )