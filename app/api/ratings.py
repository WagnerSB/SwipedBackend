"""
Coleção `ratings` - leitura e importação em lote.

No modelo swipe, ratings NÃO são inseridos manualmente pelo app.
Eles são gerados automaticamente a partir das ações de swipe em POST /history.

Tabela de ações → ratings (para referência):
    liked           → 5.0
    saved           → 4.0
    not_interested  → 2.0
    disliked        → 1.0

Este módulo expõe apenas:
    POST /ratings/batch  - importação em lote (uso administrativo/migração, exige X-Admin-Key)
    GET  /ratings/me     - ratings do usuário autenticado
"""

import time

from fastapi import APIRouter, Depends
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel, Field
from pymongo import UpdateOne

from app.auth.admin import require_admin_key
from app.auth.dependencies import get_current_user
from app.db.connection import get_db
from app.recommender.engine import state

router = APIRouter(prefix="/ratings", tags=["ratings"])

# Rating válidos derivados das ações de swipe
VALID_RATINGS = {1.0, 2.0, 4.0, 5.0}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class RatingRecord(BaseModel):
    userId:  int   = Field(..., gt=0)
    movieId: int   = Field(..., gt=0)
    rating:  float = Field(..., description="1.0 | 2.0 | 4.0 | 5.0")


class BatchRatingIn(BaseModel):
    ratings: list[RatingRecord] = Field(..., min_length=1, max_length=1000)


class RatingOut(BaseModel):
    userId:    int
    movieId:   int
    rating:    float
    timestamp: int


# ---------------------------------------------------------------------------
# Rotas
# ---------------------------------------------------------------------------

@router.post("/batch", status_code=201, dependencies=[Depends(require_admin_key)])
async def import_ratings_batch(
    body: BatchRatingIn,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Importação em lote de ratings (uso administrativo / migração de dados).
    Exige header X-Admin-Key.

    Aceita até 1.000 registros por chamada.
    Ratings válidos: 1.0 (disliked), 2.0 (not_interested), 4.0 (saved), 5.0 (liked).
    """
    ts = int(time.time())

    ops = [
        UpdateOne(
            {"userId": r.userId, "movieId": r.movieId},
            {"$set": {"rating": r.rating, "timestamp": ts}},
            upsert=True,
        )
        for r in body.ratings
    ]

    result = await db.ratings.bulk_write(ops, ordered=False)

    if state.delta:
        state.delta.append([
            {
                "userId":    r.userId,
                "movieId":   r.movieId,
                "rating":    r.rating,
                "timestamp": ts,
            }
            for r in body.ratings
        ])

    return {
        "inserted":  result.upserted_count,
        "updated":   result.modified_count,
        "timestamp": ts,
    }


@router.get("/me", response_model=list[RatingOut])
async def get_my_ratings(
    skip:  int = 0,
    limit: int = 50,
    current_user: dict = Depends(get_current_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Retorna todos os ratings do usuário autenticado."""
    uid = current_user["id"]
    cursor = (
        db.ratings
        .find({"userId": uid}, projection={"_id": 0})
        .sort("timestamp", -1)
        .skip(skip)
        .limit(limit)
    )
    docs = await cursor.to_list(length=limit)
    return [
        RatingOut(
            userId=d["userId"],
            movieId=d["movieId"],
            rating=d["rating"],
            timestamp=d["timestamp"],
        )
        for d in docs
    ]
