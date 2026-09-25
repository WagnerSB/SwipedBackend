"""
Coleção `tags` — importação em lote de tags.csv (MovieLens: userId,
movieId, tag, timestamp). Consumida pelo motor content-based
(app/recommender/content.py) para enriquecer o perfil de conteúdo de
cada filme além de gênero/sinopse.

Diferente de /ratings/batch, aqui NÃO há upsert por (userId, movieId):
um mesmo par pode ter várias tags distintas, e repetir a mesma tag
entre usuários diferentes é sinal útil pro TF-IDF (não deduplicamos
aqui — a agregação por filme em content.py trata disso).
"""

import time

from fastapi import APIRouter, Depends
from motor.motor_asyncio import AsyncIOMotorDatabase
from pydantic import BaseModel, Field

from app.auth.admin import require_admin_key
from app.db.connection import get_db

router = APIRouter(prefix="/tags", tags=["tags"])


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------

class TagRecord(BaseModel):
    userId:  int = Field(..., gt=0)
    movieId: int = Field(..., gt=0)
    tag:     str = Field(..., min_length=1, max_length=200)


class BatchTagIn(BaseModel):
    tags: list[TagRecord] = Field(..., min_length=1, max_length=2000)


# ---------------------------------------------------------------------------
# Rotas
# ---------------------------------------------------------------------------

@router.post("/batch", status_code=201, dependencies=[Depends(require_admin_key)])
async def import_tags_batch(
    body: BatchTagIn,
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Importação em lote de tags.csv (uso administrativo/migração). Exige
    header X-Admin-Key. Aceita até 2.000 registros por chamada.
    Depois de importar, chame POST /admin/content/rebuild para o motor de
    conteúdo passar a usar as tags novas.
    """
    ts = int(time.time())
    docs = [
        {"userId": t.userId, "movieId": t.movieId, "tag": t.tag, "timestamp": ts}
        for t in body.tags
    ]
    result = await db.tags.insert_many(docs, ordered=False)
    return {"inserted": len(result.inserted_ids), "timestamp": ts}
