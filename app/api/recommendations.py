from fastapi import APIRouter, Depends, HTTPException, Query
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.auth.admin import require_self_or_admin
from app.db.connection import get_db
from app.recommender import content, engine, hybrid, movie_info, popularity

router = APIRouter(prefix="/recommendations", tags=["recommendations"])


def _normalize_user_id(raw: str) -> int | str:
    """
    Duas origens de usuário coexistem na base: importados do MovieLens
    (ratings.csv/tags.csv) usam id numérico; cadastrados via
    /auth/signup usam ObjectId do Mongo (string de 24 chars hex — não é
    UUID de verdade, é o formato nativo do Mongo). Os motores guardam a
    chave do jeito que ela chegou do banco, então aqui só precisamos
    bater o tipo: se a URL trouxe só dígitos, vira int (bate com o dado
    importado); senão, fica string (bate com o ObjectId).
    """
    return int(raw) if raw.isdigit() else raw


def _enrich(result: dict, key: str) -> dict:
    """
    Injeta os campos de exibição (poster, ano, gênero principal,
    duração, nota, sinopse) em cada item de `result[key]`, buscando por
    `movieId` no cache de app.recommender.movie_info. Não sobrescreve
    `score`/`mean`/`count`/`cf_score`/`cb_score` — só adiciona os campos
    que faltam pro frontend montar o card sem outra chamada.
    """
    for item in result.get(key, []):
        item.update(movie_info.get(item["movieId"]))
    return result


@router.get("/collaborative/users/{userId}", dependencies=[Depends(require_self_or_admin)])
async def get_recommendations(
    userId: str,
    k:     int = Query(default=None, ge=1, le=200),
    top_n: int = Query(default=None, ge=1, le=100),
):
    """Recomendações colaborativas (usuários com gosto parecido). k = nº de vizinhos, top_n = quantos filmes retornar. Exige ser o próprio userId ou X-Admin-Key."""
    result = engine.recommend(_normalize_user_id(userId), k=k, top_n=top_n)
    if "error" in result:
        status = 503 if "Índice" in result["error"] else 404
        raise HTTPException(status_code=status, detail=result["error"])
    return _enrich(result, "recommendations")


@router.get("/content/users/{userId}", dependencies=[Depends(require_self_or_admin)])
async def get_content_recommendations(
    userId: str,
    top_n: int = Query(default=None, ge=1, le=100),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Recomendações baseadas em conteúdo (gênero + tags + sinopse), sem depender de outros usuários. Exige ser o próprio userId ou X-Admin-Key."""
    result = await content.recommend(db, _normalize_user_id(userId), top_n=top_n)
    if "error" in result:
        status = 503 if "não inicializado" in result["error"] else 404
        raise HTTPException(status_code=status, detail=result["error"])
    return _enrich(result, "recommendations")


@router.get("/content/movies/{movieId}/similar")
async def get_similar_movies(
    movieId: int,
    top_n: int = Query(default=10, ge=1, le=100),
):
    """Filmes mais parecidos com movieId por conteúdo — útil para telas de 'filmes parecidos'. Rota pública: não depende de nenhum usuário."""
    result = content.similar_movies(movieId, top_n=top_n)
    if "error" in result:
        status = 503 if "não inicializado" in result["error"] else 404
        raise HTTPException(status_code=status, detail=result["error"])
    return _enrich(result, "similar")


@router.get("/popular")
async def get_popular(top_n: int = Query(default=10, ge=1, le=100)):
    """Ranking global de popularidade (média bayesiana) — não personalizado, sem depender de usuário. Rota pública."""
    result = popularity.recommend(top_n=top_n)
    if "error" in result:
        raise HTTPException(status_code=503, detail=result["error"])
    return _enrich(result, "recommendations")


@router.get("/popular/users/{userId}", dependencies=[Depends(require_self_or_admin)])
async def get_popular_for_user(
    userId: str,
    top_n: int = Query(default=10, ge=1, le=100),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Mesmo ranking de popularidade, só removendo filmes que o usuário já avaliou. Exige ser o próprio userId ou X-Admin-Key."""
    result = await popularity.recommend_for_user(db, _normalize_user_id(userId), top_n=top_n)
    if "error" in result:
        raise HTTPException(status_code=503, detail=result["error"])
    return _enrich(result, "recommendations")


@router.get("/hybrid/users/{userId}", dependencies=[Depends(require_self_or_admin)])
async def get_hybrid_recommendations(
    userId: str,
    k:     int = Query(default=None, ge=1, le=200),
    top_n: int = Query(default=None, ge=1, le=100),
    alpha: float = Query(default=None, ge=0.0, le=1.0),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    """Combina colaborativo + conteúdo (alpha pesa o colaborativo); cai em popularidade no cold-start. Exige ser o próprio userId ou X-Admin-Key."""
    result = await hybrid.recommend(db, _normalize_user_id(userId), k=k, top_n=top_n, alpha=alpha)
    if "error" in result:
        raise HTTPException(status_code=503, detail=result["error"])
    return _enrich(result, "recommendations")
