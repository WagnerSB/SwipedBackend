from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.auth.admin import require_admin_key
from app.db.connection import get_db
from app.recommender import content, engine, movie_info, popularity
from app.recommender.engine import state

# dependencies no nível do router: aplica require_admin_key nas 6 rotas
# de uma vez, em vez de repetir em cada uma — X-Admin-Key obrigatória
# pra qualquer coisa aqui dentro.
router = APIRouter(prefix="/admin", tags=["admin"], dependencies=[Depends(require_admin_key)])


@router.post("/rebuild")
async def rebuild_index(db: AsyncIOMotorDatabase = Depends(get_db)):
    """Reconstrói o índice base (colaborativo) lendo todos os ratings do MongoDB."""
    result = await engine.rebuild(db)
    if result.get("status") == "error":
        raise HTTPException(status_code=500, detail=result["detail"])
    return result


@router.post("/content/rebuild")
async def rebuild_content(db: AsyncIOMotorDatabase = Depends(get_db)):
    """Reconstrói o catálogo de conteúdo (gênero + tags + sinopse) lendo movies/tags do MongoDB."""
    result = await content.rebuild(db)
    if result.get("status") == "error":
        raise HTTPException(status_code=500, detail=result["detail"])
    return result


@router.post("/popularity/rebuild")
async def rebuild_popularity(db: AsyncIOMotorDatabase = Depends(get_db)):
    """Reconstrói o ranking de popularidade (média bayesiana) lendo ratings/movies do MongoDB."""
    result = await popularity.rebuild(db)
    if result.get("status") == "error":
        raise HTTPException(status_code=500, detail=result["detail"])
    return result


@router.post("/movie_info/rebuild")
async def rebuild_movie_info(db: AsyncIOMotorDatabase = Depends(get_db)):
    """Recarrega o cache de exibição (poster/ano/gênero/duração/nota/sinopse) lendo movies do MongoDB. Rode depois de scripts/enrich_movies_tmdb.py."""
    return await movie_info.rebuild(db)


@router.post("/merge")
async def merge_delta(db: AsyncIOMotorDatabase = Depends(get_db)):
    """Incorpora o delta ao MongoDB e reconstrói o índice."""
    result = await engine.merge(db)
    if result.get("status") == "error":
        raise HTTPException(status_code=500, detail=result["detail"])
    return result


@router.get("/status")
async def status():
    delta_count = state.delta.count() if state.delta else 0
    return {
        "index_ready":         state.ready(),
        "base_users":          len(state.base_matrix),
        "delta_entries":       delta_count,
        "method":              engine.settings.rec_method,
        "content_ready":       content.state.ready(),
        "content_movies":      len(content.state.movie_ids),
        "content_tags_ativas": content.state.tags_ativas,
        "popularity_ready":    popularity.state.ready(),
        "popularity_movies":   len(popularity.state.ranking),
        "movie_info_ready":    movie_info.ready(),
    }
