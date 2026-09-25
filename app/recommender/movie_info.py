"""
Cache em memória dos campos de exibição de cada filme — título, gênero
principal, poster, ano, duração, nota e sinopse — usado pelas rotas de
`/recommendations/*` (e `/history/saved`) pra devolver o card pronto,
sem o frontend precisar buscar cada filme separado no TMDB (nem expor
API key nenhuma no app: o poster_path aqui é só o caminho relativo; a
URL final é montada no frontend contra o CDN público do TMDB, que não
exige key:

    https://image.tmdb.org/t/p/w500{poster_path}

Fonte: coleção `movies`. `poster_path`, `release_year`,
`runtime_minutes`, `vote_average` vêm de `scripts/enrich_movies_tmdb.py`;
`overview` já existe desde a importação original (`scripts/import_movies.py`).
`primary_genre` é derivado aqui mesmo do campo `genres` já existente
(primeiro da lista "Ação|Comédia" -> "Ação"), sem precisar de mais uma
chamada ao TMDB.

Módulo independente dos outros 3 motores — cada rota de recomendação
chama `get(movieId)` pra montar a resposta, mas o motor em si (quem
decide o ranking) não sabe nada sobre poster/ano/sinopse/etc.
"""

from motor.motor_asyncio import AsyncIOMotorDatabase

_info: dict[int, dict] = {}


def ready() -> bool:
    return bool(_info)


def get(movie_id: int) -> dict:
    """Campos de exibição do filme, ou {} se ele não estiver no cache (ainda não carregado ou id inválido)."""
    return _info.get(movie_id, {})


def _primary_genre(genres: str | None) -> str | None:
    if not genres:
        return None
    first = genres.split("|")[0].strip()
    return first or None


async def _load(db: AsyncIOMotorDatabase) -> dict[int, dict]:
    cursor = db.movies.find(
        {},
        projection={
            "title": 1, "genres": 1, "overview": 1, "poster_path": 1,
            "release_year": 1, "runtime_minutes": 1, "vote_average": 1,
        },
    )
    docs = await cursor.to_list(length=None)

    info = {}
    for d in docs:
        info[d["_id"]] = {
            "title":           d.get("title", ""),
            "overview":        d.get("overview") or None,
            "primary_genre":   _primary_genre(d.get("genres")),
            "poster_path":     d.get("poster_path"),
            "release_year":    d.get("release_year"),
            "runtime_minutes": d.get("runtime_minutes"),
            "vote_average":    d.get("vote_average"),
        }
    return info


async def startup(db: AsyncIOMotorDatabase) -> None:
    global _info
    print("[movie_info] Carregando dados de exibição do MongoDB...", flush=True)
    _info = await _load(db)
    print(f"[movie_info] {len(_info):,} filmes prontos.", flush=True)


async def rebuild(db: AsyncIOMotorDatabase) -> dict:
    global _info
    _info = await _load(db)
    return {"status": "ok", "movies": len(_info)}