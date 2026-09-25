"""
Motor de recomendação baseado em conteúdo — adaptado para MongoDB.

Contrapartida de `engine.py` (colaborativo): em vez de vizinhos por
histórico de rating, constrói um catálogo vetorizado (TF-IDF de gênero +
tags de usuário + sinopse, quando houver) e recomenda, para cada
usuário, os filmes ainda não vistos mais similares ao perfil que emerge
das notas que ele já deu (perfil = soma ponderada dos vetores dos filmes
com rating >= LIKE_THRESHOLD).

Não depende do motor colaborativo (engine.py/state) — lê os ratings do
próprio usuário sob demanda em `db.ratings`, para os dois módulos
poderem ser reconstruídos/reiniciados de forma independente.

POR QUE GÊNERO, TAGS E SINOPSE SÃO BLOCOS TF-IDF SEPARADOS
------------------------------------------------------------
Ver a docstring de `movie_data.py` (protótipo offline/CSV) para o
raciocínio completo: concatenar tudo num único texto faz o IDF penalizar
"Drama" tão pouco (aparece em dezenas de milhares de filmes) que ele
nunca pesa de verdade, não importa quantas vezes se repita dentro de um
documento. Por isso aqui: três matrizes TF-IDF independentes, cada uma
normalizada (L2) por linha, empilhadas lado a lado com pesos explícitos
(`settings.content_genre_weight`, `settings.content_tag_weight`, e o
restante para sinopse). Tags são detectadas automaticamente — se a
coleção `tags` estiver vazia, o bloco de tags é simplesmente omitido e o
catálogo se comporta como gênero+sinopse puro.

CONFIANÇA / SHRINKAGE PRA FILME COM METADADO POBRE
------------------------------------------------------------
Problema real observado em produção: um filme com pouquíssimo metadado
(ex.: um único gênero, sem sinopse, sem tag) vira, depois da
normalização L2, um vetor com um ÚNICO eixo não-zero — ou seja, um
vetor unitário "puro" naquele eixo. Cosseno entre dois filmes assim,
se compartilharem esse único eixo, dá ~1.0 mesmo sem nenhuma relação
real de conteúdo — quanto mais pobre o metadado, mais espuriamente
"parecido" com qualquer coisa no mesmo eixo o filme fica.

Por isso, `state.confidence[i]` guarda, por filme, `min(1, nnz / m)`,
onde `nnz` é o nº de termos TF-IDF não-zero (gênero+tags+sinopse
somados) e `m = settings.content_min_terms`. Toda similaridade de
conteúdo (recommend, similar_movies, profile_scores) é multiplicada
por esse fator antes de rankear — mesma lógica de shrinkage por
evidência insuficiente do motor de popularidade, só que aqui "evidência"
é riqueza de metadado em vez de nº de votos.
"""

import time

import numpy as np
from motor.motor_asyncio import AsyncIOMotorDatabase
from scipy import sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from app.config import settings

# notas >= a este valor entram no perfil de gosto do usuário
LIKE_THRESHOLD = 3.0


# ---------------------------------------------------------------------------
# Parsing do campo "genres" (aceita tanto "Ação|Comédia" quanto lista de dicts)
# ---------------------------------------------------------------------------

def _parse_genres(raw) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [g for g in raw if isinstance(g, str) and g] or [
            g.get("name", "") for g in raw if isinstance(g, dict) and g.get("name")
        ]
    raw = str(raw).strip()
    if not raw:
        return []
    return [g for g in raw.split("|") if g]


# ---------------------------------------------------------------------------
# Estado global
# ---------------------------------------------------------------------------

class ContentState:
    def __init__(self) -> None:
        self.movie_ids:  list[int]       = []
        self.titles:     dict[int, str]  = {}
        self.id_to_row:  dict[int, int]  = {}
        self.matrix:     sp.csr_matrix | None = None
        self.confidence: np.ndarray | None = None  # shrinkage por riqueza de metadado, ver docstring do módulo
        self.tags_ativas = False

    def ready(self) -> bool:
        return self.matrix is not None and bool(self.movie_ids)


state = ContentState()


# ---------------------------------------------------------------------------
# Carrega filmes e tags do MongoDB
# ---------------------------------------------------------------------------

async def _load_movies_from_db(db: AsyncIOMotorDatabase) -> list[dict]:
    print("[content] Carregando filmes do MongoDB...", flush=True)
    t0 = time.perf_counter()

    cursor = db.movies.find({}, batch_size=50_000)
    movies = await cursor.to_list(length=None)

    print(f"[content] {len(movies):,} filmes em {time.perf_counter()-t0:.1f}s", flush=True)
    return movies


async def _load_tags_from_db(db: AsyncIOMotorDatabase) -> dict[int, str]:
    """
    Agrega a coleção `tags` (userId, movieId, tag) por filme direto no
    MongoDB (`$group`), em vez de trazer cada linha e agregar em Python —
    mais barato para uma coleção que pode ter dezenas de milhões de
    documentos (equivalente ao tags.csv do ml-32m).
    """
    print("[content] Agregando tags do MongoDB...", flush=True)
    t0 = time.perf_counter()

    tags_by_movie: dict[int, str] = {}
    pipeline = [{"$group": {"_id": "$movieId", "tags": {"$push": "$tag"}}}]

    async for doc in db.tags.aggregate(pipeline, batchSize=10_000):
        joined = " ".join(
            str(t).strip().lower().replace(" ", "_") for t in doc["tags"] if t
        )
        if joined:
            tags_by_movie[doc["_id"]] = joined

    print(
        f"[content] tags agregadas para {len(tags_by_movie):,} filmes "
        f"em {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return tags_by_movie


# ---------------------------------------------------------------------------
# Construção do catálogo vetorizado
# ---------------------------------------------------------------------------

def _build_catalog(movies: list[dict], tags_by_movie: dict[int, str]) -> None:
    t0 = time.perf_counter()

    movie_ids = [m["_id"] for m in movies]
    titles    = {m["_id"]: m.get("title", "") for m in movies}

    genre_docs = [
        " ".join(t.replace(" ", "_") for t in _parse_genres(m.get("genres")))
        for m in movies
    ]

    genre_vectorizer = TfidfVectorizer()
    genre_matrix = normalize(genre_vectorizer.fit_transform(genre_docs))
    blocks = [genre_matrix * settings.content_genre_weight]

    tags_ativas = bool(tags_by_movie)
    tag_weight  = settings.content_tag_weight if tags_ativas else 0.0
    if tags_ativas:
        tag_docs = [tags_by_movie.get(mid, "") for mid in movie_ids]
        tag_vectorizer = TfidfVectorizer(max_features=20_000)
        tag_matrix = normalize(tag_vectorizer.fit_transform(tag_docs))
        blocks.append(tag_matrix * tag_weight)

    overview_weight = 1 - settings.content_genre_weight - tag_weight
    overview_docs = [m.get("overview") or "" for m in movies]
    if overview_weight > 0 and any(overview_docs):
        overview_vectorizer = TfidfVectorizer(max_features=20_000)
        overview_matrix = normalize(overview_vectorizer.fit_transform(overview_docs))
        blocks.append(overview_matrix * overview_weight)

    matrix = sp.hstack(blocks, format="csr") if len(blocks) > 1 else blocks[0].tocsr()

    # nº de termos TF-IDF não-zero por filme (gênero+tags+sinopse somados) ->
    # confiança na similaridade desse filme como candidato (ver docstring do módulo)
    nnz = matrix.getnnz(axis=1).astype(np.float64)
    confidence = np.minimum(1.0, nnz / settings.content_min_terms)

    state.movie_ids   = movie_ids
    state.titles      = titles
    state.id_to_row   = {mid: i for i, mid in enumerate(movie_ids)}
    state.matrix      = matrix
    state.confidence  = confidence
    state.tags_ativas = tags_ativas

    print(
        f"[content] Catálogo pronto: {len(movie_ids):,} filmes "
        f"(tags {'ativas' if tags_ativas else 'ausentes/inativas'}) "
        f"em {time.perf_counter()-t0:.1f}s",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Startup / rebuild
# ---------------------------------------------------------------------------

async def startup(db: AsyncIOMotorDatabase) -> None:
    movies = await _load_movies_from_db(db)
    if not movies:
        print("[content] Nenhum filme no banco. Catálogo não construído.", flush=True)
        return
    tags_by_movie = await _load_tags_from_db(db)
    _build_catalog(movies, tags_by_movie)


async def rebuild(db: AsyncIOMotorDatabase) -> dict:
    print("[content] Rebuild solicitado...", flush=True)
    t0 = time.perf_counter()

    movies = await _load_movies_from_db(db)
    if not movies:
        return {"status": "error", "detail": "Nenhum filme encontrado no banco."}

    tags_by_movie = await _load_tags_from_db(db)
    _build_catalog(movies, tags_by_movie)

    return {
        "status":     "ok",
        "movies":     len(state.movie_ids),
        "tags_ativas": state.tags_ativas,
        "elapsed_s":  round(time.perf_counter() - t0, 2),
    }


# ---------------------------------------------------------------------------
# Perfil de gosto do usuário
# ---------------------------------------------------------------------------

async def _load_user_ratings(db: AsyncIOMotorDatabase, user_id: int) -> dict[int, float]:
    cursor = db.ratings.find(
        {"userId": user_id}, projection={"movieId": 1, "rating": 1, "_id": 0}
    )
    docs = await cursor.to_list(length=None)
    return {d["movieId"]: float(d["rating"]) for d in docs}


def _build_profile(user_ratings: dict[int, float]) -> np.ndarray | None:
    """
    Perfil = soma dos vetores dos filmes gostados, ponderada pela
    distância da nota ao ponto neutro (LIKE_THRESHOLD - 1). Retorna None
    se o usuário não tiver nenhum filme acima do limiar (cold-start de
    conteúdo) ou nenhum dos filmes avaliados estiver no catálogo atual.
    """
    rows, weights = [], []
    for movie_id, rating in user_ratings.items():
        if rating < LIKE_THRESHOLD:
            continue
        row = state.id_to_row.get(movie_id)
        if row is None:
            continue
        rows.append(row)
        weights.append(rating - (LIKE_THRESHOLD - 1))  # >= 1.0

    if not rows:
        return None

    sub     = state.matrix[rows]
    weights = np.array(weights).reshape(-1, 1)
    profile = sub.multiply(weights).sum(axis=0)
    return np.asarray(profile)


# ---------------------------------------------------------------------------
# Pontos de entrada para as rotas
# ---------------------------------------------------------------------------

async def profile_scores(db: AsyncIOMotorDatabase, user_id: int) -> dict[int, float]:
    """
    Score de conteúdo do usuário para TODO o catálogo, sem cortar em
    top_n nem excluir os filmes já vistos — usado pelo motor híbrido
    (hybrid.py) para combinar com o score colaborativo antes de rankear.
    `recommend()` abaixo é a versão "pronta pra rota", que já corta e
    filtra; esta é a versão "crua" reaproveitada internamente.
    """
    if not state.ready():
        return {}

    user_ratings = await _load_user_ratings(db, user_id)
    profile = _build_profile(user_ratings)
    if profile is None:
        return {}

    sims = cosine_similarity(profile, state.matrix).ravel() * state.confidence
    return dict(zip(state.movie_ids, sims.tolist()))


async def recommend(
    db: AsyncIOMotorDatabase,
    user_id: int,
    top_n: int | None = None,
) -> dict:
    if not state.ready():
        return {"error": "Catálogo de conteúdo não inicializado. Aguarde o startup ou chame /admin/content/rebuild."}

    top_n = top_n or settings.rec_top_n

    user_ratings = await _load_user_ratings(db, user_id)
    if not user_ratings:
        return {"error": f"Usuário {user_id} não encontrado ou sem avaliações."}

    profile = _build_profile(user_ratings)
    if profile is None:
        return {
            "error": (
                f"Usuário {user_id} não tem avaliações suficientes "
                f"(>= {LIKE_THRESHOLD}) para montar um perfil de conteúdo."
            )
        }

    t0   = time.perf_counter()
    sims = cosine_similarity(profile, state.matrix).ravel() * state.confidence
    seen  = set(user_ratings.keys())
    order = np.argsort(sims)[::-1]

    recs: list[tuple[int, float]] = []
    for row in order:
        mid = state.movie_ids[row]
        if mid in seen:
            continue
        recs.append((mid, float(sims[row])))
        if len(recs) >= top_n:
            break
    elapsed = time.perf_counter() - t0

    return {
        "userId":         user_id,
        "tags_ativas":    state.tags_ativas,
        "elapsed_ms":     round(elapsed * 1000, 2),
        "recommendations": [
            {"movieId": mid, "title": state.titles.get(mid), "score": round(s, 4)}
            for mid, s in recs
        ],
    }


def similar_movies(movie_id: int, top_n: int = 10) -> dict:
    """Recomendação filme-a-filme ('filmes parecidos com X') — não depende de usuário."""
    if not state.ready():
        return {"error": "Catálogo de conteúdo não inicializado. Aguarde o startup ou chame /admin/content/rebuild."}

    row = state.id_to_row.get(movie_id)
    if row is None:
        return {"error": f"Filme {movie_id} não encontrado no catálogo."}

    sims  = cosine_similarity(state.matrix[row], state.matrix).ravel() * state.confidence
    order = np.argsort(sims)[::-1]

    results: list[tuple[int, float]] = []
    for r in order:
        mid = state.movie_ids[r]
        if mid == movie_id:
            continue
        results.append((mid, float(sims[r])))
        if len(results) >= top_n:
            break

    return {
        "movieId": movie_id,
        "tags_ativas": state.tags_ativas,
        "similar": [
            {"movieId": mid, "title": state.titles.get(mid), "score": round(s, 4)}
            for mid, s in results
        ],
    }