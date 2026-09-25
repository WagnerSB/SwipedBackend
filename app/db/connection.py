"""
Conexão com MongoDB via Motor (driver async).

Coleções:
    users   - {_id, username, email}
    movies  - {_id, title, genres, tmdb_id}
    ratings - {_id, userId, movieId, rating, timestamp}
               índice único em (userId, movieId)
    tags    - {_id, userId, movieId, tag, timestamp}
               índice em movieId (usado pela agregação do content-based)

O cliente Motor é criado uma única vez (singleton) e compartilhado
por toda a aplicação. Não há pool de sessões como no SQLAlchemy -
o Motor gerencia conexões internamente.
"""

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.config import settings

_client: AsyncIOMotorClient | None = None


def get_client() -> AsyncIOMotorClient:
    if _client is None:
        raise RuntimeError("MongoDB não inicializado. Chame init_db() no startup.")
    return _client


def get_db() -> AsyncIOMotorDatabase:
    return get_client()[settings.mongodb_db]


async def init_db() -> None:
    global _client
    _client = AsyncIOMotorClient(settings.mongodb_url)
    db = _client[settings.mongodb_db]

    # ── users ──────────────────────────────────────────────────────────────
    # email único para login, username único para exibição
    await db.users.create_index("email",    unique=True, name="uq_users_email")
    await db.users.create_index("username", unique=True, name="uq_users_username")

    # ── ratings ────────────────────────────────────────────────────────────
    await db.ratings.create_index(
        [("userId", 1), ("movieId", 1)],
        unique=True,
        name="uq_user_movie",
    )
    await db.ratings.create_index("userId",  name="ix_ratings_userId")
    await db.ratings.create_index("movieId", name="ix_ratings_movieId")

    # ── history ────────────────────────────────────────────────────────────
    # Um documento por (userId, movieId) - upsert ao interagir
    await db.history.create_index(
        [("userId", 1), ("movieId", 1)],
        unique=True,
        name="uq_history_user_movie",
    )
    await db.history.create_index("userId", name="ix_history_userId")
    # índice por ação para facilitar contagem por tipo
    await db.history.create_index(
        [("userId", 1), ("action", 1)],
        name="ix_history_userId_action",
    )

    # ── movies ─────────────────────────────────────────────────────────────
    await db.movies.create_index("tmdb_id", sparse=True, name="ix_movies_tmdb_id")

    # ── tags ───────────────────────────────────────────────────────────────
    # usada pela agregação $group em app/recommender/content.py
    await db.tags.create_index("movieId", name="ix_tags_movieId")

    # ── password_resets ────────────────────────────────────────────────────
    await db.password_resets.create_index("userId", name="ix_password_resets_userId")
    # TTL: o Mongo apaga sozinho o documento assim que expiresAt passa
    # não deixa código de recuperação acumulando no banco pra sempre
    await db.password_resets.create_index(
        "expiresAt", expireAfterSeconds=0, name="ttl_password_resets_expiresAt"
    )

    print(f"[db] Conectado: {settings.mongodb_url}/{settings.mongodb_db}", flush=True)


async def close_db() -> None:
    global _client
    if _client:
        _client.close()
        _client = None
