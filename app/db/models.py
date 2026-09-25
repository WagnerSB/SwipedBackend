"""
Helpers para construir documentos MongoDB.

MongoDB é schemaless, mas definimos funções de fábrica para garantir
consistência na estrutura dos documentos inseridos.

Coleção ratings:
    {
        "_id":       ObjectId (automático),
        "userId":    str | int,   # ObjectId string para usuários novos, int para importados
        "movieId":   int,
        "rating":    float,       # 1.0 | 2.0 | 4.0 | 5.0  (derivado da ação de swipe)
        "timestamp": int (unix)
    }

Coleção history:
    {
        "_id":       ObjectId (automático),
        "userId":    str,    # ObjectId do usuário
        "movieId":   int,
        "action":    str,    # "liked" | "saved" | "not_interested" | "disliked"
        "rating":    float,  # derivado automaticamente da ação
        "createdAt": int,
        "updatedAt": int
    }

    Mapeamento ação → rating:
        liked           → 5.0   (já assistiu e gostou)
        saved           → 4.0   (nunca assistiu, salvou para depois)
        not_interested  → 2.0   (nunca assistiu, não quer ver)
        disliked        → 1.0   (já assistiu e não gostou)

Coleção movies:
    {
        "_id":     int  (= id do filme, usado como lookup direto),
        "title":   str,
        "genres":  str,
        "tmdb_id": int | None
    }

Coleção tags:
    {
        "_id":       ObjectId (automático),
        "userId":    int,
        "movieId":   int,
        "tag":       str,
        "timestamp": int (unix)
    }
    Consumida por app/recommender/content.py (motor content-based),
    agregada por movieId - não há índice único, um filme pode ter
    várias tags de vários usuários.

Coleção users:
    {
        "_id":       ObjectId (automático para novos usuários),
        "firstName": str,
        "lastName":  str,
        "username":  str,
        "email":     str,
        "password":  str  (bcrypt hash),
        "createdAt": int
    }

Nota: usar int como _id em movies permite fazer lookups por ID
sem precisar de índice extra - o _id já é indexado pelo MongoDB.
"""

import time

# Mapeamento canônico - espelha app/api/history.py
ACTION_RATING: dict[str, float] = {
    "liked":          5.0,
    "saved":          4.0,
    "not_interested": 2.0,
    "disliked":       1.0,
}


def rating_doc(userId: int, movieId: int, rating: float, timestamp: int | None = None) -> dict:
    return {
        "userId":    userId,
        "movieId":   movieId,
        "rating":    rating,
        "timestamp": timestamp or int(time.time()),
    }


def history_doc(
    userId: str,
    movieId: int,
    action: str,
    timestamp: int | None = None,
) -> dict:
    """
    Cria um documento de histórico a partir de uma ação de swipe.
    O rating é derivado automaticamente da ação.
    """
    if action not in ACTION_RATING:
        raise ValueError(f"Ação inválida: {action}. Use: {', '.join(ACTION_RATING)}")
    ts = timestamp or int(time.time())
    return {
        "userId":    userId,
        "movieId":   movieId,
        "action":    action,
        "rating":    ACTION_RATING[action],
        "createdAt": ts,
        "updatedAt": ts,
    }


def movie_doc(id: int, title: str, genres: str = "", tmdb_id: int | None = None) -> dict:
    return {
        "_id":     id,
        "title":   title,
        "genres":  genres,
        "tmdb_id": tmdb_id,
    }


def user_doc(id: int, username: str, email: str | None = None) -> dict:
    return {
        "_id":      id,
        "username": username,
        "email":    email,
    }
