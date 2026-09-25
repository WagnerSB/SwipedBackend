"""
Dependencies de autorização administrativa/de posse.

Duas dependencies, pensadas pra não exigir um sistema de roles no
schema de `users` (nenhum campo isAdmin, nada no Mongo — só uma chave
fixa comparada em memória):

- require_admin_key: para rotas puramente administrativas
  (/admin/*, POST /ratings/batch, POST /tags/batch) — exige o header
  X-Admin-Key batendo com settings.admin_api_key. Sem JWT nenhum
  envolvido, é uma chave de operação, não de usuário.

- require_self_or_admin: para /recommendations/*/users/{userId} — deixa
  passar se (a) a X-Admin-Key foi enviada (permite inspecionar qualquer
  userId, inclusive os numéricos importados do MovieLens, que nunca têm
  conta/token de verdade), ou (b) o token JWT do usuário autenticado
  corresponde exatamente ao userId do path. Sem nenhum dos dois: 401/403.
"""

from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.auth.security import decode_access_token
from app.config import settings

# auto_error=False: não barra a requisição por falta de token aqui — quem
# decide se falta autenticação (token OU admin key) é a dependency abaixo.
_bearer_optional = HTTPBearer(auto_error=False)


def _admin_key_ok(x_admin_key: str | None) -> bool:
    return bool(settings.admin_api_key) and x_admin_key == settings.admin_api_key


def require_admin_key(
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
) -> None:
    """Bloqueia a rota inteira pra quem não mandar a X-Admin-Key correta."""
    if not _admin_key_ok(x_admin_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="X-Admin-Key ausente ou inválida.",
        )


def require_self_or_admin(
    userId: str,
    x_admin_key: str | None = Header(default=None, alias="X-Admin-Key"),
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_optional),
) -> None:
    """
    Deixa passar se:
      - a X-Admin-Key bater (admin pode consultar qualquer userId), ou
      - o token JWT enviado pertence exatamente a esse userId do path.
    `userId` aqui é resolvido automaticamente pelo FastAPI a partir do
    path da própria rota que usa esta dependency (mesmo nome de parâmetro).
    """
    if _admin_key_ok(x_admin_key):
        return

    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Autenticação necessária (token ou X-Admin-Key).",
            headers={"WWW-Authenticate": "Bearer"},
        )

    token_user_id = decode_access_token(credentials.credentials)
    if not token_user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token inválido ou expirado.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    if token_user_id != userId:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Você só pode ver recomendações da sua própria conta.",
        )
