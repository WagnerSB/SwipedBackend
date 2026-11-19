from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import admin, ratings, recommendations, tags
from app.api.auth import router as auth_router
from app.api.history import router as history_router
from app.config import settings
from app.db.connection import close_db, get_db, init_db
from app.recommender import content, engine, movie_info, popularity


@asynccontextmanager
async def lifespan(app: FastAPI):
    await init_db()
    db = get_db()
    await engine.startup(db)
    await content.startup(db)
    await popularity.startup(db)
    await movie_info.startup(db)
    yield
    await close_db()
    print("[shutdown] Encerrado.", flush=True)


app = FastAPI(
    title="Recomendação de Filmes",
    description="API de recomendação híbrida (colaborativa + conteúdo + popularidade) com autenticação JWT e histórico.",
    version="3.3.0",
    lifespan=lifespan,
)

# CORS: sem isso o navegador bloqueia o app web (Vercel) de chamar a API, com
# "No 'Access-Control-Allow-Origin' header" no preflight OPTIONS. No app nativo
# não existe CORS, então o problema só apareceu depois do build web.
# allow_credentials fica False porque a autenticação usa Bearer token no header
# Authorization — não há cookie envolvido.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_origin_regex=settings.cors_origin_regex or None,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=False,
    max_age=600,
)

# Rotas públicas
app.include_router(auth_router)

# Rotas de recomendação (leitura pública — proteja se necessário)
app.include_router(recommendations.router)

# Rotas autenticadas
app.include_router(ratings.router)
app.include_router(tags.router)
app.include_router(history_router)
app.include_router(admin.router)


@app.get("/health", tags=["health"])
async def health():
    return {
        "status":            "ok",
        "index_ready":       engine.state.ready(),
        "content_ready":     content.state.ready(),
        "popularity_ready":  popularity.state.ready(),
        "movie_info_ready":  movie_info.ready(),
    }
