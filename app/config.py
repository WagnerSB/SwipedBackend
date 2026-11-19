from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    mongodb_url: str = "mongodb://localhost:27017"
    mongodb_db:  str = "recsys"

    cache_dir:        str = ".rec_cache"
    delta_path:       str = ".rec_cache/delta.jsonl"
    rec_method:       str = "cosine"
    rec_k_neighbors:  int = 20
    rec_top_n:        int = 10
    delta_max_size:   int = 500_000

    # motor content-based - pesos do vetor TF-IDF (gênero + tags + sinopse).
    # overview_weight é sempre o restante: 1 - content_genre_weight - content_tag_weight
    content_genre_weight: float = 0.1
    content_tag_weight:   float = 0.8
    content_min_terms: int = 3

    # motor de popularidade - percentil de nº de votos usado como "m" na
    # média bayesiana (quanto maior, mais voto é exigido pra confiar na média)
    popularity_min_count_quantile: float = 0.90

    # motor híbrido - peso do colaborativo na combinação linear com conteúdo.
    # 1.0 = só colaborativo, 0.0 = só conteúdo. Pode ser sobrescrito por
    # requisição via ?alpha= na rota.
    hybrid_alpha: float = 0.9

    jwt_secret:         str = "valor_secreto_longo"
    jwt_algorithm:      str = "HS256"
    jwt_expire_minutes: int = 10080   # 7 dias

    # chave fixa pra rotas administrativas (/admin/*, importação em lote) e
    # pra consultar recomendação de qualquer userId via /recommendations/*
    # (ver app/auth/admin.py). Trocar em produção — vai no header X-Admin-Key.
    admin_api_key: str = "troque_por_uma_chave_de_admin_longa"

    # CORS — origens de navegador autorizadas a chamar a API. Só importa no
    # build web: no app nativo (iOS/Android) e no Expo Go não existe CORS, por
    # isso localhost sempre funcionou e o bloqueio só apareceu quando o site
    # passou a rodar em outro domínio (Vercel). Lista separada por vírgula, com
    # scheme e sem barra no final — a comparação é literal.
    cors_origins: str = (
        "http://localhost:8081,"           # Expo web (dev)
        "http://localhost:19006,"          # Expo web (SDKs antigos)
        "https://swiped-ashen.vercel.app"  # produção
    )
    # Cada deploy de preview da Vercel ganha uma URL nova
    # (swiped-<hash>.vercel.app), impossível de listar uma a uma. Vazio desliga.
    cors_origin_regex: str = r"https://swiped-[a-z0-9-]+\.vercel\.app"

    # SMTP para o fluxo de "esqueci minha senha" (app/auth/email.py).
    # Gmail: gere uma "senha de app" em myaccount.google.com/apppasswords —
    # a senha normal da conta não funciona aqui.
    smtp_host:     str = "smtp.gmail.com"
    smtp_port:     int = 587
    smtp_user:     str = "seu_email@gmail.com"
    smtp_password: str = "sua_senha_de_app_do_gmail"
    smtp_from:     str = "seu_email@gmail.com"

    # código de recuperação de senha: validade e nº máximo de tentativas
    # erradas antes de invalidar o código (ver POST /auth/reset-password)
    password_reset_expire_minutes: int = 15
    password_reset_max_attempts:   int = 5


settings = Settings()
