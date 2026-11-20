from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    mongodb_url: str = "mongodb://localhost:27017"
    mongodb_db:  str = "recsys"

    cache_dir:        str = ".rec_cache"
    delta_path:       str = ".rec_cache/delta.jsonl"
    rec_method:       str = "cosine"
    # k_neighbors=50 e cf_damping=80: valores escolhidos na varredura
    # k x lambda x alpha (sweep_10k_v2) - P@10 do hibrido foi de ~0.13
    # (k=20, lambda=1) para 0.2007, com k=50/lambda=80/alpha=0.7.
    # cf_damping e o lambda do damping em engine._predict:
    #     previsao = (S sim*r + lambda*mu) / (S|sim| + lambda)
    # lambda=0 = media ponderada antiga; lambda alto encolhe a previsao
    # em direcao a media global (melhora P@10, piora RMSE).
    rec_k_neighbors:  int = 50
    rec_top_n:        int = 10
    cf_damping:       float = 80.0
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
    # 0.7 = melhor alpha para k=50 na varredura (era 0.9)
    hybrid_alpha: float = 0.7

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
