# Backend — Recomendação de Filmes

Documentação completa da API: FastAPI + MongoDB (Motor, async), autenticação JWT, histórico de swipe, e os 4 motores de recomendação (colaborativo, conteúdo, popularidade, híbrido).

---

## 1. Visão geral

```
Cliente (app mobile / Swagger)
        │
        ▼
   FastAPI (app/main.py)
        │
   ┌────┴────────────────────────────┐
   │                                  │
Auth (JWT)                    Motores de recomendação
   │                          (em memória, RAM do processo)
   ▼                                  │
MongoDB  ◄────────────────────────────┘
(users, ratings, tags, history, movies)
```

Os motores de recomendação **não consultam o Mongo a cada requisição** (exceto o híbrido, que busca os ratings do usuário sob demanda) — eles carregam o catálogo/índice inteiro pra memória no `startup()` da API e ficam servidos daí. Por isso, sempre que os dados mudam em volume relevante (importação de filmes/tags/ratings novos), é preciso chamar o `/admin/*/rebuild` correspondente (ou reiniciar a API) pra os motores enxergarem os dados novos.

### Stack
- **FastAPI** — framework HTTP
- **Motor** — driver MongoDB assíncrono
- **Pydantic / pydantic-settings** — validação de schema e configuração via `.env`
- **python-jose** — JWT
- **bcrypt** — hash de senha
- **scikit-learn / scipy / numpy** — TF-IDF, similaridade de cosseno, matrizes esparsas (motores de conteúdo e colaborativo)
- **pandas** — só nos scripts de importação (`scripts/`), não na API em si

### Como rodar
```bash
pip install -r app/requirements.txt
# configurar .env (ou usar os defaults) — ver seção Configuração
uvicorn app.main:app --reload
```
Swagger interativo sobe em `http://localhost:8000/docs`.

---

## 2. Estrutura de pastas

```
app/
├── main.py                 # cria o FastAPI, registra rotas, startup/shutdown
├── config.py                # Settings (env vars + defaults)
├── auth/
│   ├── security.py          # hash de senha (bcrypt) + JWT (jose)
│   └── dependencies.py      # get_current_user (valida Bearer token)
├── db/
│   ├── connection.py        # cliente Motor, criação de índices
│   └── models.py            # factories de documentos (schema de referência)
├── api/
│   ├── auth.py               # /auth/*
│   ├── ratings.py            # /ratings/*
│   ├── tags.py                # /tags/*
│   ├── history.py            # /history/*
│   ├── recommendations.py    # /recommendations/* (os 4 motores)
│   └── admin.py               # /admin/*
└── recommender/
    ├── engine.py              # motor colaborativo
    ├── content.py             # motor de conteúdo (TF-IDF)
    ├── popularity.py          # motor de popularidade (bayesian average)
    ├── hybrid.py               # motor híbrido (combina os 3 acima)
    ├── index.py                # estrutura de vizinhos do colaborativo
    └── delta.py                 # buffer de ratings novos (colaborativo)

scripts/
├── import_movies.py          # bulk-import de movies.csv → coleção movies
└── import_tags.py             # bulk-import de tags.csv → coleção tags

src/                            # protótipos offline (CSV), não usados pela API em runtime
```

---

## 3. Configuração (`app/config.py`)

Lidas de variáveis de ambiente / `.env` (nomes em maiúsculo, ex. `MONGODB_URL`), com esses defaults:

| Variável | Default | O que controla |
|---|---|---|
| `MONGODB_URL` | `mongodb://localhost:27017` | Conexão Mongo |
| `MONGODB_DB` | `recsys` | Nome do banco |
| `REC_METHOD` | `cosine` | Métrica de similaridade do colaborativo (`cosine` ou `pearson`) |
| `REC_K_NEIGHBORS` | `20` | Nº de vizinhos padrão do colaborativo |
| `REC_TOP_N` | `10` | Nº de recomendações padrão (todos os motores) |
| `CONTENT_GENRE_WEIGHT` | `0.6` | Peso do bloco de gênero no vetor TF-IDF |
| `CONTENT_TAG_WEIGHT` | `0.15` | Peso do bloco de tags (sinopse pega o restante: `1 - genre - tag`) |
| `CONTENT_MIN_TERMS` | `5` | Nº de termos TF-IDF não-zero pra confiança 100% na similaridade (shrinkage — ver §6.2) |
| `POPULARITY_MIN_COUNT_QUANTILE` | `0.90` | Percentil de nº de votos usado como `m` na média bayesiana |
| `HYBRID_ALPHA` | `0.5` no repositório — **⚠️ configurado como `0.8` no ambiente atual** (via `.env`, provavelmente) | Peso do colaborativo no híbrido. `1.0` = só colaborativo, `0.0` = só conteúdo |
| `JWT_SECRET` | `troque_por_um_valor_secreto_longo` | **Trocar em produção** — usado pra assinar os tokens |
| `JWT_EXPIRE_MINUTES` | `10080` (7 dias) | Validade do token |

> O `HYBRID_ALPHA=0.8` do ambiente atual pesa fortemente pro colaborativo (80%) — só 20% do ranking final vem do conteúdo. Isso é sobrescrevível por requisição via `?alpha=` sem precisar mudar a config.

---

## 4. Modelo de dados (MongoDB)

| Coleção | Documento | Índices |
|---|---|---|
| `users` | `{_id: ObjectId, firstName, lastName, username, email, password (bcrypt hash), createdAt}` | únicos em `email` e `username` |
| `movies` | `{_id: int (= movieId), title, genres ("Ação\|Comédia"), overview, tmdb_id}` | sparse em `tmdb_id` |
| `ratings` | `{_id, userId, movieId, rating (1\|2\|4\|5), timestamp}` | único em `(userId, movieId)`; simples em `userId`, `movieId` |
| `tags` | `{_id, userId, movieId, tag, timestamp}` | simples em `movieId` (usado pela agregação do motor de conteúdo) |
| `history` | `{_id, userId, movieId, action, rating (derivado), createdAt, updatedAt}` | único em `(userId, movieId)`; `userId`; `(userId, action)` |

**`_id` de `movies` é o próprio `movieId`** (não um ObjectId) — permite lookup direto sem índice extra, e é o mesmo valor usado como `movieId` em `ratings`/`tags`/`history`.

### Ratings derivados de swipe (não inseridos manualmente)
| Ação (`history.action`) | Rating derivado |
|---|---|
| `liked` | 5.0 |
| `saved` | 4.0 |
| `not_interested` | 2.0 |
| `disliked` | 1.0 |

`POST /history` grava em `history` **e** sincroniza automaticamente em `ratings` — os motores de recomendação leem de `ratings`, não de `history`.

---

## 5. Autenticação

JWT via header `Authorization: Bearer <token>`. Token contém `sub` = `userId` (ObjectId como string) e expira em `JWT_EXPIRE_MINUTES`.

Fluxo: `POST /auth/signup` ou `POST /auth/signin` → recebe `token` → usa em todas as rotas marcadas 🔒 abaixo.

Senha: bcrypt, truncada em 72 bytes (limite do algoritmo). Trocar senha exige `oldPassword` + `newPassword` em `PUT /auth/me`.

---

## 6. Rotas

🔒 = precisa de `Authorization: Bearer <token>`. Sem cadeado = pública.

### 6.1 Auth (`/auth`)

| Método/rota | Body | Resposta | Descrição |
|---|---|---|---|
| `POST /auth/signup` | `{firstName, lastName, username, email, password}` | `201` + `{token, tokenType, userId, username, firstName, lastName, email}` | Cria conta e já retorna token logado. `username`: só letras/números/`_`. `password`: mín. 6 chars, ao menos 1 número. `409` se email/username já existem. |
| `POST /auth/signin` | `{email, password}` | `200` + mesmo shape do signup | Login. `401` genérico (não revela se o email existe) em credenciais inválidas. |
| `GET /auth/me` | — | `{id, firstName, lastName, username, email, createdAt}` | Dados do usuário autenticado. |
| `PUT /auth/me` | `{firstName?, lastName?, email?, oldPassword?, newPassword?}` | Mesmo shape do `GET /me` | Atualiza campos informados. Pra trocar senha, os dois campos de senha são obrigatórios juntos. `400` se nenhum campo enviado, `401` se `oldPassword` errado, `409` se novo email já em uso. |

### 6.2 Ratings (`/ratings`)

| Método/rota | Body/Query | Descrição |
|---|---|---|
| `POST /ratings/batch` | `{ratings: [{userId, movieId, rating}], ...}` (até 1000) | Importação em lote (migração/seed) — **sem auth**. Upsert por `(userId, movieId)`. `rating` só aceita `{1.0, 2.0, 4.0, 5.0}`. Também alimenta o `delta` do motor colaborativo pra recomendações imediatas. |
| `GET /ratings/me?skip=&limit=` | — | Ratings do usuário autenticado, paginado (`limit` default 50). |

### 6.3 Tags (`/tags`)

| Método/rota | Body | Descrição |
|---|---|---|
| `POST /tags/batch` | `{tags: [{userId, movieId, tag}], ...}` (até 2000) | Importação em lote — **sem auth**. **Não é upsert**: mesma tag repetida ou (userId, movieId) repetido é permitido de propósito (sinal pro TF-IDF). Alimenta o motor de conteúdo — chame `POST /admin/content/rebuild` depois. |

### 6.4 History / swipe (`/history`)

| Método/rota | Body/Query | Descrição |
|---|---|---|
| `POST /history` | `{movieId, action}` (`action` ∈ liked/saved/not_interested/disliked) | Registra/atualiza o swipe (upsert por usuário+filme). Deriva o rating automaticamente e sincroniza em `ratings` + no delta do colaborativo. `422` se ação inválida. |
| `GET /history?action=&skip=&limit=` | — | Histórico do usuário, filtro opcional por ação. |
| `GET /history/stats` | — | `{total, liked, saved, not_interested, disliked, avgRating}`. |
| `DELETE /history/{movie_id}` | — | Remove o swipe daquele filme. `404` se não existir. |

### 6.5 Recomendações (`/recommendations`) — os 4 motores

| Método/rota | Query | Descrição |
|---|---|---|
| `GET /recommendations/collaborative/users/{userId}` | `k` (1-200), `top_n` (1-100) | **Colaborativo**: vizinhos por similaridade de rating. `503` se índice não pronto, `404` se usuário sem avaliações. |
| `GET /recommendations/content/users/{userId}` | `top_n` (1-100) | **Conteúdo**: perfil do usuário (filmes bem avaliados) vs. catálogo TF-IDF (gênero+tags+sinopse), cosseno. Retorna `tags_ativas` (bool). |
| `GET /recommendations/content/movies/{movieId}/similar` | `top_n` (1-100, default 10) | **Conteúdo item-a-item**: "parecidos com X", não depende de usuário. |
| `GET /recommendations/popular` | `top_n` (1-100, default 10) | **Popularidade**: ranking global (média bayesiana), sem personalização. |
| `GET /recommendations/popular/users/{userId}` | `top_n` | Mesmo ranking, tirando o que o usuário já avaliou. |
| `GET /recommendations/hybrid/users/{userId}` | `k`, `top_n`, `alpha` (0.0-1.0) | **Híbrido**: `alpha·colaborativo_norm + (1-alpha)·conteúdo_norm`. Sem `alpha` na query, usa `HYBRID_ALPHA` (0.8 no ambiente atual). Cai em popularidade em cold-start (campo `source` na resposta indica qual caminho foi usado: `hybrid` \| `popularity_cold_start` \| `popularity_no_candidates`). |

Todos retornam `503` se o motor correspondente ainda não foi carregado (startup em andamento ou sem dados).

### 6.6 Admin (`/admin`) — **sem autenticação hoje**

| Método/rota | Descrição |
|---|---|
| `POST /admin/rebuild` | Reconstrói o índice colaborativo (lê todos os `ratings`). |
| `POST /admin/content/rebuild` | Reconstrói o catálogo de conteúdo (lê `movies` + `tags`). Rodar após importar filmes/tags novos. |
| `POST /admin/popularity/rebuild` | Reconstrói o ranking de popularidade (lê `ratings` + `movies`). |
| `POST /admin/merge` | Incorpora o *delta* (ratings novos desde o último rebuild) ao Mongo e reconstrói o colaborativo. |
| `GET /admin/status` | Estado de todos os motores: `index_ready`, `base_users`, `delta_entries`, `method`, `content_ready`, `content_movies`, `content_tags_ativas`, `popularity_ready`, `popularity_movies`. |

> ⚠️ Ver §8 (Pendências) — essas rotas hoje não exigem token, qualquer um pode forçar um rebuild.

### 6.7 Health

| Rota | Descrição |
|---|---|
| `GET /health` | `{status, index_ready, content_ready, popularity_ready}` — ping simples de infra. |

---

## 7. Os motores de recomendação, em detalhe

### 7.1 Colaborativo (`engine.py`)
Recomendação por **vizinhos** — usuários com histórico de rating parecido. Mantém em memória:
- `base_matrix`: `{userId: {movieId: rating}}` carregado do Mongo no startup
- `delta`: buffer de ratings novos desde o último `/admin/rebuild` (arquivo em disco, `.rec_cache/delta.jsonl`) — permite recomendações "frescas" sem reconstruir o índice inteiro a cada rating novo
- Índice de vizinhos (`index.py`) com cache em disco (`.rec_cache/*.json`/`*.npz`), reaproveitado entre reinícios da API

`POST /admin/merge` incorpora o delta ao Mongo e reconstrói; `/admin/rebuild` reconstrói do zero.

### 7.2 Conteúdo (`content.py`)
TF-IDF em 3 blocos independentes, cada um normalizado (L2) e pesado antes de concatenar:
- **Gênero** (peso `content_genre_weight`, default 0.6)
- **Tags de usuário** agregadas por filme via `$group` no Mongo (peso `content_tag_weight`, default 0.15) — só entra se a coleção `tags` tiver dados
- **Sinopse** (peso = restante: `1 - genre_weight - tag_weight`)

Perfil do usuário = soma ponderada dos vetores dos filmes com rating ≥ `LIKE_THRESHOLD` (3.0), ponderada por `rating - 2`. Recomendação = cosseno entre o perfil e o catálogo.

**Shrinkage de confiança**: filme com pouco metadado (ex.: 1 gênero só, sem sinopse/tags) vira, após a normalização L2, um vetor "puro" em pouquíssimos eixos — o que produz cosseno espuriamente alto com qualquer outro filme igualmente pobre no mesmo eixo, mesmo sem relação real de conteúdo. Corrigido multiplicando toda similaridade por `confidence = min(1, nº_termos_não_zero / CONTENT_MIN_TERMS)` — filme com menos de `CONTENT_MIN_TERMS` termos tem o score proporcionalmente descontado.

### 7.3 Popularidade (`popularity.py`)
Ranking global via **média bayesiana** (mesma fórmula do "weighted rating" do IMDB):
```
score = (v / (v+m))·R + (m / (v+m))·C
v = nº de votos do filme     R = média de nota do filme
m = percentil POPULARITY_MIN_COUNT_QUANTILE do nº de votos (default 90º percentil)
C = média de nota de todo o catálogo
```
Evita que um filme com poucas notas altas fique acima de um filme com milhares de notas boas. Não personaliza o score — só filtra o que o usuário já viu.

### 7.4 Híbrido (`hybrid.py`)
Não tem estado próprio — combina os três acima em tempo de requisição:
1. Busca os ratings do usuário direto no Mongo → se vazio, **cold-start**: cai em `/recommendations/popular` puro (`source: "popularity_cold_start"`)
2. Pega `cf_scores` (colaborativo, todos os candidatos, não só top-N) e `profile_scores` (conteúdo, idem)
3. Normaliza os dois (min-max, escalas diferentes: rating previsto ~1-5 vs. cosseno ~0-1)
4. Se não houver candidato nenhum (sem vizinhos e sem perfil de conteúdo) → popularidade excluindo já vistos (`source: "popularity_no_candidates"`)
5. Senão: `score = alpha·cf_norm + (1-alpha)·cb_norm`, ordena, corta em `top_n` (`source: "hybrid"`)

Resposta traz `cf_score`/`cb_score` por item — dá pra ver o quanto cada motor contribuiu pra cada recomendação.

---

## 8. Scripts de importação (`scripts/`)

Standalone — não dependem do resto do projeto (não importam `app/`), rodam de qualquer pasta com `pandas`, `motor`, `pymongo` instalados.

| Script | Uso | O que faz |
|---|---|---|
| `import_movies.py` | `python import_movies.py --csv movies.csv [--dry-run] [--mongodb-url ...] [--mongodb-db ...]` | Upsert por `_id` (idempotente) na coleção `movies`. Converte `genres` do JSON do TMDB pra `"Gênero1\|Gênero2"`. |
| `import_tags.py` | `python import_tags.py --csv tags.csv [--dry-run] [...]` | `insert_many` em lotes (default 20.000) na coleção `tags`. **Não é upsert** — reimportar o mesmo CSV duplica linhas. |

Depois de rodar qualquer um dos dois: `POST /admin/content/rebuild` (e `/admin/popularity/rebuild` se mexeu em `movies`) pros motores pegarem os dados novos.

---

## 9. Fluxo ponta a ponta (ambiente novo)

1. `python scripts/import_movies.py --csv movies.csv` → popula `movies`
2. `python scripts/import_tags.py --csv tags.csv` → popula `tags`
3. `POST /ratings/batch` (ou os ratings vêm organicamente via `POST /history`) → popula `ratings`
4. Subir a API (`uvicorn app.main:app`) — `engine`, `content` e `popularity` carregam sozinhos no startup
5. `POST /auth/signup` → pegar token
6. Testar os 4 motores:
   - `GET /recommendations/collaborative/users/{id}`
   - `GET /recommendations/content/users/{id}`
   - `GET /recommendations/popular`
   - `GET /recommendations/hybrid/users/{id}`
7. Conferir `GET /admin/status` pra ver se todos os motores estão `ready` e com `content_tags_ativas: true`

---

## 10. Pendências conhecidas (não implementadas ainda)

- **`/admin/*` e `/recommendations/*` não exigem autenticação.** Qualquer um pode forçar rebuilds repetidos (custo de CPU/memória) ou ler recomendações de qualquer `userId`. Recomendado: exigir token nas rotas de admin no mínimo.
- **Sem testes automatizados.** Nenhum teste unitário/integração cobre os motores ou as rotas.
- **Avaliação numérica dos 4 motores** (RMSE/MAE, precision@k, coverage) ainda não rodou contra os dados reais do MongoDB — só existe no pipeline offline (`app.zip`/`evaluate.py`, baseado em CSV).