# Rotas da API - Recomendação de Filmes

Referência rápida de todas as rotas registradas no backend hoje. 🔒 = precisa de token JWT (`Authorization: Bearer <token>`, via `/auth/signin`). Sem cadeado = pública.

---

## Auth (`/auth`)

| Rota | O que faz |
|---|---|
| `POST /auth/signup` | Cria conta (username, email, senha). Retorna token + dados do usuário. |
| `POST /auth/signin` | Login com email + senha. Retorna token JWT. |
| `GET /auth/me` | Dados do usuário autenticado. |
| `PUT /auth/me` | Atualiza nome/sobrenome/email/senha do usuário autenticado. |

---

## Ratings (`/ratings`)

| Rota | O que faz |
|---|---|
| `POST /ratings/batch` | Importação em massa de ratings (uso administrativo/migração - sem auth, upsert por `userId+movieId`). |
| `GET /ratings/me` | Lista os ratings do usuário autenticado. |

## Tags (`/tags`)

| Rota | O que faz |
|---|---|
| `POST /tags/batch` | Importação em massa de tags (`tags.csv`) - até 2.000 por chamada, sem auth (migração). Alimenta o motor de conteúdo. Depois de importar, rode `POST /admin/content/rebuild`. |

## History (`/history`) - registra os swipes (like/dislike/skip/save)

| Rota | O que faz |
|---|---|
| `POST /history` | Registra um swipe (like/dislike/skip/save) num filme; sincroniza com `ratings` automaticamente. |
| `GET /history` | Lista o histórico de swipes do usuário. |
| `GET /history/stats` | Estatísticas do histórico (contagem por tipo de ação etc.). |
| `DELETE /history/{movie_id}` | Remove o swipe de um filme do histórico. |

---

## Recomendações (`/recommendations`) - os 3 motores

### Colaborativo (baseado em usuários parecidos)
| Rota | O que faz |
|---|---|
| `GET /recommendations/users/{userId}?k=&top_n=` | Recomenda com base em vizinhos (usuários com gosto parecido). `k` = nº de vizinhos considerados, `top_n` = quantos filmes retornar. Retorna `neighbors` usados no cálculo. |

### Conteúdo (gênero + tags + sinopse, TF-IDF)
| Rota | O que faz |
|---|---|
| `GET /recommendations/content/users/{userId}?top_n=` | Perfil do usuário (a partir dos filmes bem avaliados) vs. catálogo, por similaridade de cosseno. Não depende de outros usuários. |
| `GET /recommendations/content/movies/{movieId}/similar?top_n=` | "Filmes parecidos com X" - item-a-item, sem precisar de usuário. |

### Popularidade (média bayesiana - cold-start)
| Rota | O que faz |
|---|---|
| `GET /recommendations/popular?top_n=` | Ranking geral, não-personalizado, ponderando nota média pelo volume de votos. |
| `GET /recommendations/popular/users/{userId}?top_n=` | Mesmo ranking, só tirando o que esse usuário já avaliou - bom fallback pra usuário novo. |

### Híbrido
> ⚠️ **Ainda não tem rota.** O que existe até agora são só as peças de apoio (`engine.cf_scores`, `engine.user_ratings`, `content.profile_scores`) - faltam o módulo `hybrid.py`, a rota `GET /recommendations/hybrid/users/{userId}` e a fiação em `main.py`/`admin.py`. Combina colaborativo + conteúdo por `alpha`, caindo em popularidade no cold-start.

---

## Admin (`/admin`)

| Rota | O que faz |
|---|---|
| `POST /admin/rebuild` | Reconstrói o índice colaborativo lendo todos os ratings do Mongo. |
| `POST /admin/content/rebuild` | Reconstrói o catálogo de conteúdo (gênero+tags+sinopse) lendo `movies`/`tags`. Rode depois de importar filmes/tags novos. |
| `POST /admin/popularity/rebuild` | Reconstrói o ranking de popularidade lendo `ratings`/`movies`. |
| `POST /admin/merge` | Incorpora o delta (ratings novos desde o último rebuild) ao Mongo e reconstrói o índice colaborativo. |
| `GET /admin/status` | Estado de cada motor: pronto ou não, nº de usuários/filmes carregados, se há tags ativas, entradas no delta. |

## Health

| Rota | O que faz |
|---|---|
| `GET /health` | Ping simples - se cada motor (colaborativo/conteúdo/popularidade) está pronto (`index_ready`, `content_ready`, `popularity_ready`). |

---

## Scripts (fora da API, linha de comando)

| Script | O que faz |
|---|---|
| `scripts/import_movies.py` | Importa `movies.csv` pra coleção `movies` do Mongo (upsert por `_id`). Roda standalone, fora do projeto também - ver `--csv`, `--mongodb-url`, `--mongodb-db`, `--dry-run`. |

---

## Fluxo típico ponta a ponta

1. `python scripts/import_movies.py --csv movies.csv` → popula `movies`
2. `POST /ratings/batch` e `POST /tags/batch` → popula `ratings`/`tags`
3. `POST /admin/rebuild`, `POST /admin/content/rebuild`, `POST /admin/popularity/rebuild` (ou reiniciar a API, que já roda os três no startup)
4. `POST /auth/signup` → pegar token
5. Testar os 3 motores: `/recommendations/users/{id}`, `/recommendations/content/users/{id}`, `/recommendations/popular`
