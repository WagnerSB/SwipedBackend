# SwipedBackend

API de recomendação híbrida de filmes do TCC **Swiped**, um aplicativo mobile de recomendação de filmes com interface de deslizar, desenvolvido em Ciência da Computação no IFSul, Câmpus Passo Fundo.

A API expõe autenticação JWT, histórico de swipes e quatro motores de recomendação (colaborativo, baseado em conteúdo, popularidade e híbrido) sobre o dataset MovieLens ml-32m.

> TCC finalizado em 2026, nota 10. Orientadora, Profa. Dra. Carmem Vera Scorsatto (IFSUL, Câmpus Passo Fundo).

Frontend, app React Native/Expo, em [WagnerSB/Swiped](https://github.com/WagnerSB/Swiped)

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white) ![MongoDB](https://img.shields.io/badge/MongoDB-47A248?style=for-the-badge&logo=mongodb&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)

## O modelo híbrido

O motor híbrido (`app/recommender/hybrid.py`) combina, por filme candidato, o score colaborativo e o score de conteúdo, cada um normalizado por min-max antes de somar, porque as escalas são diferentes (nota prevista de cerca de 1 a 5 e similaridade de cosseno de cerca de 0 a 1).

```
score = alpha * colaborativo_norm + (1 - alpha) * conteúdo_norm
```

- `alpha = 1,0` equivale ao colaborativo puro. `alpha = 0,0` equivale ao conteúdo puro.
- Padrão, `HYBRID_ALPHA = 0,7`, sobrescrevível por requisição com `?alpha=`.
- A resposta indica o caminho usado em `source`. Os valores possíveis são `hybrid`, `popularity_cold_start` ou `popularity_no_candidates`.

### Colaborativo (`app/recommender/engine.py`)

- Vizinhos por similaridade, cosseno por padrão (`REC_METHOD=cosine`, ou `pearson`).
- Matriz usuário-filme esparsa, com índice em memória e cache em disco (`.rec_cache`), e um buffer de delta (`.rec_cache/delta.jsonl`) para swipes novos valerem sem rebuild completo.
- Top-K vizinhos com `k = 50` (`REC_K_NEIGHBORS`), predição com média suavizada (damping, `CF_DAMPING = 80`).
- Usuários novos no MongoDB (ObjectId, string) e usuários importados do MovieLens (id numérico) coexistem. O tipo do id é normalizado pela rota.

### Conteúdo (`app/recommender/content.py`)

- TF-IDF em três blocos separados. Gênero com peso 0,1, tags de usuário agregadas por filme com peso 0,8 e sinopse com o restante. Similaridade de cosseno.
- Desconto de confiança para filmes com pouco metadado (`CONTENT_MIN_TERMS = 3`). Filmes com poucos termos não ganham similaridade inflada.
- O perfil do usuário é a soma ponderada dos vetores dos filmes com nota maior ou igual a 3,0 (`LIKE_THRESHOLD`).

### Popularidade (`app/recommender/popularity.py`)

- Média bayesiana, a mesma ideia do "weighted rating" do IMDb. Ela equilibra a nota média do filme com o volume de avaliações. O `m` é o percentil 90 do número de votos (`POPULARITY_MIN_COUNT_QUANTILE = 0,90`).
- É o fallback de cold-start e o aquecimento do app para usuários novos.

### Cold-start

Usuário sem avaliações, ou sem candidatos nos dois motores, cai no ranking de popularidade. Cada swipe vira um rating derivado. `liked` vale 5, `saved` vale 4, `not_interested` vale 2 e `disliked` vale 1. `POST /history` grava o swipe, sincroniza o rating na coleção `ratings` e acrescenta ao delta.

## Dados e limpeza

A base é o MovieLens ml-32m, complementada por metadados de filmes do TMDB (pôster, sinopse, ano, duração e nota média). Antes da avaliação, os dados passaram por limpeza.

- Alguns filmes estavam com o título no lugar errado e outros campos errados. Os registros problemáticos foram removidos e ficaram só os filmes limpos.
- As avaliações órfãs, aquelas cujo filme não consta no catálogo consolidado, também foram removidas.
- O catálogo final tem 85.999 filmes. A base ficou com 31.869.693 avaliações e 200.952 usuários com ao menos 5 avaliações. Esses números são os mesmos da monografia e de `results/README.md`.

Para a avaliação, cada usuário teve 80% do histórico em treino e 20% em teste, com semente fixa 42, o que resultou em 5.301.144 avaliações de teste. Um item foi considerado relevante com nota igual ou superior a 4,0. As listas tiveram 10 recomendações e excluíram os itens já presentes no treino do usuário.


## Estrutura

```
app/
  main.py                  # FastAPI, CORS, lifespan (startup dos motores), /health
  config.py                # Settings (variáveis de ambiente e defaults)
  auth/
    security.py            # hash bcrypt (truncado em 72 bytes) e JWT
    dependencies.py        # get_current_user (Bearer <token>)
    email.py               # envio do código de recuperação por SMTP
  db/
    connection.py          # cliente Motor, criação de índices
    models.py              # factories de documentos (schema de referência)
  api/
    auth.py                # /auth/*
    ratings.py             # /ratings/*
    tags.py                # /tags/*
    history.py             # /history/*
    recommendations.py     # /recommendations/* (os 4 motores)
  recommender/
    engine.py              # motor colaborativo
    content.py             # motor de conteúdo (TF-IDF)
    popularity.py          # motor de popularidade (média bayesiana)
    hybrid.py              # motor híbrido
    index.py               # índice de vizinhos do colaborativo
    delta.py               # buffer de ratings novos
    movie_info.py          # cache de exibição (pôster, ano, gênero, nota, sinopse)
  evaluate_models.py       # avaliação final na base completa
  evaluate_models_alpha.py # curva de alpha
  evaluate_lambda_k_sweep.py # varredura de k, lambda e alpha
scripts/
  cleanup_orphans.py       # limpeza de órfãos
  plot_results.py          # figuras dos resultados
results/
  final/                   # execução final (fonte das tabelas do TCC)
  calibracao/              # varreduras de hiperparâmetros
  amostra_20k/             # avaliação de referência em 20.000 usuários
  figura/                  # figuras em PNG, 300 dpi
  anteriores/              # execuções antigas, não usar como resultado do TCC
  logs/                    # logs das varreduras
```

## Pré-requisitos

- Python 3. A versão exata não está fixada no repositório
- MongoDB rodando localmente (padrão `mongodb://localhost:27017`)
- Dataset MovieLens ml-32m para popular as coleções `movies`, `ratings` e `tags`. Os arquivos CSV não estão no repositório.

## Configuração

Copie `.env.example` para `.env` e preencha os valores.

```bash
cp .env.example .env
```

| Variável | Padrão | O que controla |
|---|---|---|
| `MONGODB_URL` | `mongodb://localhost:27017` | Conexão MongoDB |
| `MONGODB_DB` | `recsys` | Nome do banco |
| `CACHE_DIR` | `.rec_cache` | Cache do índice colaborativo |
| `DELTA_PATH` | `.rec_cache/delta.jsonl` | Buffer de ratings novos |
| `REC_METHOD` | `cosine` | `cosine` ou `pearson` |
| `REC_K_NEIGHBORS` | `50` | Vizinhos do colaborativo |
| `REC_TOP_N` | `10` | Recomendações por resposta |
| `CF_DAMPING` | `80` | Amortecimento da predição |
| `HYBRID_ALPHA` | `0,7` | Peso do colaborativo no híbrido |
| `DELTA_MAX_SIZE` | `500000` | Tamanho máximo do delta |
| `JWT_SECRET` | placeholder público no código | **Obrigatório em produção.** Nunca use o default do código |
| `JWT_ALGORITHM` | `HS256` | Algoritmo do JWT |
| `JWT_EXPIRE_MINUTES` | `10080` (7 dias) | Validade do token |
| `CORS_ORIGINS` | `https://swiped-ashen.vercel.app` | Origens liberadas (lista separada por vírgula) |
| `CORS_ORIGIN_REGEX` | `https://swiped-[a-z0-9-]+\.vercel\.app` | Previews da Vercel (vazio desliga) |
| `SMTP_HOST` / `SMTP_PORT` | `smtp.gmail.com` / `587` | Envio do código de recuperação |
| `SMTP_USER` / `SMTP_PASSWORD` / `SMTP_FROM` | e-mail genérico / placeholder | Gmail, usar senha de app, não a senha da conta |

Variáveis que existem em `config.py` e ainda faltam no `.env.example`. São elas `CONTENT_GENRE_WEIGHT` (0,1), `CONTENT_TAG_WEIGHT` (0,8), `CONTENT_MIN_TERMS` (3), `POPULARITY_MIN_COUNT_QUANTILE` (0,90), `PASSWORD_RESET_EXPIRE_MINUTES` (15) e `PASSWORD_RESET_MAX_ATTEMPTS` (5).

## Como rodar

```bash
pip install -r app/requirements.txt
uvicorn app.main:app --reload
```

Documentação interativa (Swagger) em `http://localhost:8000/docs`.

No startup a API carrega os motores em memória (`engine`, `content`, `popularity`, `movie_info`). Depois de importar filmes, tags ou ratings em volume grande, reinicie a API para recarregar os motores.

## Modelo de dados (MongoDB)

Banco `recsys`. Índices criados no startup em `app/db/connection.py`.

| Coleção | Documento | Índices |
|---|---|---|
| `users` | `{_id, firstName, lastName, username, email, password (hash bcrypt), createdAt}` | únicos em `email` e `username` |
| `movies` | `{_id (= movieId), title, genres ("Ação\|Comédia"), overview, tmdb_id, poster_path, release_year, runtime_minutes, vote_average}` | esparso em `tmdb_id` |
| `ratings` | `{_id, userId, movieId, rating (1\|2\|4\|5), timestamp}` | único em `(userId, movieId)` |
| `tags` | `{_id, userId, movieId, tag, timestamp}` | em `movieId` |
| `history` | `{_id, userId, movieId, action, rating, createdAt, updatedAt}` | único em `(userId, movieId)` |
| `password_resets` | código de recuperação com TTL no Mongo | TTL em `expiresAt` |

`userId` é misto. Contas criadas via `/auth/signup` usam ObjectId em string, e usuários importados do MovieLens usam inteiro. `movieId` é sempre numérico, e `_id` de `movies` é o próprio id do filme.

## Rotas da API

🔒 quer dizer que a rota precisa de `Authorization: Bearer <token>`.

### Auth (`/auth`)

| Rota | Descrição |
|---|---|
| `POST /auth/signup` | Cria conta (nome, sobrenome, username, e-mail, senha) e retorna token. Senha, mín. 6 caracteres, ao menos 1 número. Username só com letras, números e `_` |
| `POST /auth/signin` | Login com e-mail e senha, retorna token JWT |
| `GET /auth/me` 🔒 | Dados do usuário autenticado |
| `PUT /auth/me` 🔒 | Atualiza nome, sobrenome, e-mail ou senha. Troca de senha exige senha atual e nova |
| `POST /auth/forgot-password` | Envia código de 6 dígitos por e-mail. A resposta é sempre a mesma mensagem genérica, exista ou não o e-mail cadastrado |
| `POST /auth/reset-password` | Troca a senha com o código (válido por 15 min, 5 tentativas) |

### Ratings (`/ratings`)

| Rota | Descrição |
|---|---|
| `GET /ratings/me` 🔒 | Ratings do usuário autenticado, paginado (`skip`, `limit`, padrão 50) |

### History (`/history`) 🔒

| Rota | Descrição |
|---|---|
| `POST /history` | Registra um swipe (`liked`, `saved`, `not_interested`, `disliked`) e sincroniza o rating. Um filme tem no máximo um documento por usuário (upsert). Qualquer ação pode sobrescrever outra |
| `GET /history` | Histórico de swipes, com filtro opcional por ação |
| `GET /history/saved` | Filmes salvos, já com dados de exibição (título, pôster, gênero, ano, duração, nota, sinopse) |
| `GET /history/stats` | Contagem por ação e nota média |
| `DELETE /history/{movie_id}` | Remove o swipe de um filme (204, sem corpo) |

### Recomendações (`/recommendations`)

Rotas por usuário aceitam só o próprio usuário, com JWT.

| Rota | Descrição |
|---|---|
| `GET /recommendations/collaborative/users/{userId}` | Colaborativo. `k` (1 a 200), `top_n` (1 a 100) |
| `GET /recommendations/content/users/{userId}` | Conteúdo (TF-IDF). `top_n` (1 a 100) |
| `GET /recommendations/content/movies/{movieId}/similar` (pública) | Filmes parecidos com um filme. `top_n` (padrão 10) |
| `GET /recommendations/popular` (pública) | Ranking global por média bayesiana. `top_n` (padrão 10) |
| `GET /recommendations/popular/users/{userId}` | Popularidade excluindo o que o usuário já avaliou |
| `GET /recommendations/hybrid/users/{userId}` | Híbrido. `k`, `top_n`, `alpha` (0,0 a 1,0) |

### Health

| Rota | Descrição |
|---|---|
| `GET /health` | `{status, index_ready, content_ready, popularity_ready, movie_info_ready}` |

## Resultados da avaliação offline

Execução final no MovieLens ml-32m, com os parâmetros da seção de dados e limpeza e com k = 50, damping = 80 e alpha = 0,7.

![Painel com os quatro resultados da avaliação final](results/figura/fig_05_resumo.png)

| Motor | Precisão@10 | Revocação@10 | Cobertura |
|---|---|---|---|
| Popularidade | 0,0592 | 0,0503 | 0,08% |
| Colaborativo | 0,2081 | 0,1995 | 6,18% |
| Conteúdo | 0,0862 | 0,0747 | 17,64% |
| **Híbrido** | **0,2158** | **0,2056** | **6,02%** |

A popularidade teve o pior desempenho, com Precisão@10 de 0,0592, porque recomenda quase a mesma lista a todos. A filtragem colaborativa chegou a 0,2081, cerca de 3,5 vezes o valor da popularidade. A filtragem baseada em conteúdo atingiu 0,0862, acima da popularidade e bem abaixo da colaborativa. O híbrido teve o melhor desempenho, com Precisão@10 de 0,2158 e Revocação@10 de 0,2056. Sobre o colaborativo puro, o ganho foi de 0,0077 em precisão (3,7% em termos relativos) e de 0,0061 em revocação (3,1%).

Na cobertura, a popularidade cobriu 0,08% dos 85.999 filmes, o colaborativo 6,18%, o híbrido 6,02% e o conteúdo 17,64%. A configuração mais precisa concentra as recomendações, e a mais diversa é a menos precisa.

Na predição de notas, a filtragem colaborativa teve RMSE de 1,0230 e MAE de 0,8112, em 5.301.144 predições. Em uma escala de 0,5 a 5,0, um MAE abaixo de um ponto mostra que o modelo acompanha a tendência geral das notas, com dispersão considerável.

### Cold-start

Para o cenário de cold-start, aplicou-se o protocolo Given-N. Como o ml-32m não tem usuários novos, 10% dos usuários elegíveis (20.095) tiveram o treino truncado em 3 avaliações, simulando a chegada de alguém com pouquíssimo histórico.

| Motor | Precisão@10 | Revocação@10 |
|---|---|---|
| Popularidade | 0,0409 | 0,0401 |
| Colaborativo | 0,0386 | 0,0447 |
| Conteúdo | 0,0190 | 0,0206 |
| **Híbrido** | **0,0442** | **0,0520** |

O híbrido manteve o melhor resultado e preservou cerca de 20% da precisão obtida na população completa (0,0442 dividido por 0,2158). Por isso o projeto usa a popularidade como estratégia de inicialização para usuários sem histórico e mantém o conteúdo como componente permanente do escore.

### Escolha dos hiperparâmetros

Os hiperparâmetros foram definidos em duas etapas. A primeira usou 3.000 usuários e varreu lambda de 4 a 120, k de 20, 50, 100 e 200, e alpha de 0,5, 0,6 e 0,7. A segunda usou 10.000 usuários para confirmar as combinações mais promissoras.

![Calibração de lambda e k, e de lambda e alpha](results/figura/fig_06_calibracao.png)

A Precisão@10 cresce com lambda até cerca de 80 e depois estabiliza. Com lambda de 120 o ganho foi de 0,0004, sem efeito prático, então ficou o menor valor do platô, 80. Com lambda de 80 e alpha de 0,7, k de 50 (0,2081) superou k de 20 (0,2038), k de 100 (0,2039) e k de 200 (0,1964). Para o peso colaborativo, alpha de 0,7 (0,2081) superou alpha de 0,6 (0,2069) e alpha de 0,5 (0,2002).

![Curva completa de alpha e cobertura](results/figura/fig_07_alpha.png)

Com 10.000 usuários, a curva completa de alpha tem o máximo em 0,7 (0,2007), com queda suave em 0,8 (0,1988) e 0,9 (0,1940). Nas extremidades ela reproduz os motores isolados, com 0,0853 para alpha de 0,0 (só conteúdo) e 0,1886 para alpha de 1,0 (só colaborativo), o que confirma a consistência da implementação.

Detalhes e figuras em `results/README.md` e `results/final/`.

Para reproduzir, parta da raiz do backend, com o ambiente virtual ativo e `PYTHONIOENCODING=utf-8` no console do Windows. Os comandos são os mesmos de `results/README.md`. A execução final leva de 10 a 15 horas.

```powershell
python app\evaluate_models.py --output results\final\resultados_full_v2 `
    --synthetic-cold-fraction 0.1 --synthetic-cold-given-n 3

python app\evaluate_lambda_k_sweep.py --sample-users 3000 --k 10 --neighbors 20,50,100,200 `
    --lambdas 4,6,8,12,20,30,50,80,120 --alphas 0.5,0.6,0.7 `
    --synthetic-cold-fraction 0.1 --synthetic-cold-given-n 3 `
    --output results\calibracao\sweep_3k_v2

python app\evaluate_models_alpha.py --sample-users 10000 --k 10 --k-neighbors 50 `
    --alphas 0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0 `
    --synthetic-cold-fraction 0.1 --synthetic-cold-given-n 3 `
    --output results\calibracao\alpha_sweep_10k_v2

python scripts\plot_results.py
```
