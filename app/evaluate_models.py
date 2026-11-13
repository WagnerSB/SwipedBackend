"""
Avaliação numérica dos 4 motores de recomendação — usando os motores
de PRODUÇÃO de verdade (app.recommender.engine / content / popularity
/ hybrid), não uma reimplementação. Só a metodologia de split
treino/teste e o cálculo das métricas pertencem a este script.

COMO ISSO FUNCIONA SEM VAZAR DADO DE TESTE
-------------------------------------------
Os motores de produção leem `db.ratings` / `db.movies` / `db.tags`
direto do banco passado pra eles em `startup()`. Pra treinar só com o
split de TREINO sem duplicar `movies`/`tags` (que não fazem parte do
split — são metadado de item, não interação), este script:

  1. Grava o split de treino numa coleção temporária, dentro do MESMO
     banco (`_eval_ratings_train_<timestamp>`).
  2. Passa pros motores um objeto `EvalDB` cujo `.movies`/`.tags`
     apontam pro banco real sem alteração, e `.ratings` aponta pra essa
     coleção temporária — os motores rodam o código idêntico ao de
     produção, sem saber a diferença.
  3. Remove a coleção temporária ao final (bloco `finally`).

Nota de metodologia: `tags` NÃO é dividido em treino/teste (nem faria
sentido — é metadado de filme, agregado entre todos os usuários que já
tagearam aquele filme, igual gênero/sinopse). Isso espelha exatamente
como o sistema real se comporta em produção — tags de um filme estão
sempre disponíveis, independente do histórico de rating de qualquer
usuário específico.

ISOLAMENTO DO CACHE EM DISCO DO COLABORATIVO
-----------------------------------------------
`engine.startup()` lê/grava `.rec_cache/` (settings.cache_dir) e
`settings.delta_path`. Se isso apontasse pro `.rec_cache` de PRODUÇÃO,
o índice construído com só 80% dos dados (treino) sobrescreveria o
cache real que a API usa. Por isso este script aponta
settings.cache_dir/delta_path pra uma pasta temporária ANTES de chamar
engine.startup() — nunca toca no cache de produção.

RODE SEMPRE COMO PROCESSO SEPARADO DA API — nunca importe isto dentro
do processo do uvicorn rodando; é sempre `python evaluate_models.py`
isolado (mesmo que compartilhe o mesmo MongoDB da API).

COLD-START SINTÉTICO (PROTOCOLO "GIVEN-N")
---------------------------------------------
O ml-32m não produz cold-start sozinho: é curadoria do próprio dataset
manter só usuários com >= 20 avaliações, então mesmo depois do split
treino/teste ninguém cai naturalmente em COLD_START_MAX_RATINGS. Pra
medir o cenário de usuário novo mesmo assim, `--synthetic-cold-fraction`
trunca de propósito o TREINO de uma fração dos usuários elegíveis pra
só `--synthetic-cold-given-n` avaliações (escolhidas ao acaso dentre as
que ele tinha) — o teste desses usuários continua completo, então dá
pra medir "com base em só N avaliações, o motor ainda acerta o resto?".
Esse truncamento acontece ANTES de materializar a coleção de treino,
então os 4 motores são literalmente construídos vendo esses usuários
como se fossem novos — não é um filtro de métrica depois do fato.

Uso (rodar de dentro da raiz do backend, pra "app" ser importável):
    python evaluate_models.py --sample-users 2000
    python evaluate_models.py --k 10 --alpha 0.9
    python evaluate_models.py --output resultados_tcc2
    python evaluate_models.py --synthetic-cold-fraction 0.1 --synthetic-cold-given-n 3
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from motor.motor_asyncio import AsyncIOMotorClient

# garante que "app" seja importável mesmo rodando de fora da raiz do projeto
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings                              # noqa: E402
from app.recommender import content, engine, hybrid, popularity  # noqa: E402

RELEVANCE_THRESHOLD    = 4.0   # rating >= isso conta como "relevante" no teste
MIN_RATINGS_FOR_SPLIT  = 5     # usuário precisa disso pra entrar no split treino/teste
COLD_START_MAX_RATINGS = 5     # <= isso no treino conta como cenário de cold-start


# ---------------------------------------------------------------------------
# EvalDB — mesma interface que os motores esperam, .ratings redirecionado
# ---------------------------------------------------------------------------

class EvalDB:
    """
    Imita a interface mínima de AsyncIOMotorDatabase usada pelos
    motores de produção. `.movies` e `.tags` apontam pro banco real
    (metadado de item não participa do split treino/teste); `.ratings`
    aponta pra uma coleção temporária contendo só o split de TREINO.
    """
    def __init__(self, real_db, train_collection):
        self.movies  = real_db.movies
        self.tags    = real_db.tags
        self.ratings = train_collection


# ---------------------------------------------------------------------------
# Split treino/teste por usuário
# ---------------------------------------------------------------------------

def split_train_test(ratings_docs: list[dict], test_fraction: float, seed: int = 42):
    rng = random.Random(seed)
    by_user: dict = defaultdict(list)
    for r in ratings_docs:
        by_user[r["userId"]].append(r)

    train: dict = defaultdict(dict)
    test:  dict = defaultdict(dict)

    for uid, docs in by_user.items():
        if len(docs) < MIN_RATINGS_FOR_SPLIT:
            for d in docs:
                train[uid][d["movieId"]] = d["rating"]
            continue

        docs = docs[:]
        rng.shuffle(docs)
        n_test = max(1, int(len(docs) * test_fraction))
        for d in docs[:n_test]:
            test[uid][d["movieId"]] = d["rating"]
        for d in docs[n_test:]:
            train[uid][d["movieId"]] = d["rating"]

    return dict(train), dict(test)


def apply_synthetic_cold_start(
    train: dict, test: dict, fraction: float, given_n: int, seed: int
) -> set:
    """
    Protocolo "Given-N": trunca de propósito o TREINO de uma fração dos
    usuários elegíveis (que têm treino E teste, e mais avaliações que
    `given_n`) pra só `given_n` avaliações escolhidas ao acaso — simula
    usuário novo mesmo numa base (ml-32m) onde isso nunca acontece
    naturalmente. Muta `train` in-place. Retorna o conjunto de userIds
    afetados, pra reportar as métricas desse grupo separado do resto.
    """
    if fraction <= 0:
        return set()

    rng = random.Random(seed + 1)  # seed diferente do split, pra não correlacionar as duas amostragens
    eligible = [u for u in test if u in train and len(train[u]) > given_n]
    if not eligible:
        return set()

    n_chosen = max(1, int(len(eligible) * fraction))
    # Lista, não set: iterar um set com ids ObjectId (str) segue a ordem do hash,
    # que muda a cada processo (PYTHONHASHSEED) — o rng seria consumido em ordem
    # diferente e a mesma seed daria truncamentos diferentes entre execuções.
    chosen = rng.sample(eligible, min(n_chosen, len(eligible)))

    for uid in chosen:
        movie_ids = list(train[uid].keys())
        keep = rng.sample(movie_ids, given_n)
        train[uid] = {mid: train[uid][mid] for mid in keep}

    return set(chosen)


async def materialize_train_collection(real_db, train: dict):
    """Grava o split de treino numa coleção temporária e devolve o handle (Motor collection real)."""
    coll_name = f"_eval_ratings_train_{int(time.time())}"
    coll = real_db[coll_name]

    docs = [
        {"userId": uid, "movieId": mid, "rating": r, "timestamp": 0}
        for uid, ratings in train.items()
        for mid, r in ratings.items()
    ]
    print(f"[eval] Gravando {len(docs):,} ratings de treino em '{coll_name}'...", flush=True)
    for i in range(0, len(docs), 20_000):
        await coll.insert_many(docs[i : i + 20_000])

    # índices usados por engine.py (_make_cache_key, find de neighbors) e popularity.py
    await coll.create_index("userId")
    await coll.create_index("timestamp")

    return coll


# ---------------------------------------------------------------------------
# Métricas (isso sim é deste script — não existe nos motores de produção)
# ---------------------------------------------------------------------------

def precision_recall_at_k(recommended: list[int], relevant: set[int], k: int) -> tuple[float, float]:
    top_k = recommended[:k]
    hits = len(set(top_k) & relevant)
    precision = hits / k if k > 0 else 0.0
    recall = hits / len(relevant) if relevant else 0.0
    return precision, recall


def rmse_mae(pairs: list[tuple[float, float]]) -> tuple[float, float]:
    if not pairs:
        return float("nan"), float("nan")
    errors = np.array([pred - true for pred, true in pairs])
    return float(np.sqrt(np.mean(errors ** 2))), float(np.mean(np.abs(errors)))


# ---------------------------------------------------------------------------
# Avaliação — chama diretamente as funções de app.recommender.*
# ---------------------------------------------------------------------------

def _summarize_metric(m: dict) -> dict:
    return {
        "precision_at_k": round(float(np.mean(m["precision"])), 4) if m["precision"] else None,
        "recall_at_k":    round(float(np.mean(m["recall"])), 4) if m["recall"] else None,
    }


def _build_result(
    metrics, cold_metrics, given_n_metrics, recommended_sets, rmse_pairs, total_movies,
    k, alpha, k_neighbors, users_processed, users_total, cold_start_users, synthetic_cold_total,
    partial: bool,
) -> dict:
    names = tuple(metrics.keys())
    rmse, mae = rmse_mae(rmse_pairs)
    result = {
        "partial": partial,  # True = interrompido no meio (Ctrl+C ou checkpoint periódico), não é a rodada final
        "users_processed": users_processed,
        "users_total_planned": users_total,
        "k": k,
        "alpha": alpha,
        "k_neighbors": k_neighbors,
        "cold_start_users": cold_start_users,
        "synthetic_cold_users": synthetic_cold_total,
        "collaborative_rmse": None if np.isnan(rmse) else round(rmse, 4),
        "collaborative_mae":  None if np.isnan(mae) else round(mae, 4),
        "n_rmse_predictions": len(rmse_pairs),
        "models": {},
    }
    for name in names:
        s  = _summarize_metric(metrics[name])
        cs = _summarize_metric(cold_metrics[name])
        gs = _summarize_metric(given_n_metrics[name])
        coverage = round(len(recommended_sets[name]) / total_movies, 4) if total_movies else None
        result["models"][name] = {
            "precision_at_k":         s["precision_at_k"],
            "recall_at_k":            s["recall_at_k"],
            "coverage":               coverage,
            "cold_precision_at_k":    cs["precision_at_k"],
            "cold_recall_at_k":       cs["recall_at_k"],
            "given_n_precision_at_k": gs["precision_at_k"],
            "given_n_recall_at_k":    gs["recall_at_k"],
        }
    return result


async def evaluate(
    eval_db, train: dict, test: dict, k: int, alpha: float, k_neighbors: int,
    synthetic_cold_users: set | None = None,
    checkpoint_path: str | None = None, checkpoint_every: int = 5000,
) -> dict:
    synthetic_cold_users = synthetic_cold_users or set()

    print("[eval] Construindo motor colaborativo — engine.startup()...", flush=True)
    await engine.startup(eval_db)

    print("[eval] Construindo motor de conteúdo — content.startup()...", flush=True)
    await content.startup(eval_db)

    print("[eval] Construindo motor de popularidade — popularity.startup()...", flush=True)
    await popularity.startup(eval_db)

    names = ("popularity", "collaborative", "content", "hybrid")
    metrics       = {n: {"precision": [], "recall": []} for n in names}
    cold_metrics  = {n: {"precision": [], "recall": []} for n in names}
    given_n_metrics = {n: {"precision": [], "recall": []} for n in names}
    recommended_sets = {n: set() for n in names}
    rmse_pairs: list[tuple[float, float]] = []

    total_movies = len(content.state.movie_ids)
    test_users = [u for u in test if u in train]
    print(f"[eval] Avaliando {len(test_users):,} usuários...", flush=True)

    def _checkpoint(i_done: int, partial: bool) -> dict:
        n_cold_so_far = sum(
            1 for u in test_users[:i_done] if len(train[u]) <= COLD_START_MAX_RATINGS
        )
        result = _build_result(
            metrics, cold_metrics, given_n_metrics, recommended_sets, rmse_pairs, total_movies,
            k, alpha, k_neighbors,
            users_processed=i_done, users_total=len(test_users),
            cold_start_users=n_cold_so_far,
            synthetic_cold_total=len(synthetic_cold_users & set(test_users[:i_done])),
            partial=partial,
        )
        if checkpoint_path:
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(result, f, ensure_ascii=False, indent=2)
        return result

    i = 0
    try:
        for i, uid in enumerate(test_users):
            seen     = set(train[uid].keys())
            relevant = {mid for mid, r in test[uid].items() if r >= RELEVANCE_THRESHOLD}
            is_cold  = len(train[uid]) <= COLD_START_MAX_RATINGS
            is_given_n = uid in synthetic_cold_users

            # --- popularidade: usa o ranking já pronto de popularity.state ---
            pop_rec = [row["movieId"] for row in popularity.state.ranking if row["movieId"] not in seen][:k]

            # --- colaborativo: engine.cf_scores() = a mesma função que hybrid.py usa ---
            cf_scores = engine.cf_scores(uid, k=k_neighbors)
            cf_rec = [m for m, _ in sorted(cf_scores.items(), key=lambda x: x[1], reverse=True)][:k]
            for mid, true_rating in test[uid].items():
                if mid in cf_scores:
                    rmse_pairs.append((cf_scores[mid], true_rating))

            # --- conteúdo: content.profile_scores() = a mesma função que hybrid.py usa ---
            cb_scores = await content.profile_scores(eval_db, uid)
            cb_rec = [m for m, _ in sorted(cb_scores.items(), key=lambda x: x[1], reverse=True) if m not in seen][:k]

            # --- híbrido: chama a MESMA hybrid.recommend() que a rota /recommendations/hybrid usa ---
            hy_result = await hybrid.recommend(eval_db, uid, k=k_neighbors, top_n=k, alpha=alpha)
            hy_rec = [r["movieId"] for r in hy_result.get("recommendations", [])]

            for name, rec in (
                ("popularity", pop_rec), ("collaborative", cf_rec),
                ("content", cb_rec), ("hybrid", hy_rec),
            ):
                p, r_ = precision_recall_at_k(rec, relevant, k)
                metrics[name]["precision"].append(p)
                metrics[name]["recall"].append(r_)
                recommended_sets[name].update(rec)
                if is_cold:
                    cold_metrics[name]["precision"].append(p)
                    cold_metrics[name]["recall"].append(r_)
                if is_given_n:
                    given_n_metrics[name]["precision"].append(p)
                    given_n_metrics[name]["recall"].append(r_)

            if (i + 1) % 500 == 0:
                print(f"[eval] {i+1:,}/{len(test_users):,} usuários avaliados...", flush=True)

            if checkpoint_path and (i + 1) % checkpoint_every == 0:
                _checkpoint(i + 1, partial=True)
                print(f"[eval] Checkpoint salvo em '{checkpoint_path}' ({i+1:,} usuários).", flush=True)

    except KeyboardInterrupt:
        print(
            f"\n[eval] Interrompido em {i:,}/{len(test_users):,} usuários. "
            f"Salvando o que já foi processado...",
            flush=True,
        )
        result = _checkpoint(i, partial=True)
        if checkpoint_path:
            print(f"[eval] Resultado parcial salvo em '{checkpoint_path}'.", flush=True)
        return result

    return _build_result(
        metrics, cold_metrics, given_n_metrics, recommended_sets, rmse_pairs, total_movies,
        k, alpha, k_neighbors,
        users_processed=len(test_users), users_total=len(test_users),
        cold_start_users=sum(1 for u in test_users if len(train[u]) <= COLD_START_MAX_RATINGS),
        synthetic_cold_total=len(synthetic_cold_users & set(test_users)),
        partial=False,
    )


def format_report(result: dict) -> str:
    k = result["k"]
    lines = [
        "=" * 70,
        ("RESULTADOS PARCIAIS " if result.get("partial") else "RESULTADOS ")
        + f"— k={k}, alpha(híbrido)={result['alpha']}, "
        f"k_neighbors={result['k_neighbors']}, "
        f"usuários processados={result['users_processed']:,}/{result['users_total_planned']:,}",
        "=" * 70,
        "",
        f"Colaborativo — RMSE: {result['collaborative_rmse']}  MAE: {result['collaborative_mae']}  "
        f"(n={result['n_rmse_predictions']:,} predições)",
        "",
        f"{'Motor':<15}{'Precision@'+str(k):<15}{'Recall@'+str(k):<15}{'Coverage':<12}",
    ]
    for name, m in result["models"].items():
        lines.append(
            f"{name:<15}{str(m['precision_at_k']):<15}{str(m['recall_at_k']):<15}{str(m['coverage']):<12}"
        )

    lines.append("")
    lines.append(
        f"Cold-start NATURAL (usuários com <= {COLD_START_MAX_RATINGS} avaliações no treino, "
        f"n={result['cold_start_users']:,} — ml-32m raramente produz isso, ver nota no docstring)"
    )
    lines.append(f"{'Motor':<15}{'Cold P@'+str(k):<15}{'Cold R@'+str(k):<15}")
    for name, m in result["models"].items():
        lines.append(f"{name:<15}{str(m['cold_precision_at_k']):<15}{str(m['cold_recall_at_k']):<15}")

    if result["synthetic_cold_users"]:
        lines.append("")
        lines.append(
            f"Cold-start SINTÉTICO / Given-N (treino truncado de propósito, "
            f"n={result['synthetic_cold_users']:,} usuários)"
        )
        lines.append(f"{'Motor':<15}{'Given-N P@'+str(k):<15}{'Given-N R@'+str(k):<15}")
        for name, m in result["models"].items():
            lines.append(
                f"{name:<15}{str(m['given_n_precision_at_k']):<15}{str(m['given_n_recall_at_k']):<15}"
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mongodb-url", default=settings.mongodb_url)
    parser.add_argument("--mongodb-db", default=settings.mongodb_db)
    parser.add_argument("--k", type=int, default=settings.rec_top_n)
    parser.add_argument("--k-neighbors", type=int, default=settings.rec_k_neighbors)
    parser.add_argument("--alpha", type=float, default=settings.hybrid_alpha,
                         help="Peso do colaborativo no híbrido (default: o hybrid_alpha do seu config.py atual).")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--sample-users", type=int, default=None,
                         help="Avalia numa amostra aleatória de N usuários (mais rápido pra testar).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-cold-fraction", type=float, default=0.0,
                         help="Fração dos usuários elegíveis a ter o treino truncado de propósito (protocolo Given-N). 0 = desligado.")
    parser.add_argument("--synthetic-cold-given-n", type=int, default=3,
                         help="Quantas avaliações manter no treino dos usuários escolhidos pro cold-start sintético.")
    parser.add_argument("--output", default=None,
                         help="Prefixo de arquivo — salva <output>.json (estruturado) e <output>.txt (legível).")
    parser.add_argument("--checkpoint-path", default="eval_checkpoint.json",
                         help="Onde salvar o progresso parcial (sobrescrito a cada checkpoint). Default: eval_checkpoint.json na pasta atual.")
    parser.add_argument("--checkpoint-every", type=int, default=5000,
                         help="Salva um checkpoint a cada N usuários processados.")
    parser.add_argument("--no-checkpoint", action="store_true",
                         help="Desliga o checkpoint periódico (não recomendado em rodadas longas).")
    args = parser.parse_args()

    random.seed(args.seed)

    # isola o cache em disco do colaborativo — NUNCA aponta pro .rec_cache de produção
    tmp_cache_dir = tempfile.mkdtemp(prefix="eval_rec_cache_")
    settings.cache_dir  = tmp_cache_dir
    settings.delta_path = str(Path(tmp_cache_dir) / "delta.jsonl")

    client  = AsyncIOMotorClient(args.mongodb_url)
    real_db = client[args.mongodb_db]

    print("[eval] Carregando ratings...", flush=True)
    ratings_docs = await real_db.ratings.find({}, projection={"_id": 0}).to_list(length=None)
    print(f"[eval] {len(ratings_docs):,} ratings carregados.", flush=True)

    if args.sample_users:
        by_user: dict = defaultdict(list)
        for r in ratings_docs:
            by_user[r["userId"]].append(r)
        chosen = set(random.sample(list(by_user.keys()), min(args.sample_users, len(by_user))))
        ratings_docs = [r for r in ratings_docs if r["userId"] in chosen]
        print(f"[eval] Amostra: {len(chosen):,} usuários, {len(ratings_docs):,} ratings.", flush=True)

    train, test = split_train_test(ratings_docs, args.test_fraction, seed=args.seed)
    print(
        f"[eval] Split: {sum(len(r) for r in train.values()):,} treino, "
        f"{sum(len(r) for r in test.values()):,} teste.",
        flush=True,
    )

    synthetic_cold_users = apply_synthetic_cold_start(
        train, test, args.synthetic_cold_fraction, args.synthetic_cold_given_n, seed=args.seed
    )
    if synthetic_cold_users:
        print(
            f"[eval] Cold-start sintético: {len(synthetic_cold_users):,} usuários truncados "
            f"pra {args.synthetic_cold_given_n} avaliação(ões) no treino.",
            flush=True,
        )

    train_collection = await materialize_train_collection(real_db, train)
    eval_db = EvalDB(real_db, train_collection)

    checkpoint_path = None if args.no_checkpoint else args.checkpoint_path
    if checkpoint_path:
        print(
            f"[eval] Checkpoint a cada {args.checkpoint_every:,} usuários em '{checkpoint_path}'. "
            f"Ctrl+C a qualquer momento salva o progresso e encerra com segurança.",
            flush=True,
        )

    try:
        result = await evaluate(
            eval_db, train, test, k=args.k, alpha=args.alpha, k_neighbors=args.k_neighbors,
            synthetic_cold_users=synthetic_cold_users,
            checkpoint_path=checkpoint_path, checkpoint_every=args.checkpoint_every,
        )
    finally:
        print(f"[eval] Removendo coleção temporária '{train_collection.name}'...", flush=True)
        await train_collection.drop()
        shutil.rmtree(tmp_cache_dir, ignore_errors=True)
        client.close()

    report = format_report(result)
    print("\n" + report)

    if args.output:
        json_path = f"{args.output}.json"
        txt_path  = f"{args.output}.txt"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print(f"\n[eval] Resultados salvos em {json_path} e {txt_path}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
