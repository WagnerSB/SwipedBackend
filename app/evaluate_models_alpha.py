"""
Varredura de alpha do motor híbrido — acha o peso colaborativo/conteúdo
que maximiza Precision@K, sem reconstruir os 3 motores nem recalcular
cf_scores/cb_scores pra cada valor de alpha testado.

POR QUE ISSO É RÁPIDO
----------------------
A parte cara de avaliar o híbrido é (1) construir os 3 motores de base
e (2) calcular cf_scores/cb_scores POR USUÁRIO. O alpha só entra na
hora de RECOMBINAR esses dois scores já prontos — uma operação em
memória, praticamente grátis. Rodar evaluate_models.py --alpha X uma
vez pra cada X reconstruiria tudo do zero a cada rodada; este script
calcula cf_scores/cb_scores uma vez por usuário e testa TODOS os alphas
da varredura em cima do mesmo cálculo.

Reaproveita `app.recommender.hybrid._normalize_scores` (a normalização
min-max real de produção) e `evaluate_models.py` (split treino/teste,
EvalDB, materialização da coleção temporária, cold-start sintético) —
não reimplementa nada disso, só evita recalcular a parte cara pra cada
peso testado.

Uso (de dentro da raiz do backend, junto de evaluate_models.py):
    python evaluate_alpha_sweep.py
    python evaluate_alpha_sweep.py --alphas 0.0,0.2,0.4,0.6,0.8,1.0
    python evaluate_alpha_sweep.py --sample-users 20000 --output alpha_sweep
    python evaluate_alpha_sweep.py --synthetic-cold-fraction 0.1 --synthetic-cold-given-n 3

Sanity check embutido: alpha=1.0 deve bater aproximadamente com o
colaborativo puro, alpha=0.0 com o conteúdo puro (pequena diferença
esperada pelo fallback de popularidade quando não há candidato).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import shutil
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
from motor.motor_asyncio import AsyncIOMotorClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings                       # noqa: E402
from app.recommender import content, engine, popularity  # noqa: E402
from app.recommender.hybrid import _normalize_scores      # noqa: E402

import evaluate_models as base  # noqa: E402 — reaproveita split/EvalDB/materialize/precision_recall_at_k/cold-start sintético

COLD_START_MAX_RATINGS = base.COLD_START_MAX_RATINGS
RELEVANCE_THRESHOLD    = base.RELEVANCE_THRESHOLD


# ---------------------------------------------------------------------------
# Recombinação barata: mesma lógica de app.recommender.hybrid.recommend(),
# só que recebe cf_scores/cb_scores já calculados — não recalcula nada.
# ---------------------------------------------------------------------------

def hybrid_rank_from_scores(
    cf_scores: dict[int, float], cb_scores: dict[int, float], seen: set[int], k: int, alpha: float,
) -> list[int] | None:
    """Retorna None se não houver candidato nenhum — mesmo sinal de 'cai pra popularidade' do hybrid.py de produção."""
    cf_norm = _normalize_scores(cf_scores)
    cb_norm = _normalize_scores(cb_scores)
    candidates = (set(cf_norm) | set(cb_norm)) - seen
    if not candidates:
        return None
    combined = {mid: alpha * cf_norm.get(mid, 0.0) + (1 - alpha) * cb_norm.get(mid, 0.0) for mid in candidates}
    return [mid for mid, _ in sorted(combined.items(), key=lambda x: x[1], reverse=True)[:k]]


# ---------------------------------------------------------------------------
# Sumarização / montagem do resultado
# ---------------------------------------------------------------------------

def _summarize(m: dict) -> dict:
    return {
        "precision_at_k": round(float(np.mean(m["precision"])), 4) if m["precision"] else None,
        "recall_at_k":    round(float(np.mean(m["recall"])), 4) if m["recall"] else None,
    }


def _build_sweep_result(
    alphas, metrics, cold_metrics, given_n_metrics, recommended_sets, fallback_count,
    total_movies, k, k_neighbors, users_processed, users_total, partial,
) -> dict:
    result = {
        "partial": partial,
        "users_processed": users_processed,
        "users_total_planned": users_total,
        "k": k,
        "k_neighbors": k_neighbors,
        "alphas": {},
    }
    for a in alphas:
        s  = _summarize(metrics[a])
        cs = _summarize(cold_metrics[a])
        gs = _summarize(given_n_metrics[a])
        coverage = round(len(recommended_sets[a]) / total_movies, 4) if total_movies else None
        result["alphas"][str(a)] = {
            "precision_at_k":            s["precision_at_k"],
            "recall_at_k":               s["recall_at_k"],
            "coverage":                  coverage,
            "cold_precision_at_k":       cs["precision_at_k"],
            "cold_recall_at_k":          cs["recall_at_k"],
            "given_n_precision_at_k":    gs["precision_at_k"],
            "given_n_recall_at_k":       gs["recall_at_k"],
            "fallback_to_popularity_count": fallback_count[a],
            "fallback_to_popularity_pct":   round(fallback_count[a] / users_processed, 4) if users_processed else None,
        }
    return result


def format_sweep_report(result: dict) -> str:
    k = result["k"]
    lines = [
        "=" * 90,
        ("VARREDURA DE ALPHA PARCIAL " if result.get("partial") else "VARREDURA DE ALPHA ")
        + f"— k={k}, k_neighbors={result['k_neighbors']}, "
        f"usuários processados={result['users_processed']:,}/{result['users_total_planned']:,}",
        "=" * 90,
        "",
        f"{'alpha':<8}{'Precision@'+str(k):<15}{'Recall@'+str(k):<15}{'Coverage':<12}{'Fallback%':<12}"
        f"{'Given-N P@'+str(k):<15}{'Given-N R@'+str(k):<15}",
    ]
    best_alpha, best_p = None, -1.0
    for a_str, m in result["alphas"].items():
        lines.append(
            f"{a_str:<8}{str(m['precision_at_k']):<15}{str(m['recall_at_k']):<15}"
            f"{str(m['coverage']):<12}{str(m['fallback_to_popularity_pct']):<12}"
            f"{str(m['given_n_precision_at_k']):<15}{str(m['given_n_recall_at_k']):<15}"
        )
        if m["precision_at_k"] is not None and m["precision_at_k"] > best_p:
            best_p, best_alpha = m["precision_at_k"], a_str

    lines.append("")
    if best_alpha is not None:
        lines.append(f"Melhor alpha por Precision@{k}: {best_alpha}  (Precision@{k}={best_p})")
    lines.append(
        "Nota: alpha=1.0 deve bater aprox. com o colaborativo puro, alpha=0.0 com o conteúdo puro "
        "(pequena diferença esperada pelo fallback de popularidade quando não há candidato)."
    )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Varredura
# ---------------------------------------------------------------------------

async def sweep(
    eval_db, train: dict, test: dict, k: int, k_neighbors: int, alphas: list[float],
    synthetic_cold_users: set | None = None,
    checkpoint_path: str | None = None, checkpoint_every: int = 5000,
) -> dict:
    synthetic_cold_users = synthetic_cold_users or set()

    print("[sweep] Construindo motor colaborativo — engine.startup()...", flush=True)
    await engine.startup(eval_db)
    print("[sweep] Construindo motor de conteúdo — content.startup()...", flush=True)
    await content.startup(eval_db)
    print("[sweep] Construindo motor de popularidade — popularity.startup()...", flush=True)
    await popularity.startup(eval_db)

    total_movies = len(content.state.movie_ids)
    test_users = [u for u in test if u in train]
    print(f"[sweep] Avaliando {len(test_users):,} usuários para {len(alphas)} valores de alpha...", flush=True)

    metrics          = {a: {"precision": [], "recall": []} for a in alphas}
    cold_metrics      = {a: {"precision": [], "recall": []} for a in alphas}
    given_n_metrics  = {a: {"precision": [], "recall": []} for a in alphas}
    recommended_sets = {a: set() for a in alphas}
    fallback_count    = {a: 0 for a in alphas}

    def _checkpoint(i_done: int, partial: bool) -> dict:
        result = _build_sweep_result(
            alphas, metrics, cold_metrics, given_n_metrics, recommended_sets, fallback_count,
            total_movies, k, k_neighbors, i_done, len(test_users), partial,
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

            # --- caro, calculado UMA VEZ por usuário, reaproveitado por todos os alphas ---
            cf_scores = engine.cf_scores(uid, k=k_neighbors)
            cb_scores = await content.profile_scores(eval_db, uid)

            pop_rec_cache = None  # só monta se algum alpha precisar do fallback

            for alpha in alphas:
                rec = hybrid_rank_from_scores(cf_scores, cb_scores, seen, k, alpha)
                if rec is None:
                    if pop_rec_cache is None:
                        pop_rec_cache = [
                            row["movieId"] for row in popularity.state.ranking if row["movieId"] not in seen
                        ][:k]
                    rec = pop_rec_cache
                    fallback_count[alpha] += 1

                p, r_ = base.precision_recall_at_k(rec, relevant, k)
                metrics[alpha]["precision"].append(p)
                metrics[alpha]["recall"].append(r_)
                recommended_sets[alpha].update(rec)
                if is_cold:
                    cold_metrics[alpha]["precision"].append(p)
                    cold_metrics[alpha]["recall"].append(r_)
                if is_given_n:
                    given_n_metrics[alpha]["precision"].append(p)
                    given_n_metrics[alpha]["recall"].append(r_)

            if (i + 1) % 500 == 0:
                print(f"[sweep] {i+1:,}/{len(test_users):,} usuários...", flush=True)

            if checkpoint_path and (i + 1) % checkpoint_every == 0:
                _checkpoint(i + 1, partial=True)
                print(f"[sweep] Checkpoint salvo em '{checkpoint_path}' ({i+1:,} usuários).", flush=True)

    except KeyboardInterrupt:
        print(f"\n[sweep] Interrompido em {i:,}/{len(test_users):,}. Salvando...", flush=True)
        result = _checkpoint(i, partial=True)
        if checkpoint_path:
            print(f"[sweep] Resultado parcial salvo em '{checkpoint_path}'.", flush=True)
        return result

    return _build_sweep_result(
        alphas, metrics, cold_metrics, given_n_metrics, recommended_sets, fallback_count,
        total_movies, k, k_neighbors, len(test_users), len(test_users), partial=False,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mongodb-url", default=settings.mongodb_url)
    parser.add_argument("--mongodb-db", default=settings.mongodb_db)
    parser.add_argument("--k", type=int, default=settings.rec_top_n)
    parser.add_argument("--k-neighbors", type=int, default=settings.rec_k_neighbors)
    parser.add_argument(
        "--alphas", type=str, default="0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0",
        help="Lista de alphas a testar, separados por vírgula.",
    )
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--sample-users", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-cold-fraction", type=float, default=0.0)
    parser.add_argument("--synthetic-cold-given-n", type=int, default=3)
    parser.add_argument("--output", default=None,
                         help="Prefixo — salva <output>.json e <output>.txt")
    parser.add_argument("--checkpoint-path", default="alpha_sweep_checkpoint.json")
    parser.add_argument("--checkpoint-every", type=int, default=5000)
    parser.add_argument("--no-checkpoint", action="store_true")
    args = parser.parse_args()

    alphas = [round(float(x.strip()), 4) for x in args.alphas.split(",") if x.strip()]
    random.seed(args.seed)

    # isola o cache em disco do colaborativo — NUNCA aponta pro .rec_cache de produção
    tmp_cache_dir = tempfile.mkdtemp(prefix="eval_rec_cache_")
    settings.cache_dir  = tmp_cache_dir
    settings.delta_path = str(Path(tmp_cache_dir) / "delta.jsonl")

    client  = AsyncIOMotorClient(args.mongodb_url)
    real_db = client[args.mongodb_db]

    print("[sweep] Carregando ratings...", flush=True)
    ratings_docs = await real_db.ratings.find({}, projection={"_id": 0}).to_list(length=None)
    print(f"[sweep] {len(ratings_docs):,} ratings carregados.", flush=True)

    if args.sample_users:
        by_user: dict = defaultdict(list)
        for r in ratings_docs:
            by_user[r["userId"]].append(r)
        chosen = set(random.sample(list(by_user.keys()), min(args.sample_users, len(by_user))))
        ratings_docs = [r for r in ratings_docs if r["userId"] in chosen]
        print(f"[sweep] Amostra: {len(chosen):,} usuários.", flush=True)

    train, test = base.split_train_test(ratings_docs, args.test_fraction, seed=args.seed)
    print(
        f"[sweep] Split: {sum(len(r) for r in train.values()):,} treino, "
        f"{sum(len(r) for r in test.values()):,} teste.",
        flush=True,
    )

    synthetic_cold_users = base.apply_synthetic_cold_start(
        train, test, args.synthetic_cold_fraction, args.synthetic_cold_given_n, seed=args.seed
    )
    if synthetic_cold_users:
        print(f"[sweep] Cold-start sintético: {len(synthetic_cold_users):,} usuários truncados.", flush=True)

    train_collection = await base.materialize_train_collection(real_db, train)
    eval_db = base.EvalDB(real_db, train_collection)

    checkpoint_path = None if args.no_checkpoint else args.checkpoint_path
    if checkpoint_path:
        print(
            f"[sweep] Checkpoint a cada {args.checkpoint_every:,} usuários em '{checkpoint_path}'. "
            f"Ctrl+C a qualquer momento salva e encerra com segurança.",
            flush=True,
        )

    try:
        result = await sweep(
            eval_db, train, test, k=args.k, k_neighbors=args.k_neighbors, alphas=alphas,
            synthetic_cold_users=synthetic_cold_users,
            checkpoint_path=checkpoint_path, checkpoint_every=args.checkpoint_every,
        )
    finally:
        print(f"[sweep] Removendo coleção temporária '{train_collection.name}'...", flush=True)
        await train_collection.drop()
        shutil.rmtree(tmp_cache_dir, ignore_errors=True)
        client.close()

    report = format_sweep_report(result)
    print("\n" + report)

    if args.output:
        with open(f"{args.output}.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        with open(f"{args.output}.txt", "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print(f"\n[sweep] Salvo em {args.output}.json e {args.output}.txt", flush=True)


if __name__ == "__main__":
    asyncio.run(main())