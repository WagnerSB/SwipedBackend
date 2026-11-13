"""
Varredura de k (nº de vizinhos), λ (damping do colaborativo) e α (peso do
colaborativo no híbrido) numa passada só.

POR QUE ISSO É BARATO
---------------------
Rodar evaluate_models.py uma vez por combinação refaria tudo do zero. Aqui
o trabalho caro é feito UMA VEZ por usuário e reaproveitado:

  k  — os vizinhos vêm ordenados por similaridade, então os k melhores são
       o começo da lista dos maiores k. Busca-se uma vez com max(k) e
       acumulam-se Σ sim·r e Σ sim percorrendo os vizinhos em ordem,
       tirando um "retrato" quando a contagem chega em cada k.
  λ  — só entra na última linha da previsão:
           previsão = (Σ sim·r + λ·μ) / (Σ sim + λ)
       As duas somas não dependem de λ; recalcular λ é uma conta vetorial.
  α  — combinação linear de dois vetores já prontos:
           score = α·cf_norm + (1-α)·cb_norm = cb_norm + α·(cf_norm - cb_norm)
       com o conteúdo (content.profile_scores) calculado uma vez por usuário.

Usa os motores de produção (engine, content, popularity) e a mesma
normalização min-max do hybrid.py. A vetorização é uma reimplementação da
combinação do híbrido: por isso existe --verify, que confronta o resultado
com hybrid.recommend() e engine.recommend() de verdade antes da varredura.

Reaproveita evaluate_models.py (split treino/teste, EvalDB, coleção
temporária, cold-start sintético) — rode na mesma pasta dele, de dentro da
raiz do backend.

Uso:
    python evaluate_lambda_k_sweep.py --verify 20 --sample-users 300     # confere a vetorização
    python evaluate_lambda_k_sweep.py --sample-users 3000 --output sweep_3k
    python evaluate_lambda_k_sweep.py --sample-users 10000 \\
        --synthetic-cold-fraction 0.1 --synthetic-cold-given-n 3 --output sweep_10k
    python evaluate_lambda_k_sweep.py --neighbors 20,50,100 --lambdas 0,1,2,3 --alphas 0.3,0.4,0.5,0.6,0.8,0.9

Ctrl+C salva o parcial e encerra com segurança (igual aos outros scripts).

LIMITES CONHECIDOS
------------------
- Um filme que o colaborativo prevê mas que não está na coleção `movies`
  não entra no híbrido vetorizado (no hybrid.py de produção entraria com
  conteúdo 0). Isso é contado em `cf_fora_do_catalogo` no resultado.
- Empates exatos no corte do top-N podem ser desempatados de forma
  diferente da produção (arbitrário nos dois lados).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from motor.motor_asyncio import AsyncIOMotorClient

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings                                  # noqa: E402
from app.recommender import content, engine, hybrid, popularity    # noqa: E402

import evaluate_models as base  # noqa: E402

RELEVANCE_THRESHOLD = base.RELEVANCE_THRESHOLD


# ---------------------------------------------------------------------------
# Utilitários vetoriais
# ---------------------------------------------------------------------------

def _minmax(arr: np.ndarray) -> np.ndarray:
    """Mesma regra de hybrid._normalize_scores: min-max; hi == lo -> tudo 1.0."""
    lo, hi = float(arr.min()), float(arr.max())
    if hi == lo:
        return np.ones_like(arr)
    return (arr - lo) / (hi - lo)


def _top_idx(score: np.ndarray, n: int) -> np.ndarray:
    """Índices dos n maiores scores finitos (-inf = candidato excluído)."""
    if n >= score.size:
        idx = np.argsort(-score)[:n]
    else:
        idx = np.argpartition(-score, n - 1)[:n]
    return idx[np.isfinite(score[idx])]


def _set_damping(value: float) -> None:
    # object.__setattr__ funciona com ou sem o campo declarado no config.py
    object.__setattr__(settings, "cf_damping", value)


# ---------------------------------------------------------------------------
# Cálculo por usuário — tudo que depende de (k, λ, α) sai de uma passada só
# ---------------------------------------------------------------------------

class Sweeper:
    def __init__(self, eval_db, neighbors: list[int], lambdas: list[float], alphas: list[float], top_n: int):
        self.eval_db = eval_db
        self.ks = sorted(set(neighbors))
        self.lambdas = list(lambdas)
        self.alphas = list(alphas)
        self.top_n = top_n
        self.catalog_ids = np.array(content.state.movie_ids, dtype=np.int64)
        self.n_catalog = len(self.catalog_ids)
        self.id_to_row = content.state.id_to_row
        self.mu = engine.state.global_mean
        self.cf_outside_catalog = 0

    def combos(self) -> list[tuple]:
        out = [("pop",), ("cb",)]
        out += [("cf", k, lam) for k in self.ks for lam in self.lambdas]
        out += [("hy", k, lam, a) for k in self.ks for lam in self.lambdas for a in self.alphas]
        return out

    async def run(self, uid, seen: set, test_u: dict) -> tuple[dict, dict]:
        """Devolve (recs, err): recs[combo] = ids recomendados; err[(k, λ)] = (Σerro², Σ|erro|, n)."""
        N, top_n = self.n_catalog, self.top_n
        recs: dict[tuple, list[int]] = {}
        err: dict[tuple, tuple] = {}

        # --- popularidade: independe de k, λ, α ---
        pop_rec: list[int] = []
        for row in popularity.state.ranking:
            m = row["movieId"]
            if m not in seen:
                pop_rec.append(m)
                if len(pop_rec) == top_n:
                    break
        recs[("pop",)] = pop_rec

        # --- conteúdo: uma vez por usuário ---
        cb_scores = await content.profile_scores(self.eval_db, uid)
        has_cb = bool(cb_scores)
        if has_cb:
            cb_norm = _minmax(np.fromiter(cb_scores.values(), dtype=np.float64, count=len(cb_scores)))
        else:
            cb_norm = np.zeros(N)

        seen_mask = np.zeros(N, dtype=bool)
        rows_seen = [self.id_to_row[m] for m in seen if m in self.id_to_row]
        if rows_seen:
            seen_mask[rows_seen] = True
        pen_seen = np.where(seen_mask, -np.inf, 0.0)
        recs[("cb",)] = self.catalog_ids[_top_idx(cb_norm + pen_seen, top_n)].tolist() if has_cb else []

        # --- vizinhos: uma busca com max(k); retratos nos k pedidos ---
        neighbors = engine._find_neighbors(uid, self.ks[-1], {})
        base_matrix = engine.state.base_matrix
        ks_set = set(self.ks)
        ws: dict[int, float] = {}
        ss: dict[int, float] = {}
        snaps: dict[int, tuple] = {}

        def _snap():
            n = len(ws)
            return (n, np.fromiter(ws.values(), np.float64, n), np.fromiter(ss.values(), np.float64, n))

        for pos_i, (nid, sim) in enumerate(neighbors, start=1):
            if sim > 0:  # igual a engine._predict
                for m, r in base_matrix[nid].items():
                    if m not in seen:
                        ws[m] = ws.get(m, 0.0) + sim * r
                        ss[m] = ss.get(m, 0.0) + sim
            if pos_i in ks_set:
                snaps[pos_i] = _snap()
        if len(snaps) < len(self.ks):  # menos vizinhos que o k pedido: usa todos
            final = _snap()
            for k in self.ks:
                snaps.setdefault(k, final)

        n_all = len(ws)
        mids_all = np.fromiter(ws.keys(), dtype=np.int64, count=n_all)
        rows_all = np.fromiter((self.id_to_row.get(m, -1) for m in ws), dtype=np.int64, count=n_all)
        self.cf_outside_catalog += int((rows_all < 0).sum())

        # pares (previsão, nota real) do teste — posições valem pra todos os retratos (dict só cresce)
        tp_idx = np.zeros(0, dtype=np.int64)
        tp_true = np.zeros(0, dtype=np.float64)
        if test_u and n_all:
            pos = {m: i for i, m in enumerate(ws)}
            pairs = [(pos[m], r) for m, r in test_u.items() if m in pos]
            if pairs:
                tp_idx = np.array([p for p, _ in pairs], dtype=np.int64)
                tp_true = np.array([r for _, r in pairs], dtype=np.float64)

        for k in self.ks:
            n_k, w, s = snaps[k]
            rows_k, mids_k = rows_all[:n_k], mids_all[:n_k]
            valid = rows_k >= 0

            cf_present = np.zeros(N, dtype=bool)
            if n_k:
                cf_present[rows_k[valid]] = True
            cand = ~seen_mask if has_cb else (cf_present & ~seen_mask)
            no_candidates = not cand.any()
            pen = np.where(cand, 0.0, -np.inf)
            sel = tp_idx < n_k

            for lam in self.lambdas:
                if n_k:
                    pred = (w + lam * self.mu) / (s + lam)
                    # Ordenação ESTÁVEL decrescente, como o sorted(..., reverse=True) de
                    # engine.recommend: em empate vale a ordem de inserção (filmes do vizinho
                    # mais parecido primeiro). Com λ=0 há dezenas ou centenas de filmes
                    # empatados em 5.0, então o desempate muda quais 10 saem.
                    kk = min(top_n, n_k)
                    top = np.argsort(-pred, kind="stable")[:kk]
                    recs[("cf", k, lam)] = mids_k[top].tolist()
                    if sel.any():
                        e = pred[tp_idx[sel]] - tp_true[sel]
                        err[(k, lam)] = (float((e ** 2).sum()), float(np.abs(e).sum()), int(e.size))
                    cf_vec = np.zeros(N)
                    cf_vec[rows_k[valid]] = _minmax(pred)[valid]
                else:
                    recs[("cf", k, lam)] = []
                    cf_vec = np.zeros(N)

                d = cf_vec - cb_norm
                for alpha in self.alphas:
                    if no_candidates:
                        recs[("hy", k, lam, alpha)] = pop_rec  # mesmo fallback do hybrid.recommend
                    else:
                        score = cb_norm + alpha * d + pen
                        recs[("hy", k, lam, alpha)] = self.catalog_ids[_top_idx(score, top_n)].tolist()

        return recs, err


# ---------------------------------------------------------------------------
# Verificação contra os motores de produção
# ---------------------------------------------------------------------------

def _valid_top(scores: dict, ids: list, n: int) -> bool:
    """
    `ids` é um top-n válido sob `scores` (os de produção) se os ids são distintos, existem e a
    soma dos scores iguala a do top-n verdadeiro — qualquer desempate entre empatados serve.
    """
    if len(set(ids)) != len(ids) or any(i not in scores for i in ids):
        return False
    best = sorted(scores.values(), reverse=True)[:n]
    return len(ids) == len(best) and abs(sum(scores[i] for i in ids) - sum(best)) <= 1e-9 * max(1, n)


async def _prod_hybrid_scores(db, uid, k: int, alpha: float) -> dict:
    """Mesma conta de hybrid.recommend, mas devolvendo TODOS os scores combinados (pra checar empates)."""
    cursor = db.ratings.find({"userId": uid}, projection={"movieId": 1, "_id": 0})
    seen = {d["movieId"] for d in await cursor.to_list(length=None)}
    cf_n = hybrid._normalize_scores(engine.cf_scores(uid, k=k))
    cb_n = hybrid._normalize_scores(await content.profile_scores(db, uid))
    cand = (set(cf_n) | set(cb_n)) - seen
    return {m: alpha * cf_n.get(m, 0.0) + (1 - alpha) * cb_n.get(m, 0.0) for m in cand}


async def verify(sweeper: Sweeper, train: dict, test: dict, users: list, original_damping: float) -> bool:
    """
    Confronta a varredura com os motores de produção. O critério de aprovação é "top-N válido
    sob os scores de produção" (tolera desempate entre empatados); a igualdade exata do conjunto
    é só informativa, porque com λ pequeno centenas de filmes empatam e a escolha entre eles é
    arbitrária em qualquer implementação.
    """
    ks, lams, alphas = sweeper.ks, sweeper.lambdas, sweeper.alphas
    pick = lambda xs, i: xs[min(max(i, 0), len(xs) - 1)]  # noqa: E731
    combos = {
        (ks[0], lams[0], alphas[0]),
        (pick(ks, len(ks) // 2), pick(lams, len(lams) // 2), pick(alphas, len(alphas) // 2)),
        (ks[-1], lams[-1], alphas[-1]),
    }
    top_n = sweeper.top_n
    n = ex_h = ex_c = va_h = va_c = 0
    ov_h = ov_c = 0
    try:
        for uid in users:
            recs, _ = await sweeper.run(uid, set(train[uid]), test.get(uid, {}))
            for (k, lam, alpha) in combos:
                _set_damping(lam)
                n += 1

                prod = await hybrid.recommend(sweeper.eval_db, uid, k=k, top_n=top_n, alpha=alpha)
                p_ids = [r["movieId"] for r in prod.get("recommendations", [])]
                m_ids = recs[("hy", k, lam, alpha)]
                ov_h += len(set(p_ids) & set(m_ids)); ex_h += int(set(p_ids) == set(m_ids))
                h_scores = await _prod_hybrid_scores(sweeper.eval_db, uid, k, alpha)
                va_h += int(_valid_top(h_scores, m_ids, top_n) if h_scores else set(p_ids) == set(m_ids))

                pc = engine.recommend(uid, k=k, top_n=top_n)
                pc_ids = [r["movieId"] for r in pc.get("recommendations", [])]
                mc_ids = recs[("cf", k, lam)]
                ov_c += len(set(pc_ids) & set(mc_ids)); ex_c += int(set(pc_ids) == set(mc_ids))
                va_c += int(_valid_top(engine.cf_scores(uid, k=k), mc_ids, top_n))
    finally:
        _set_damping(original_damping)

    print(
        f"[verify] {n} comparações (usuários × combinações)\n"
        f"[verify] híbrido:     top-{top_n} válido sob os scores de produção em {va_h}/{n}; "
        f"conjunto idêntico em {ex_h}/{n} (sobreposição média {ov_h / n:.2f}/{top_n})\n"
        f"[verify] colaborativo: top-{top_n} válido sob os scores de produção em {va_c}/{n}; "
        f"conjunto idêntico em {ex_c}/{n} (sobreposição média {ov_c / n:.2f}/{top_n})\n"
        f"[verify] diferenças entre 'válido' e 'idêntico' = desempate entre filmes com score exatamente igual.",
        flush=True,
    )
    ok = va_h >= 0.95 * n and va_c >= 0.95 * n
    print("[verify] OK — a varredura reproduz os motores de produção (a menos do desempate)." if ok
          else "[verify] ATENÇÃO — a varredura NÃO reproduz a produção; não confie nos números.", flush=True)
    return ok


# ---------------------------------------------------------------------------
# Resultado / relatório
# ---------------------------------------------------------------------------

def _build_result(sweeper, combos, row_of, P, R, rec_sets, err_acc, given_n, i_done, n_total, total_movies, partial, current):
    top_n = sweeper.top_n
    gm = given_n[:i_done]

    def stats(key):
        r = row_of[key]
        p, rc = P[r, :i_done], R[r, :i_done]
        out = {
            "precision_at_k": round(float(p.mean()), 4) if i_done else None,
            "recall_at_k":    round(float(rc.mean()), 4) if i_done else None,
            "coverage":       round(len(rec_sets[key]) / total_movies, 4) if total_movies else None,
            "given_n_precision_at_k": round(float(p[gm].mean()), 4) if gm.any() else None,
            "given_n_recall_at_k":    round(float(rc[gm].mean()), 4) if gm.any() else None,
        }
        return out

    result = {
        "partial": partial,
        "users_processed": i_done,
        "users_total_planned": n_total,
        "top_n": top_n,
        "global_mean": round(float(sweeper.mu), 4),
        "grid": {"neighbors": sweeper.ks, "lambda": sweeper.lambdas, "alpha": sweeper.alphas},
        "current": current,
        "cf_fora_do_catalogo": sweeper.cf_outside_catalog,
        "baselines": {"popularity": stats(("pop",)), "content": stats(("cb",))},
        "collaborative": [],
        "hybrid": [],
    }

    for k in sweeper.ks:
        for lam in sweeper.lambdas:
            row = {"neighbors": k, "lambda": lam, **stats(("cf", k, lam))}
            sse, sae, n = err_acc.get((k, lam), (0.0, 0.0, 0))
            row["rmse"] = round(math.sqrt(sse / n), 4) if n else None
            row["mae"] = round(sae / n, 4) if n else None
            row["n_predictions"] = n
            result["collaborative"].append(row)

    hy_keys = [c for c in combos if c[0] == "hy"]
    if i_done and hy_keys:
        best_key = max(hy_keys, key=lambda c: P[row_of[c], :i_done].mean())
        cur_key = ("hy", current["neighbors"], current["lambda"], current["alpha"])
        for key in hy_keys:
            _, k, lam, alpha = key
            row = {"neighbors": k, "lambda": lam, "alpha": alpha, **stats(key)}
            for label, ref in (("best", best_key), ("current", cur_key)):
                if ref in row_of:
                    d = P[row_of[key], :i_done].astype(np.float64) - P[row_of[ref], :i_done]
                    se = float(d.std(ddof=1) / math.sqrt(i_done)) if i_done > 1 else 0.0
                    row[f"delta_vs_{label}"] = round(float(d.mean()), 4)
                    row[f"ci95_vs_{label}"] = round(1.96 * se, 4)
            result["hybrid"].append(row)
        result["hybrid"].sort(key=lambda r: r["precision_at_k"], reverse=True)
        result["best_hybrid"] = {"neighbors": best_key[1], "lambda": best_key[2], "alpha": best_key[3]}
    return result


def format_report(result: dict) -> str:
    k = result["top_n"]
    cur = result["current"]
    L = [
        "=" * 96,
        ("VARREDURA k × λ × α PARCIAL " if result["partial"] else "VARREDURA k × λ × α ")
        + f"— top-{k}, usuários {result['users_processed']:,}/{result['users_total_planned']:,}, μ={result['global_mean']}",
        "=" * 96,
        f"Atual em produção: k={cur['neighbors']}, λ={cur['lambda']}, α={cur['alpha']}",
        "",
        "Referências (não dependem de k, λ, α):",
    ]
    for name, b in result["baselines"].items():
        L.append(f"  {name:<11} P@{k}={b['precision_at_k']}  R@{k}={b['recall_at_k']}  cobertura={b['coverage']}  Given-N P@{k}={b['given_n_precision_at_k']}")

    L += ["", "Colaborativo puro (k × λ):",
          f"  {'k':<5}{'λ':<6}{'P@'+str(k):<9}{'R@'+str(k):<9}{'cobert.':<9}{'RMSE':<8}{'MAE':<8}{'n_pred':<10}{'GivenN P@'+str(k):<10}"]
    for r in result["collaborative"]:
        L.append(f"  {r['neighbors']:<5}{r['lambda']:<6}{str(r['precision_at_k']):<9}{str(r['recall_at_k']):<9}{str(r['coverage']):<9}"
                 f"{str(r['rmse']):<8}{str(r['mae']):<8}{r['n_predictions']:<10}{str(r['given_n_precision_at_k']):<10}")

    hy = result["hybrid"]
    if hy:
        L += ["", f"Híbrido — 15 melhores por P@{k} (Δ vs melhor = diferença pareada ± IC95%):",
              f"  {'k':<5}{'λ':<6}{'α':<6}{'P@'+str(k):<9}{'R@'+str(k):<9}{'cobert.':<9}{'GivenN P@'+str(k):<12}{'Δ vs melhor':<18}"]
        for r in hy[:15]:
            d = f"{r.get('delta_vs_best', 0):+.4f} ±{r.get('ci95_vs_best', 0):.4f}"
            tag = "  <- atual" if (r["neighbors"], r["lambda"], r["alpha"]) == (cur["neighbors"], cur["lambda"], cur["alpha"]) else ""
            L.append(f"  {r['neighbors']:<5}{r['lambda']:<6}{r['alpha']:<6}{str(r['precision_at_k']):<9}{str(r['recall_at_k']):<9}"
                     f"{str(r['coverage']):<9}{str(r['given_n_precision_at_k']):<12}{d:<18}{tag}")

        cur_row = next((r for r in hy if (r["neighbors"], r["lambda"], r["alpha"]) == (cur["neighbors"], cur["lambda"], cur["alpha"])), None)
        if cur_row:
            L.append(f"\n  Atual (k={cur['neighbors']}, λ={cur['lambda']}, α={cur['alpha']}): P@{k}={cur_row['precision_at_k']} "
                     f"| Δ vs melhor {cur_row.get('delta_vs_best', 0):+.4f} ±{cur_row.get('ci95_vs_best', 0):.4f}")

        L += ["", f"Melhor α por (k, λ) — P@{k} do híbrido:", "  " + f"{'k \\ λ':<8}" + "".join(f"{lam:<16}" for lam in result["grid"]["lambda"])]
        for kk in result["grid"]["neighbors"]:
            cells = []
            for lam in result["grid"]["lambda"]:
                cand = [r for r in hy if r["neighbors"] == kk and r["lambda"] == lam]
                b = max(cand, key=lambda r: r["precision_at_k"]) if cand else None
                cells.append(f"α={b['alpha']} {b['precision_at_k']}" if b else "-")
            L.append("  " + f"{kk:<8}" + "".join(f"{c:<16}" for c in cells))

        L += ["", "Leitura: combinações cujo Δ vs melhor tem IC95% que inclui 0 são estatisticamente indistinguíveis do melhor;",
              "entre elas, prefira a mais simples (menor k, λ e α mais próximos do atual)."]
    if result["cf_fora_do_catalogo"]:
        L.append(f"\nAviso: {result['cf_fora_do_catalogo']} previsões do colaborativo eram de filmes fora da coleção movies (ignorados no híbrido vetorizado).")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Laço principal
# ---------------------------------------------------------------------------

async def sweep(eval_db, train, test, sweeper_args, top_n, synthetic_cold_users, checkpoint_path, checkpoint_every, verify_n, seed):
    print("[sweep] Construindo motor colaborativo — engine.startup()...", flush=True)
    await engine.startup(eval_db)
    print("[sweep] Construindo motor de conteúdo — content.startup()...", flush=True)
    await content.startup(eval_db)
    print("[sweep] Construindo motor de popularidade — popularity.startup()...", flush=True)
    await popularity.startup(eval_db)

    sweeper = Sweeper(eval_db, *sweeper_args, top_n)
    original_damping = getattr(settings, "cf_damping", 1.0)
    current = {"neighbors": settings.rec_k_neighbors, "lambda": original_damping, "alpha": settings.hybrid_alpha}

    test_users = [u for u in test if u in train]
    n_users = len(test_users)

    if verify_n:
        rng = random.Random(seed)
        sample = rng.sample(test_users, min(verify_n, n_users))
        ok = await verify(sweeper, train, test, sample, original_damping)
        sweeper.cf_outside_catalog = 0
        if not ok:
            print("[sweep] Abortando: a vetorização não bate com a produção.", flush=True)
            return None

    combos = sweeper.combos()
    row_of = {c: i for i, c in enumerate(combos)}
    P = np.zeros((len(combos), n_users), dtype=np.float32)
    R = np.zeros((len(combos), n_users), dtype=np.float32)
    rec_sets = {c: set() for c in combos}
    err_acc: dict[tuple, list] = defaultdict(lambda: [0.0, 0.0, 0])
    given_n = np.zeros(n_users, dtype=bool)
    total_movies = len(content.state.movie_ids)

    print(f"[sweep] {n_users:,} usuários × {len(combos)} combinações "
          f"(k={sweeper.ks}, λ={sweeper.lambdas}, α={sweeper.alphas}).", flush=True)

    def _result(i_done: int, partial: bool) -> dict:
        eacc = {key: tuple(v) for key, v in err_acc.items()}
        res = _build_result(sweeper, combos, row_of, P, R, rec_sets, eacc, given_n, i_done, n_users, total_movies, partial, current)
        if checkpoint_path:
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump(res, f, ensure_ascii=False, indent=2)
        return res

    t0 = time.perf_counter()
    i = 0
    done = 0
    try:
        for i, uid in enumerate(test_users):
            seen = set(train[uid])
            relevant = {m for m, r in test[uid].items() if r >= RELEVANCE_THRESHOLD}
            given_n[i] = uid in synthetic_cold_users

            recs, err = await sweeper.run(uid, seen, test[uid])
            n_rel = len(relevant)
            for key, ids in recs.items():
                hits = len(set(ids) & relevant)
                r = row_of[key]
                P[r, i] = hits / top_n
                R[r, i] = hits / n_rel if n_rel else 0.0
                rec_sets[key].update(ids)
            for key, (sse, sae, n) in err.items():
                a = err_acc[key]
                a[0] += sse; a[1] += sae; a[2] += n
            done = i + 1

            if done % 500 == 0 or done == n_users:
                el = time.perf_counter() - t0
                eta = el / done * (n_users - done)
                print(f"[sweep] {done:,}/{n_users:,} usuários ({el/60:.1f} min, faltam ~{eta/60:.1f} min)...", flush=True)
            if checkpoint_path and done % checkpoint_every == 0:
                _result(done, True)
                print(f"[sweep] Checkpoint salvo em '{checkpoint_path}'.", flush=True)
    except KeyboardInterrupt:
        print(f"\n[sweep] Interrompido em {done:,}/{n_users:,}. Salvando o parcial...", flush=True)
        return _result(done, True)

    return _result(n_users, False)


def _parse_list(text: str, cast):
    return [cast(x.strip()) for x in text.split(",") if x.strip()]


async def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mongodb-url", default=settings.mongodb_url)
    parser.add_argument("--mongodb-db", default=settings.mongodb_db)
    parser.add_argument("--k", type=int, default=settings.rec_top_n, help="Tamanho do top-N avaliado (default: rec_top_n).")
    parser.add_argument("--neighbors", default="20,50,100", help="Valores de k (nº de vizinhos), separados por vírgula.")
    parser.add_argument("--lambdas", default="0,1,2,3", help="Valores de λ (damping); 0 = comportamento antigo.")
    parser.add_argument("--alphas", default="0.3,0.4,0.5,0.6,0.8,0.9", help="Valores de α (peso do colaborativo no híbrido).")
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--sample-users", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-cold-fraction", type=float, default=0.0)
    parser.add_argument("--synthetic-cold-given-n", type=int, default=3)
    parser.add_argument("--verify", type=int, default=0, help="Confronta N usuários com hybrid.recommend()/engine.recommend() antes de varrer.")
    parser.add_argument("--output", default=None, help="Prefixo — salva <output>.json e <output>.txt")
    parser.add_argument("--checkpoint-path", default="lambda_k_sweep_checkpoint.json")
    parser.add_argument("--checkpoint-every", type=int, default=2000)
    parser.add_argument("--no-checkpoint", action="store_true")
    args = parser.parse_args()

    neighbors = _parse_list(args.neighbors, int)
    lambdas = _parse_list(args.lambdas, float)
    alphas = [round(a, 4) for a in _parse_list(args.alphas, float)]
    random.seed(args.seed)

    # isola o cache em disco do colaborativo — NUNCA aponta pro .rec_cache de produção
    tmp_cache_dir = tempfile.mkdtemp(prefix="eval_rec_cache_")
    settings.cache_dir = tmp_cache_dir
    settings.delta_path = str(Path(tmp_cache_dir) / "delta.jsonl")

    client = AsyncIOMotorClient(args.mongodb_url)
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
    print(f"[sweep] Split: {sum(len(r) for r in train.values()):,} treino, {sum(len(r) for r in test.values()):,} teste.", flush=True)

    synthetic_cold_users = base.apply_synthetic_cold_start(
        train, test, args.synthetic_cold_fraction, args.synthetic_cold_given_n, seed=args.seed
    )
    if synthetic_cold_users:
        print(f"[sweep] Cold-start sintético: {len(synthetic_cold_users):,} usuários truncados.", flush=True)

    train_collection = await base.materialize_train_collection(real_db, train)
    eval_db = base.EvalDB(real_db, train_collection)
    checkpoint_path = None if args.no_checkpoint else args.checkpoint_path

    try:
        result = await sweep(
            eval_db, train, test, (neighbors, lambdas, alphas), args.k, synthetic_cold_users,
            checkpoint_path, args.checkpoint_every, args.verify, args.seed,
        )
    finally:
        print(f"[sweep] Removendo coleção temporária '{train_collection.name}'...", flush=True)
        await train_collection.drop()
        shutil.rmtree(tmp_cache_dir, ignore_errors=True)
        client.close()

    if result is None:
        return
    report = format_report(result)
    print("\n" + report)
    if args.output:
        with open(f"{args.output}.json", "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        with open(f"{args.output}.txt", "w", encoding="utf-8") as f:
            f.write(report + "\n")
        print(f"\n[sweep] Salvo em {args.output}.json e {args.output}.txt", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
