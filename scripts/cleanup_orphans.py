"""
Remove documentos orfaos: ratings / tags / history cujo movieId nao existe
na collection `movies` (_id int).

Uso (a partir da raiz do backend, com a API parada):

    python scripts\\cleanup_orphans.py                     # so conta (dry-run)
    python scripts\\cleanup_orphans.py --apply             # apaga
    python scripts\\cleanup_orphans.py --apply --clean-delta   # apaga + filtra o delta.jsonl

Depois de apagar, reinicie a API. A chave do cache do motor colaborativo e
derivada de (count de ratings, max timestamp), entao o indice e reconstruido
sozinho no proximo startup -- os arquivos idx_* antigos em .rec_cache ficam
orfaos e podem ser apagados.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from pymongo import MongoClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import settings  # noqa: E402

DEFAULT_COLLECTIONS = ("ratings", "tags", "history")


def clean_delta(path: Path, movie_ids: set[int]) -> tuple[int, int]:
    """Remove do delta.jsonl as linhas de filmes que nao existem mais."""
    if not path.exists():
        return 0, 0
    kept, dropped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            movie_id = int(json.loads(line)["movieId"])
        except (KeyError, ValueError, json.JSONDecodeError):
            dropped += 1
            continue
        if movie_id in movie_ids:
            kept.append(line)
        else:
            dropped += 1
    path.write_text("".join(f"{ln}\n" for ln in kept), encoding="utf-8")
    return len(kept), dropped


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Remove ratings/tags/history com movieId inexistente em movies."
    )
    ap.add_argument("--apply", action="store_true", help="apaga de verdade (padrao: so conta)")
    ap.add_argument(
        "--collections",
        default=",".join(DEFAULT_COLLECTIONS),
        help=f"colecoes alvo, separadas por virgula (padrao: {','.join(DEFAULT_COLLECTIONS)})",
    )
    ap.add_argument("--clean-delta", action="store_true", help="tambem filtra .rec_cache/delta.jsonl")
    ap.add_argument("--url", default=settings.mongodb_url)
    ap.add_argument("--db", default=settings.mongodb_db)
    args = ap.parse_args()

    collections = [c.strip() for c in args.collections.split(",") if c.strip()]

    client = MongoClient(args.url, serverSelectionTimeoutMS=10_000)
    db = client[args.db]

    movie_ids = db.movies.distinct("_id")
    print(f"movies: {db.movies.count_documents({})} docs ({len(movie_ids)} _ids distintos)")
    if not movie_ids:
        print("collection movies vazia -- abortando para nao apagar tudo")
        return 1

    total = 0
    for name in collections:
        col = db[name]
        query = {"movieId": {"$nin": movie_ids}}
        orphans = col.count_documents(query)
        total += orphans
        print(f"{name}: {col.count_documents({})} docs | orfaos: {orphans}")
        if not orphans:
            continue
        if args.apply:
            result = col.delete_many(query)
            print(f"  -> apagados: {result.deleted_count}")
        else:
            for doc in col.find(query).limit(3):
                print(f"  exemplo: {doc}")

    if args.clean_delta:
        delta = Path(settings.delta_path)
        kept, dropped = clean_delta(delta, set(movie_ids))
        print(f"delta.jsonl: mantidas {kept} linhas, removidas {dropped}")

    if args.apply:
        print(f"\ntotal apagado: {total}")
        print("Reinicie a API para reconstruir o indice do motor colaborativo.")
    else:
        print("\ndry-run: nada foi apagado. Use --apply para remover.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
