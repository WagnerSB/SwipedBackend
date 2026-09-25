import json
import os
import time
from collections import defaultdict
from pathlib import Path


def _normalize_id(raw) -> int | str:
    """
    userId é misto: int (usuários importados do MovieLens) ou str
    ObjectId (usuários reais, via /auth/signup). Mesma regra usada em
    app/api/recommendations.py._normalize_user_id e app/recommender/index.py:
    dígito -> int, senão -> str, pra bater com o tipo salvo no Mongo e
    em state.base_matrix. movieId nunca precisa disso — filme é sempre
    numérico.
    """
    s = str(raw)
    return int(s) if s.isdigit() else s


class Delta:
    def __init__(self, path: str) -> None:
        self.path = path

    def append(self, ratings: list[dict]) -> int:
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        ts = int(time.time())
        written = 0
        with open(self.path, "a", encoding="utf-8") as f:
            for r in ratings:
                try:
                    f.write(json.dumps({
                        "userId":  _normalize_id(r["userId"]),
                        "movieId": int(r["movieId"]),
                        "rating":  float(r["rating"]),
                        "ts":      int(r.get("timestamp", ts)),
                    }) + "\n")
                    written += 1
                except (KeyError, ValueError):
                    continue
        return written

    def load(self) -> dict[int | str, dict[int, float]]:
        if not os.path.exists(self.path):
            return {}
        latest: dict[tuple[int | str, int], tuple[float, int]] = {}
        with open(self.path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r   = json.loads(line)
                    key = (_normalize_id(r["userId"]), int(r["movieId"]))
                    ts  = int(r.get("ts", 0))
                    if key not in latest or ts > latest[key][1]:
                        latest[key] = (float(r["rating"]), ts)
                except (KeyError, ValueError, json.JSONDecodeError):
                    continue
        matrix: dict[int | str, dict[int, float]] = defaultdict(dict)
        for (uid, mid), (rating, _) in latest.items():
            matrix[uid][mid] = rating
        return dict(matrix)

    def count(self) -> int:
        if not os.path.exists(self.path):
            return 0
        with open(self.path, encoding="utf-8") as f:
            return sum(1 for line in f if line.strip())

    def clear(self) -> None:
        if os.path.exists(self.path):
            os.remove(self.path)