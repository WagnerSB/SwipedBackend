#!/usr/bin/env python
"""Gera as figuras (PNG, 300 dpi) do TCC a partir dos JSONs de avaliacao.

Uso (a partir da raiz do backend):
    python scripts/plot_results.py

Entradas (opcionais, o script pula o que nao existir):
    results/final/resultados_full_v2.json   -> figuras 01-05
    results/calibracao/sweep_3k_v2.json     -> figura 06
    results/calibracao/alpha_sweep_10k_v2.json -> figura 07

Saida: results/figura/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, ScalarFormatter

RAIZ = Path(__file__).resolve().parent.parent
SAIDA = RAIZ / "results" / "figura"

CORES = {
    "popularity": "#9e9e9e",
    "collaborative": "#2c6fbb",
    "content": "#e07b39",
    "hybrid": "#2e8b57",
}
NOMES = {
    "popularity": "Popularidade",
    "collaborative": "Colaborativo",
    "content": "Conteúdo",
    "hybrid": "Híbrido (α=0,7)",
}
ORDEM = ["popularity", "collaborative", "content", "hybrid"]

COR_P = "#1f4e79"
COR_R = "#6baed6"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
})


def _carregar(nome: str) -> dict | None:
    caminho = RAIZ / nome
    if not caminho.exists():
        print(f"[fig] {nome} nao encontrado -- pulando")
        return None
    with caminho.open(encoding="utf-8") as f:
        return json.load(f)

def _num(valor: float, casas: int = 4) -> str:
    """Formata numero com virgula decimal (padrao brasileiro)."""
    return f"{valor:.{casas}f}".replace(".", ",")


def _rotulos(barras, casas: int = 4, sufixo: str = "", horizontal: bool = False) -> list[str]:
    """Rotulos das barras com virgula decimal."""
    valores = [b.get_width() if horizontal else b.get_height() for b in barras]
    return [_num(v, casas) + sufixo for v in valores]


def _virgula(axis) -> None:
    """Aplica virgula decimal apenas em eixos numericos (ScalarFormatter)."""
    if not isinstance(axis.get_major_formatter(), ScalarFormatter):
        return
    axis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v:g}".replace(".", ",")))


def _grid(ax, eixo: str = "y") -> None:
    ax.grid(axis=eixo, color="#b0b0b0", alpha=0.5, linestyle="--", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    _virgula(ax.yaxis)
    _virgula(ax.xaxis)


def _salvar(fig, nome: str) -> None:
    caminho = SAIDA / nome
    fig.savefig(caminho)
    plt.close(fig)
    print(f"[fig] {caminho.name}")


# ---------------------------------------------------------------- figuras 01-04
def fig_precision_recall(dados: dict) -> None:
    modelos = dados["models"]
    p = [modelos[m]["precision_at_k"] for m in ORDEM]
    r = [modelos[m]["recall_at_k"] for m in ORDEM]
    x = np.arange(len(ORDEM))
    w = 0.38

    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    b1 = ax.bar(x - w / 2, p, w, label="Precisão@10", color=COR_P, zorder=3)
    b2 = ax.bar(x + w / 2, r, w, label="Revocação@10", color=COR_R, zorder=3)
    for barras in (b1, b2):
        ax.bar_label(barras, labels=_rotulos(barras), padding=2, fontsize=7.5)

    ax.set_xticks(x, [NOMES[m] for m in ORDEM])
    ax.set_ylim(0, 0.25)
    ax.set_ylabel("valor da métrica")
    ax.set_title(f"Precisão@10 e Revocação@10 por motor ({dados['users_processed']:,} usuários)".replace(",", "."))
    ax.legend(ncol=2, loc="upper left")
    _grid(ax)
    _salvar(fig, "fig_01_precision_recall.png")


def fig_coverage(dados: dict) -> None:
    modelos = dados["models"]
    cob = [modelos[m]["coverage"] * 100 for m in ORDEM]
    y = np.arange(len(ORDEM))

    fig, ax = plt.subplots(figsize=(7.0, 3.0))
    barras = ax.barh(y, cob, color=[CORES[m] for m in ORDEM], height=0.6, zorder=3)
    ax.bar_label(barras, labels=_rotulos(barras, 2, "%", horizontal=True), padding=4, fontsize=8.5)

    ax.set_yticks(y, [NOMES[m] for m in ORDEM])
    ax.invert_yaxis()
    ax.set_xlim(0, max(cob) * 1.22)
    ax.set_xlabel("Cobertura do catálogo (%)")
    ax.set_title("Cobertura do catálogo pelos top-10")
    _grid(ax, "x")
    _salvar(fig, "fig_02_coverage.png")


def fig_cold_start(dados: dict) -> None:
    modelos = dados["models"]
    p = [modelos[m]["given_n_precision_at_k"] for m in ORDEM]
    r = [modelos[m]["given_n_recall_at_k"] for m in ORDEM]
    x = np.arange(len(ORDEM))
    w = 0.38

    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    b1 = ax.bar(x - w / 2, p, w, label="Precisão@10", color=COR_P, zorder=3)
    b2 = ax.bar(x + w / 2, r, w, label="Revocação@10", color=COR_R, zorder=3)
    for barras in (b1, b2):
        ax.bar_label(barras, labels=_rotulos(barras), padding=2, fontsize=7.5)

    ax.set_xticks(x, [NOMES[m] for m in ORDEM])
    ax.set_ylim(0, 0.062)
    ax.set_ylabel("valor da métrica")
    ax.set_title(
        "Cold-start (Given-N = 3 avaliações no treino) — "
        f"n = {dados['synthetic_cold_users']:,} usuários".replace(",", ".")
    )
    ax.legend(ncol=2, loc="upper left")
    _grid(ax)
    _salvar(fig, "fig_03_cold_start.png")


def fig_rmse_mae(dados: dict) -> None:
    valores = [dados["collaborative_rmse"], dados["collaborative_mae"]]
    rotulos = ["RMSE", "MAE"]

    fig, ax = plt.subplots(figsize=(4.6, 3.6))
    barras = ax.bar(rotulos, valores, color=[COR_P, COR_R], width=0.55, zorder=3)
    ax.bar_label(barras, labels=_rotulos(barras), padding=3, fontsize=9)
    ax.set_ylim(0, 1.2)
    ax.set_ylabel("erro (escala 1-5)")
    ax.set_title(
        "Erro de predição do motor colaborativo\n"
        f"({dados['n_rmse_predictions']:,} predições)".replace(",", "."),
        fontsize=10,
    )
    _grid(ax)
    _salvar(fig, "fig_04_rmse_mae.png")


def fig_resumo(dados: dict) -> None:
    modelos = dados["models"]
    x = np.arange(len(ORDEM))
    w = 0.38

    fig, eixos = plt.subplots(2, 2, figsize=(11.0, 7.4))
    ax1, ax2, ax3, ax4 = eixos.flat

    # (a) Precision / Recall
    p = [modelos[m]["precision_at_k"] for m in ORDEM]
    r = [modelos[m]["recall_at_k"] for m in ORDEM]
    b1 = ax1.bar(x - w / 2, p, w, label="Precisão@10", color=COR_P, zorder=3)
    b2 = ax1.bar(x + w / 2, r, w, label="Revocação@10", color=COR_R, zorder=3)
    for barras in (b1, b2):
        ax1.bar_label(barras, labels=_rotulos(barras), padding=2, fontsize=7)
    ax1.set_xticks(x, [NOMES[m] for m in ORDEM], fontsize=8)
    ax1.set_ylim(0, 0.25)
    ax1.set_title("(a) Qualidade da recomendação")
    ax1.legend(ncol=2, loc="upper left", fontsize=7.5)
    _grid(ax1)

    # (b) Cobertura
    cob = [modelos[m]["coverage"] * 100 for m in ORDEM]
    barras = ax2.bar(x, cob, 0.6, color=[CORES[m] for m in ORDEM], zorder=3)
    ax2.bar_label(barras, labels=_rotulos(barras, 2, "%"), padding=2, fontsize=7.5)
    ax2.set_xticks(x, [NOMES[m] for m in ORDEM], fontsize=8)
    ax2.set_ylim(0, max(cob) * 1.25)
    ax2.set_title("(b) Cobertura do catálogo")
    ax2.set_ylabel("%")
    _grid(ax2)

    # (c) Cold-start Given-N
    gp = [modelos[m]["given_n_precision_at_k"] for m in ORDEM]
    gr = [modelos[m]["given_n_recall_at_k"] for m in ORDEM]
    b1 = ax3.bar(x - w / 2, gp, w, label="Precisão@10", color=COR_P, zorder=3)
    b2 = ax3.bar(x + w / 2, gr, w, label="Revocação@10", color=COR_R, zorder=3)
    for barras in (b1, b2):
        ax3.bar_label(barras, labels=_rotulos(barras), padding=2, fontsize=7)
    ax3.set_xticks(x, [NOMES[m] for m in ORDEM], fontsize=8)
    ax3.set_ylim(0, 0.062)
    ax3.set_title("(c) Cold-start (Given-N = 3)")
    ax3.legend(ncol=2, loc="upper left", fontsize=7.5)
    _grid(ax3)

    # (d) RMSE / MAE
    barras = ax4.bar(["RMSE", "MAE"], [dados["collaborative_rmse"], dados["collaborative_mae"]],
                     color=[COR_P, COR_R], width=0.5, zorder=3)
    ax4.bar_label(barras, labels=_rotulos(barras), padding=2, fontsize=8)
    ax4.set_ylim(0, 1.2)
    ax4.set_title("(d) Erro do colaborativo")
    _grid(ax4)

    fig.suptitle(
        "Resultados da base completa "
        f"({dados['users_processed']:,} usuários; k=10, 50 vizinhos, λ=80, α=0,7)".replace(",", "."),
        fontsize=11.5, fontweight="bold", y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    _salvar(fig, "fig_05_resumo.png")


# ------------------------------------------------------------------- figura 06
def fig_sweep_3k(dados: dict) -> None:
    col, hib = dados["collaborative"], dados["hybrid"]
    ks = sorted({c["neighbors"] for c in col})
    lams = sorted({c["lambda"] for c in col})
    cmap = plt.get_cmap("viridis")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))

    for i, k in enumerate(ks):
        ys = [next(c["precision_at_k"] for c in col if c["neighbors"] == k and c["lambda"] == lam) for lam in lams]
        ax1.plot(lams, ys, marker="o", ms=4, lw=1.6, color=cmap(0.12 + 0.24 * i), label=f"k = {k}")
    ax1.set_xscale("log")
    ax1.set_xticks(lams)
    ax1.set_xticklabels([f"{lam:g}" for lam in lams], fontsize=7.5)
    ax1.set_xlabel("λ (damping)")
    ax1.set_ylabel("Precisão@10")
    ax1.set_title("(a) Colaborativo: efeito de λ e k")
    ax1.legend(title="vizinhos", title_fontsize=7.5)
    _grid(ax1)

    alphas = sorted({h["alpha"] for h in hib})
    tons = ["#a9c4e0", "#5b8fd0", "#1f4e79"]
    for cor, a in zip(tons, alphas):
        ys = [
            next(h["precision_at_k"] for h in hib if h["neighbors"] == 50 and h["alpha"] == a and h["lambda"] == lam)
            for lam in lams
        ]
        ax2.plot(lams, ys, marker="s", ms=4, lw=1.6, color=cor, label=f"α = {a:g}".replace(".", ","))
    ax2.set_xscale("log")
    ax2.set_xticks(lams)
    ax2.set_xticklabels([f"{lam:g}" for lam in lams], fontsize=7.5)
    ax2.axvline(80, color="#2e8b57", ls=":", lw=1.2)
    ax2.set_xlabel("λ (damping)")
    ax2.set_ylabel("Precisão@10")
    ax2.set_title("(b) Híbrido (k=50): efeito de λ e α")
    ax2.legend(title="peso do CF", title_fontsize=7.5)
    _grid(ax2)

    escolhido = next(
        h for h in hib if h["neighbors"] == 50 and h["lambda"] == 80.0 and h["alpha"] == max(alphas)
    )
    ax2.plot(escolhido["lambda"], escolhido["precision_at_k"], marker="*", ms=15,
             color="#d62728", zorder=5, label="_nolegend_")
    alpha_rotulo = _num(max(alphas), 1)
    ax2.text(
        0.97, 0.05,
        f"escolhido: k=50, λ=80, α={alpha_rotulo}\n"
        f"Precisão@10 = {_num(escolhido['precision_at_k'])}\n"
        "(λ=120 rende +0,0004: platô)",
        transform=ax2.transAxes, ha="right", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )

    fig.suptitle(
        f"Calibração de hiperparâmetros ({dados['users_processed']:,} usuários)".replace(",", "."),
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _salvar(fig, "fig_06_calibracao.png")


# ------------------------------------------------------------------- figura 07
def fig_alpha_curve(dados: dict) -> None:
    alphas = sorted(dados["alphas"], key=float)
    if len(alphas) < 3:
        print("[fig] alpha sweep com poucos pontos -- pulando figura 07")
        return

    x = [float(a) for a in alphas]
    m = dados["alphas"]
    p = [m[a]["precision_at_k"] for a in alphas]
    r = [m[a]["recall_at_k"] for a in alphas]
    gp = [m[a]["given_n_precision_at_k"] for a in alphas]

    melhor = max(alphas, key=lambda a: m[a]["precision_at_k"])
    xm = float(melhor)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))

    ax1.plot(x, p, marker="o", ms=4.5, lw=1.8, color="#2c6fbb", label="Precisão@10")
    ax1.plot(x, r, marker="s", ms=4, lw=1.6, color="#6baed6", label="Revocação@10")
    ax1.plot(x, gp, marker="^", ms=4, lw=1.4, color="#e07b39", ls="--", label="Given-N Precisão@10")
    ax1.axvline(xm, color="#2e8b57", ls=":", lw=1.3)
    ax1.plot(xm, m[melhor]["precision_at_k"], marker="*", ms=14, color="#d62728", zorder=5)
    ax1.set_xlabel("α  (1,0 = só colaborativo  ·  0,0 = só conteúdo)")
    ax1.set_ylabel("valor da métrica")
    ax1.set_title("(a) Desempenho do híbrido em função de α")
    ax1.set_ylim(0, 0.215)
    ax1.legend(loc="upper left")
    _grid(ax1)
    ax1.text(
        0.97, 0.05,
        f"melhor α = {xm:.1f} (Precisão@10 = {m[melhor]['precision_at_k']:.4f})".replace(".", ","),
        transform=ax1.transAxes, ha="right", va="bottom", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor="#cccccc", alpha=0.9),
    )

    cob = [m[a]["coverage"] * 100 for a in alphas]
    ax2.plot(x, cob, marker="o", ms=4.5, lw=1.8, color="#2e8b57")
    ax2.axvline(xm, color="#2e8b57", ls=":", lw=1.3)
    ax2.set_xlabel("α")
    ax2.set_ylabel("cobertura do catálogo (%)")
    ax2.set_title("(b) Cobertura em função de α")
    _grid(ax2)

    fig.suptitle(
        f"Curva de α (k=10, {dados['k_neighbors']} vizinhos, "
        f"{dados['users_processed']:,} usuários)".replace(",", "."),
        fontsize=11, fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    _salvar(fig, "fig_07_alpha.png")


def main() -> None:
    SAIDA.mkdir(parents=True, exist_ok=True)
    geradas = 0

    full = _carregar("results/final/resultados_full_v2.json")
    if full:
        fig_precision_recall(full)
        fig_coverage(full)
        fig_cold_start(full)
        fig_rmse_mae(full)
        fig_resumo(full)
        geradas += 5

    sweep = _carregar("results/calibracao/sweep_3k_v2.json")
    if sweep:
        fig_sweep_3k(sweep)
        geradas += 1

    alpha = _carregar("results/calibracao/alpha_sweep_10k_v2.json")
    if alpha:
        fig_alpha_curve(alpha)
        geradas += 1

    print(f"[fig] pronto: {geradas} figura(s) em {SAIDA}")


if __name__ == "__main__":
    main()
