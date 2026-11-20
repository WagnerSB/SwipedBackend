# Resultados — TCC2

Resultados numéricos e figuras da avaliação do motor de recomendação.
Todos os arquivos foram gerados pelo código deste repositório e podem ser reproduzidos
com os comandos da seção [Como reproduzir](#como-reproduzir).

## Configuração avaliada

| Parâmetro | Valor |
|---|---|
| Base | MovieLens ml-32m (31.869.693 avaliações, catálogo de 85.999 filmes) |
| Usuários avaliados | 200.952 (ao menos 5 avaliações) |
| Split | 80% treino / 20% teste por usuário, semente 42 (5.301.144 avaliações de teste) |
| Relevância | nota >= 4,0 |
| Tamanho da lista | 10 |
| Vizinhos (CF) | 50 |
| Amortecimento (damping) | 80 |
| Peso do colaborativo no híbrido | alpha = 0,7 |
| Cold-start | 10% dos usuários elegíveis com treino truncado em 3 avaliações |

## Estrutura

```
results/
├── final/           execução final na base completa (é a fonte das tabelas do TCC)
├── calibracao/      varreduras de hiperparâmetros (k, lambda, alpha)
├── amostra_20k/     avaliação de referência em 20.000 usuários
├── figura/          figuras em PNG, 300 dpi, prontas para o documento
├── anteriores/      execuções antigas, NÃO usar como resultado do TCC
├── checkpoints/     estado de retomada das execuções (não versionado)
└── logs/            log da varredura de alpha
```

## Conteúdo

### final/

| Arquivo | Conteúdo |
|---|---|
| `resultados_full_v2.txt` | tabela legível: 4 motores, RMSE/MAE e cold-start Given-N |
| `resultados_full_v2.json` | mesmos dados em formato estruturado (fonte das figuras) |

Números principais: Precisão@10 de 0,2158 (híbrido), 0,2081 (colaborativo),
0,0862 (conteúdo) e 0,0592 (popularidade). RMSE 1,0230 e MAE 0,8112 sobre
5.301.144 predições. Cold-start Given-N: 0,0442 (híbrido).

### calibracao/

| Arquivo | Amostra | Grade |
|---|---|---|
| `sweep_3k_v2.*` | 3.000 usuários | lambda 4–120, k 20/50/100/200, alpha 0,5/0,6/0,7 |
| `sweep_10k_v2.*` | 10.000 usuários | lambda 30/50/80, k 20/50, alpha 0,6/0,7 |
| `alpha_sweep_10k_v2.*` | 10.000 usuários | alpha 0,0 a 1,0 (11 valores), k = 50 |

A curva de alpha tem pico em 0,7 (0,2007) e reproduz os motores isolados nas
extremidades (0,0853 em alpha = 0,0 e 0,1886 em alpha = 1,0), o que serve de
conferência da implementação.

### figura/

| Arquivo | Conteúdo |
|---|---|
| `fig_01_precision_recall.png` | Precisão@10 e Revocação@10 das 4 estratégias |
| `fig_02_coverage.png` | cobertura do catálogo por estratégia |
| `fig_03_cold_start.png` | cold-start Given-N (3 avaliações) |
| `fig_04_rmse_mae.png` | RMSE e MAE do motor colaborativo |
| `fig_05_resumo.png` | painel 2x2 com os quatro resultados |
| `fig_06_calibracao.png` | calibração de lambda e k, e de lambda e alpha |
| `fig_07_alpha.png` | curva completa de alpha e cobertura |

As figuras 01, 02 e 03 são as usadas na Seção 8. No documento elas estão
referenciadas como `imgs/fig_0X_*.png`; copie os arquivos para essa pasta.

### anteriores/

Saiu daqui a comparação com o "antes". Estes arquivos vêm de versões anteriores do
motor (sem `cf_damping` e com `k_neighbors = 20`), com métricas de ordem de
grandeza diferente. Servem apenas como registro histórico. Não cite estes números.

### checkpoints/

Estado de retomada (`.state.json`) e checkpoints parciais. Só são úteis se uma
execução for interrompida. Podem ser apagados depois da execução concluída; o
`resultados_full_v2.state.json` tem cerca de 1,6 MB.

## Como reproduzir

A partir da raiz do backend, com o ambiente virtual ativo e `PYTHONIOENCODING=utf-8`
no console do Windows.

```powershell
# execução final na base completa (demorada: 10 a 15 h)
python app\evaluate_models.py --output results\final\resultados_full_v2 `
    --synthetic-cold-fraction 0.1 --synthetic-cold-given-n 3

# varredura de lambda, k e alpha
python app\evaluate_lambda_k_sweep.py --sample-users 3000 --k 10 --neighbors 20,50,100,200 `
    --lambdas 4,6,8,12,20,30,50,80,120 --alphas 0.5,0.6,0.7 `
    --synthetic-cold-fraction 0.1 --synthetic-cold-given-n 3 `
    --output results\calibracao\sweep_3k_v2

python app\evaluate_lambda_k_sweep.py --sample-users 10000 --k 10 --neighbors 20,50 `
    --lambdas 30,50,80 --alphas 0.6,0.7 `
    --output results\calibracao\sweep_10k_v2

# curva de alpha
python app\evaluate_models_alpha.py --sample-users 10000 --k 10 --k-neighbors 50 `
    --alphas 0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0 `
    --synthetic-cold-fraction 0.1 --synthetic-cold-given-n 3 `
    --output results\calibracao\alpha_sweep_10k_v2

# figuras
python scripts\plot_results.py
```

Os scripts gravam `<output>.json` e `<output>.txt` no caminho indicado. Sem
`--output`, os arquivos caem na pasta de onde o comando foi executado.

## Observações

- A cobertura do catálogo depende do número de usuários avaliados. Os valores da
  execução final só são comparáveis entre si, não com os das amostras de 3.000,
  10.000 ou 20.000 usuários.
- Na execução final, a seção de cold-start "natural" do relatório ficou contaminada
  pelo cold-start sintético (os dois conjuntos têm os mesmos 20.095 usuários). Use
  apenas a tabela Given-N.
- O motor de conteúdo usa TF-IDF de gêneros, tags e sinopse, por isso sua cobertura
  é alta e a precisão é baixa em relação ao colaborativo.
