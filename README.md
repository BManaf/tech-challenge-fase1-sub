# Previsão de preços de imóveis com regressão

Tech Challenge — **IA para Devs (IADT) · Fase 1 · Substitutiva**
**Autora:** Bruna Manaf · **RM:** _[preencher]_

Modelos de regressão que preveem o preço de imóveis a partir de localização, tamanho, número de cômodos e quartos, idade e renda da região. O projeto inclui análise exploratória guiada por perguntas, pré-processamento, comparação de quatro modelos e validação estatística (p-valores e intervalos de confiança).

🎥 **Vídeo de apresentação:** _[cole aqui o link do YouTube]_

---

## Resultados principais

| Modelo | MAE (US$) | RMSE (US$) | R² no teste | IC 95% do R²¹ | R² em regiões novas² |
|---|---:|---:|---:|---|---:|
| **Random Forest** | **29.119** | **42.950** | **0,802** | 0,769 – 0,827 | **0,635** |
| KNN (k = 15, ponderado pela distância) | 35.031 | 50.709 | 0,723 | 0,681 – 0,763 | 0,588 |
| Árvore de Regressão (profundidade 15, folhas ≥ 20) | 35.914 | 52.060 | 0,708 | 0,669 – 0,741 | 0,531 |
| Regressão Linear | 42.300 | 57.854 | 0,640 | 0,591 – 0,683 | 0,588 |

¹ *bootstrap* por região · ² validação cruzada espacial: o modelo é avaliado em regiões inteiras que não viu no treino

- A **Random Forest** é o melhor modelo, com diferença **estatisticamente significativa** sobre os demais: o IC 95% da diferença de RMSE não contém zero e o teste de Wilcoxon pareado dá p < 0,001.
- **Renda mediana** e **localização** são as variáveis mais importantes.
- **Em regiões novas o desempenho cai:** o R² da Random Forest vai de 0,79 para 0,63, e todos os modelos deixam padrão geográfico nos erros (I de Moran, p = 0,001).
- **Regressão linear (OLS):** o teste F dá p < 0,001. Com erros-padrão comuns, 10 de 11 variáveis são significativas. Com erros agrupados por região, que corrigem a dependência entre quarteirões vizinhos, ficam **9 de 11**: `NEAR BAY` perde a significância. Os diagnósticos mostram heterocedasticidade, resíduos não normais, dependência espacial e multicolinearidade entre latitude e longitude.
- As previsões são mais confiáveis **entre US$ 100 e 300 mil** (MAPE de 12% a 15%). Acima de US$ 300 mil o modelo subestima de forma sistemática.

## Fonte de dados

**California Housing Prices**: [Kaggle — camnugent/california-housing-prices](https://www.kaggle.com/datasets/camnugent/california-housing-prices). Os dados vêm originalmente de Pace, R. K. & Barry, R. (1997), *Sparse Spatial Autoregressions*, a partir do censo dos EUA de 1990.

São 20.640 quarteirões censitários da Califórnia e 10 colunas. Cada linha é um quarteirão (600 a 3.000 moradores), não um imóvel individual.

| Enunciado | Coluna |
|---|---|
| localização | `longitude`, `latitude`, `ocean_proximity` |
| tamanho / quartos | `total_rooms`, `total_bedrooms` (→ cômodos por domicílio, quartos por cômodo) |
| idade do imóvel | `housing_median_age` |
| preço (alvo) | `median_house_value` |

O arquivo está em `data/housing.csv`. Se ele não existir, o notebook baixa a mesma base de uma cópia pública no GitHub (repositório do livro *Hands-On Machine Learning*, de Aurélien Géron).

## Etapas do projeto

1. **Exploração**: estatísticas descritivas, checagem de consistência lógica, distribuições, mapa de preços e perguntas norteadoras.
2. **Pré-processamento**:
   - remoção de preços censurados (teto de US$ 500.001) e de combinações impossíveis;
   - imputação de `total_bedrooms` por razão, com o critério testado contra a mediana simples;
   - agrupamento da categoria rara `ISLAND`;
   - variáveis por domicílio, *winsorização* de extremos e *one-hot encoding*.
3. **Correlação**: Pearson e Spearman com p-valores, multicolinearidade e seleção de variáveis.
4. **Modelagem**:
   - divisão 80/20 estratificada por renda;
   - Regressão Linear, Árvore de Regressão, KNN e Random Forest em *pipelines* do scikit-learn;
   - hiperparâmetros escolhidos por GridSearchCV (5-fold) e modelo final escolhido pela validação cruzada.
5. **Avaliação**: MAE, RMSE, R², MAPE, gráficos de real × previsto e de resíduos, erro por faixa de preço e importância por permutação.
6. **Robustez**: validação cruzada espacial (60 regiões) e I de Moran dos resíduos.
7. **Validação estatística**:
   - OLS com p-valores e IC 95%, teste F;
   - diagnósticos: Breusch-Pagan, Jarque-Bera, Durbin-Watson, I de Moran e VIF;
   - erros-padrão robustos (HC3) e agrupados por região;
   - cobertura do intervalo de previsão;
   - *bootstrap* por região e teste de Wilcoxon pareado.
8. **Respostas às perguntas norteadoras, conclusões, limitações e melhorias futuras.**

## Estrutura

```
├── previsao_precos_imoveis.ipynb   # notebook com todo o código, gráficos e discussão
├── data/housing.csv                # base de dados
├── figures/                        # gráficos gerados pelo notebook
├── results/                        # tabelas de métricas, comparações e coeficientes (CSV)
├── requirements.txt
└── README.md
```

## Como executar

```bash
git clone <url-do-repositorio>
cd <pasta-do-repositorio>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook previsao_precos_imoveis.ipynb
```

Também roda no **Google Colab**: envie o notebook e a pasta `data/`, ou deixe o notebook baixar a base. A execução completa leva de 4 a 5 minutos; a etapa mais demorada é a busca de hiperparâmetros da Random Forest.

## Tecnologias

Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · statsmodels · SciPy

## Melhorias futuras

- Usar o log do preço como alvo.
- Testar modelos de boosting (XGBoost/LightGBM).
- Criar variáveis geográficas, como a distância até os centros urbanos.
- Escolher hiperparâmetros com validação espacial.
- Tratar a censura dos preços (regressão Tobit).
- Gerar intervalos de previsão para os modelos não lineares.
- Aplicar o projeto a dados brasileiros atuais.
