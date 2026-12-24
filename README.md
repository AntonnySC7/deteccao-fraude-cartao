# Detecção de fraude em cartão de crédito

## O problema
Apenas 0.173% das transações são fraude. Responder sempre "normal" daria alta acurácia
sem encontrar nenhuma fraude, por isso a avaliação usa recall, precisão e F1 da classe de fraude.

Base (lida pelo link, não incluída no repositório): https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

## Preparação
- Logaritmo do valor com `np.log1p`.
- Separação estratificada entre treino e teste (30% para teste).
- `StandardScaler` dentro do `Pipeline`, ajustado somente no treino.

## Comparação dos modelos (classe de fraude)
| Modelo | Limiar | Recall | Precisão | F1 |
|---|---|---|---|---|
| Regressão Logística | 0.500 | 0.622 | 0.860 | 0.722 |
| Regressão Logística | 0.300 | 0.655 | 0.795 | 0.719 |
| Random Forest | 0.500 | 0.791 | 0.731 | 0.760 |
| Random Forest | 0.300 | 0.845 | 0.456 | 0.592 |
| XGBoost | 0.500 | 0.791 | 0.893 | 0.839 |
| XGBoost | 0.300 | 0.791 | 0.848 | 0.818 |
| Logística + Undersampling | 0.500 | 0.878 | 0.058 | 0.110 |
| Logística + Undersampling | 0.300 | 0.899 | 0.029 | 0.056 |
| Logística + SMOTE | 0.500 | 0.872 | 0.062 | 0.116 |
| Logística + SMOTE | 0.300 | 0.892 | 0.031 | 0.061 |
| XGBoost ajustado | 0.500 | 0.838 | 0.559 | 0.670 |
| XGBoost ajustado | 0.300 | 0.851 | 0.396 | 0.541 |

## Modelo escolhido
**XGBoost com limiar de decisão 0,5**: recall de 0,791, precisão de 0,893 e F1 de 0,839 na classe de fraude.
No conjunto de teste, ele identificou 117 das 148 fraudes, deixou passar 31 e gerou 14 alarmes falsos.
Foi o maior F1 entre todas as combinações testadas.

## Limiar de decisão
Testei 0,5 e 0,3. No XGBoost, baixar o limiar para 0,3 não encontrou nenhuma fraude a mais (recall de 0,791
nos dois casos) e elevou os alarmes falsos de 14 para 21. Por isso, mantive 0,5.

## Minha interpretação
O XGBoost oferece um bom equilíbrio para a detecção de fraudes: encontra cerca de 79% delas, e cerca de
89% dos alertas são fraudes de fato. Se a prioridade for perder menos fraudes, há alternativas com um custo:

- XGBoost ajustado (limiar 0,5): 124 fraudes encontradas, com 98 alarmes falsos.
- Random Forest (limiar 0,3): 125 fraudes encontradas, com 149 alarmes falsos.
- Logística com undersampling ou SMOTE: recall de até 0,899, mas precisão abaixo de 7%, o que
  geraria milhares de alarmes falsos.

O XGBoost ajustado foi selecionado pelo recall, como pedia o desafio, e por isso ganhou recall e perdeu precisão.
A melhor escolha final depende do custo de uma fraude não detectada em comparação com o de um alarme falso.

## O que o SHAP mostrou
A explicação foi feita sobre o **XGBoost ajustado**, e não sobre o modelo escolhido.

- Maior impacto médio na amostra (fraudes do teste e 500 normais): V14, V4, V10, V12 e V17.
- Na transação de maior risco, o que mais pesou a favor de fraude: V14, V16 e V1.
- V1 a V28 são componentes de PCA e não têm significado de negócio direto.

## O que mudei em relação à Expert
- Padronização depois da divisão, dentro do `Pipeline`, para evitar vazamento.
- Random Forest também em `Pipeline` e avaliado com os dois limiares.
- Comparação entre undersampling e SMOTE, aplicados apenas no treino.
- Busca de hiperparâmetros ampliada com `scale_pos_weight`.
- SHAP calculado com `pred_contribs` do XGBoost.

## Limitação
O limiar e os modelos foram comparados no conjunto de teste, então o resultado final pode ser otimista.

## Como executar
Abra `deteccao_fraude.ipynb` no Google Colab e use "Executar tudo".
