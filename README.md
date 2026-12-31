# Detecção de fraude em cartão de crédito

Modelos de classificação que identificam transações fraudulentas. Notebook: [`deteccao_fraude.ipynb`](deteccao_fraude.ipynb).

Base de dados (lida direto pelo link, não está no repositório): https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv

## O problema

Só cerca de 0,17% das transações são fraude. Um modelo que responde "não é fraude" para tudo teria mais de 99,8% de acurácia sem encontrar nenhuma fraude. Por isso a avaliação usa as métricas da classe de fraude:

- **Recall:** quantas das fraudes reais o modelo encontrou.
- **Precisão:** quantas das transações marcadas eram mesmo fraude.
- **F1:** equilíbrio entre as duas.

## Preparação dos dados

- `Amount` foi transformado com `np.log1p` (`Amount_log`) e a coluna original foi removida.
- Divisão estratificada em treino (60%), validação (20%) e teste (20%).
- Padronização com `StandardScaler` dentro de um `Pipeline`, ajustada só no treino.

## Comparação dos modelos (validação, classe de fraude)

| Modelo | Limiar | Recall | Precisão | F1 | PR AUC |
|---|---|---|---|---|---|
| Regressão Logística | 0,5 | 0,899 | 0,058 | 0,110 | 0,677 |
| Regressão Logística | 0,3 | 0,909 | 0,030 | 0,058 | 0,677 |
| Random Forest | 0,5 | 0,707 | 0,959 | 0,814 | 0,800 |
| Random Forest | 0,3 | 0,758 | 0,904 | 0,824 | 0,800 |
| **XGBoost** | **0,5** | **0,778** | **0,917** | **0,842** | **0,809** |
| XGBoost | 0,3 | 0,778 | 0,865 | 0,819 | 0,809 |
| XGBoost ajustado | 0,5 | 0,808 | 0,777 | 0,792 | 0,807 |
| XGBoost ajustado | 0,3 | 0,808 | 0,571 | 0,669 | 0,807 |

O XGBoost ajustado usa os parâmetros escolhidos pelo `GridSearchCV` com foco em recall (`max_depth=3`, `n_estimators=100`).

## Modelo e limiar escolhidos

**XGBoost sem ajuste, com limiar 0,5**, por ter o melhor F1 na validação. Baixar o limiar para 0,3 não encontrou mais fraudes nesse modelo e reduziu a precisão. O XGBoost ajustado encontra um pouco mais de fraudes, mas gera mais alarmes falsos.

Resultado no teste:

| Recall | Precisão | F1 | Fraudes encontradas | Alarmes falsos |
|---|---|---|---|---|
| 0,816 | 0,889 | 0,851 | 80 de 98 | 10 |

Antes da escolha final, o XGBoost ajustado com limiar 0,3 também foi avaliado no teste (recall 0,867, precisão 0,556, F1 0,677). A troca foi decidida pela tabela de validação.

## O que o SHAP mostrou

- `V14` é a variável mais influente, bem à frente de `V4` e `V12`.
- Valores baixos de `V14`, `V12` e `V10` empurram a decisão para fraude. Em `V4` e `V11`, são os valores altos.
- Na fraude analisada (probabilidade 1,000), os maiores pesos foram `V14` (+5,8), `V4` (+2,08), `V12` (+1,72), `V3` (+1,56) e `V10` (+1,35).

As variáveis `V1` a `V28` passaram por PCA para proteger a privacidade, então não é possível dizer o que representam no mundo real.

## O que mudei em relação à Expert

- Usei um conjunto de validação para escolher modelo e limiar, deixando o teste para o resultado final.
- Fiquei com o limiar 0,5 em vez de 0,3, pelos motivos acima.

## Próximos passos

- Comparar undersampling e oversampling.
- Ampliar a busca de hiperparâmetros, usando PR AUC ou F1 além do recall.
- Criar variáveis de comportamento ao longo do tempo.

## Como executar

Abra o notebook no Google Colab e use **Ambiente de execução > Executar tudo**.
