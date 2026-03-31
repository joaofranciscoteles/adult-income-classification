# 🧠 Inteligência Computacional

## Classificação de Renda com Machine Learning (Adult Dataset)

------------------------------------------------------------------------

## 📌 Descrição do Projeto

Este projeto tem como objetivo prever se um indivíduo possui renda anual
maior que 50 mil dólares (\>\$50K) utilizando técnicas de aprendizado de
máquina.

Foi utilizada a base de dados Adult (UCI Machine Learning Repository),
aplicando etapas de pré-processamento, treinamento de modelos e
avaliação de desempenho.

------------------------------------------------------------------------

## 📊 Base de Dados

-   Nome: Adult Dataset\
-   Fonte: UCI Machine Learning Repository\
-   Tarefa: Classificação binária

------------------------------------------------------------------------

## ⚙️ Etapas do Projeto

### 1. Análise Exploratória

-   Visualização dos dados
-   Verificação de tipos
-   Distribuição da variável alvo

### 2. Pré-processamento

-   Remoção de valores ausentes
-   Codificação da variável alvo
-   One-Hot Encoding
-   Normalização
-   Divisão treino/teste

### 3. Metodologia Experimental

-   Validação cruzada (Stratified K-Fold)
-   Treinamento no conjunto de treino
-   Avaliação no teste

### 4. Modelos

-   Regressão Logística
-   Random Forest

### 5. Métricas

-   Acurácia
-   Precisão
-   Recall
-   F1-score
-   ROC-AUC

------------------------------------------------------------------------

## ▶️ Como Executar

pip install -r requirements.txt\
python src/main.py

------------------------------------------------------------------------

## 📁 Estrutura

projeto_ic/ │ ├── data/ ├── src/ ├── reports/ ├── requirements.txt └──
README.md

------------------------------------------------------------------------

## 👨‍💻 Autor

João Francisco Teles da Silva
