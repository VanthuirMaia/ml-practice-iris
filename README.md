# 🌱 Primeiros Passos em Machine Learning

Este repositório marca a **minha primeira experiência prática com Machine Learning (ML)**.  
O objetivo não foi criar o modelo mais avançado, mas sim **entender cada etapa do processo** — do carregamento dos dados até a avaliação do modelo.

---

## 🚀 Objetivo

- Explorar o ciclo completo de ML em um problema simples e clássico.
- Aprender a **separar treino e teste**, **treinar um modelo** e **avaliar métricas de desempenho**.
- Testar previsões em **novos exemplos manuais**.
- Ganhar confiança para aplicar o mesmo fluxo em problemas reais (como qualidade de leite, ERP ou manutenção de equipamentos).

---

## 📊 Dataset Utilizado

- **Iris Dataset** — fornecido pelo `scikit-learn`.
- Contém **150 amostras de flores**, cada uma descrita por 4 medidas:
  - Comprimento da sépala (`sepal length`)
  - Largura da sépala (`sepal width`)
  - Comprimento da pétala (`petal length`)
  - Largura da pétala (`petal width`)
- Classes (espécies):
  - `setosa`
  - `versicolor`
  - `virginica`

---

## 🧠 Modelo Treinado

- **Algoritmo:** `DecisionTreeClassifier` (Árvore de Decisão)
- **Divisão:** 70% treino / 30% teste
- **Random State:** 42 (para reprodutibilidade)
- **Estratificação:** utilizada para manter equilíbrio das classes

---

## 📈 Resultados

- **Acurácia geral:** ~93%
- **Matriz de confusão:**
  - Erros ocorreram apenas na distinção entre _versicolor_ e _virginica_.
  - A classe _setosa_ foi identificada com 100% de precisão.
- **Relatório de classificação:**
  - F1-score médio de 0.93
  - Forte desempenho em todas as classes

---

## 🔮 Previsões em Novos Exemplos

Além da avaliação com o conjunto de teste, foram criadas **amostras manuais** para verificar a capacidade do modelo em classificar novos dados.  
O modelo retornou previsões coerentes com os padrões esperados, mas mostrou **dúvidas em casos de fronteira** (versicolor ↔ virginica), reforçando a importância de explorar outros algoritmos em futuros testes.

---

## 🛠️ Como Reproduzir

1. Criar e ativar um ambiente virtual:

   ```bash
   python -m venv venv
   source venv/bin/activate   # Linux/Mac
   venv\Scripts\activate      # Windows
   ```

2. Instalar dependências:

   ```bash
   pip install -r requirements.txt
   ```

3. Executar o script:
   ```bash
   python iris_decision_tree.py
   ```

---

## 🎯 Próximos Passos

- Visualizar a árvore de decisão em forma gráfica.
- Experimentar outros algoritmos (ex.: RandomForest, KNN, SVM).
- Adaptar o fluxo para datasets reais (qualidade do leite, ERP, manutenção).
- Trabalhar melhor **engenharia de features** e **interpretação de resultados**.

---

## ✨ Reflexão Pessoal

Este projeto não é sobre “performance” ou “inovação” ainda, mas sim sobre **construir a base do conhecimento em ML**.  
Cada linha de código foi digitada manualmente, entendida e discutida, para que o aprendizado fosse **consciente**.

É o **primeiro degrau** em uma jornada maior rumo a aplicações reais de dados e inteligência artificial.
