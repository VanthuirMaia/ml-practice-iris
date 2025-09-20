from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

iris = load_iris()
X = iris.data
y = iris.target

print("Tipo do objeto iris:", type(iris))
print("Nome da features:", iris.feature_names)
print("Nome das classes:", iris.target_names)
print("Formato de X:", X.shape) # )150, 4)
print("Alguns rótulos y:", y[:10])


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

print("Treino:", X_train.shape, "Teste:", X_test.shape)

modelo = DecisionTreeClassifier(
    random_state=42, # reprodutível
    max_depth=None, # sem limite (pode sobreajustar)
    min_samples_split=2, #padrão
    min_samples_leaf=1 # padrão
)
modelo.fit(X_train, y_train)

print("Árvore Treinada.")
print("Profundidade da árvore:", modelo.get_depth())
print("Número de folhas:", modelo.get_n_leaves())

y_pred = modelo.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Acurácia: {acc:.3f}")

cm = confusion_matrix(y_test, y_pred)
print("Matriz de Confusão:\n", cm)

print("\nRelatorio de Classificação:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# Previsão em um novo formato

# nova_flor = [[5.0, 3.5, 1.4, 0.2]] # 2D: 1 amostra x 4 features
# pred_idx = modelo.predict(nova_flor)[0]
# print("Classe prevista:", iris.target_names[pred_idx])

amostras = [
    [4.9, 3.4, 1.4, 0.2],
    [5.1, 3.5, 1.5, 0.3],
    [5.0, 3.6, 1.3, 0.2],
    [4.7, 3.2, 1.6, 0.2],
    [6.0, 2.9, 4.5, 1.5],
    [5.9, 3.0, 4.2, 1.4],
    [6.1, 2.8, 4.0, 1.3],
    [6.7, 3.1, 4.4, 1.4],
    [6.5, 3.0, 5.5, 2.0],
    [6.3, 3.3, 6.0, 2.5],
    [7.1, 3.0, 5.9, 2.1],
    [6.7, 3.0, 5.2, 2.3],
    [6.3, 2.8, 5.0, 1.8],
    [6.1, 2.9, 4.9, 1.7],
    [6.4, 2.7, 4.9, 1.8],
]

preds = modelo.predict(amostras)
for i, p in enumerate(preds, 1):
    print(i, "→", iris.target_names[p])

