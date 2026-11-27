import sys
from pathlib import Path

#Adicionando a raiz do projeot ao caminho do teste. Necessário pra identificação da lib
ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import src

np.random.seed(67)

# Dados: 4 amostras, 2 atributos
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

#Criação da rede
mlp = src.MLP(
    loss="bce",
    task="binary",
    epochs=5000,
    learning_rate=0.5,
    batch_size=None, # None = lote completo
)

#Empilha as camadas desejadas:
mlp.add_layer(2, 4, "xavier", "tanh")       # camada oculta
mlp.add_layer(4, 1, "xavier", "sigmoid")    # camada de saída

#Treinamento
curva_loss = mlp.fit(X, y)

#Previsões
classes = mlp.predict(X)              # Array de respostas

esperado = np.array([0, 1, 1, 0])
assert np.array_equal(classes.flatten(), esperado), f"Esperado {esperado}, mas obteve {classes.flatten()}"

print("Rede acertou as respostas do XOR!")
print(classes)                        # com a rede convergida, esperamos [0 1 1 0]