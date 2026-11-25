# Projeto Final: Rede Neural MLP do Zero

**Disciplina:** INE5664 - Aprendizado de Máquina.
**Instituição:** Universidade Federal de Santa Catarina (UFSC).

**Integrantes:**
- João Victor Albanaes ([@joao.victor.albanaes](https://codigos.ufsc.br/joao.victor.albanaes))
- João Pedro Mafioletti D Altoe ([@joao.d.altoe](https://codigos.ufsc.br/joao.d.altoe))

---

## Visão Geral

Este repositório contém uma biblioteca Python desenvolvida inteiramente do zero para a criação, treinamento e avaliação de Redes Neurais Artificiais Multicamadas (MLP, *Multilayer Perceptron*). A única dependência da biblioteca é o **NumPy**: a propagação direta, a retropropagação e o gradiente descendente foram implementados manualmente, sem frameworks de aprendizado de máquina como TensorFlow, PyTorch ou Scikit-learn.

O repositório também traz notebooks de experimentos que aplicam a biblioteca a três tarefas de aprendizado supervisionado e comparam os resultados com o `MLPClassifier`/`MLPRegressor` do Scikit-learn e com outras técnicas estudadas na disciplina. Somente nos notebooks são usadas bibliotecas externas (Scikit-learn, pandas, matplotlib), para carregar dados, calcular métricas e treinar os modelos de comparação.

| Notebook | Tarefa | Dataset |
|---|---|---|
| `notebooks/regressao_problem.ipynb` | Regressão | NVIDIA Stock price (YAHOO Finance) |
| `notebooks/binary_classification_problem.ipynb` | Classificação binária | Stroke Prediction (AVC) |
| `notebooks/multiclass_classification_problem.ipynb` | Classificação multiclasse | Spotify Tracks |


---

## Instalação

É necessário ter o Python 3 instalado. Após clonar o repositório, recomenda-se criar um ambiente virtual (`.venv`). No Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate     # No Windows: .venv\Scripts\activate
```

Em seguida, a partir da raiz do projeto, instale as dependências:

```bash
pip install -r requirements.txt
```

| Pacote | Uso |
|---|---|
| `numpy` | Motor matemático da biblioteca |
| `pandas` | Leitura e manipulação dos datasets (notebooks) |
| `scikit-learn` | Modelos de comparação, divisão dos dados e métricas (notebooks) |
| `matplotlib` | Gráficos (notebooks) |
| `seaborn` | Visualizações estatísticas (notebooks) |

---

## Estrutura do Repositório

```
.
├── src/                          # Código-fonte da biblioteca
│   ├── MLP.py                    # Classe MLP: feedforward, backpropagation, fit e predict
│   ├── layer.py                  # Classe Layer: métodos forward e backward (gradiente descendente)
│   ├── losses.py                 # Funções de custo e suas derivadas
│   ├── weight_initialization.py  # Métodos de inicialização de pesos e vieses
│   └── activations.py            # Funções de ativação e suas derivadas
├── notebooks/                    # Experimentos
├── data/                         # Conjuntos de dados utilizados
└── requirements.txt              # Dependências
```

---

## Exemplo de Uso
Deixamos abaixo um exemplo simples de utilização da biblioteca, para o problema do XOR:

```python
import numpy as np
from MLP import MLP

# Dados: 4 amostras, 2 atributos
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
y = np.array([[0], [1], [1], [0]], dtype=float)

#Criação da rede
mlp = MLP(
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
print(classes)                        # com a rede convergida, esperamos [0 1 1 0]
```

---

## Descrição da API

### `Layer`

Representa uma camada densa da rede.

```python
Layer(n_inputs, n_neurons, weight_initialization, activation)
```

| Parâmetro | Tipo | Descrição |
|---|---|---|
| `n_inputs` | `int` | Número de entradas recebidas pela camada |
| `n_neurons` | `int` | Número de neurônios (saídas) da camada |
| `weight_initialization` | `str` | Inicializador de pesos: `"random"`, `"xavier"` ou `"he"` |
| `activation` | `str` | Nome da função de ativação (ver tabela feita mais abaixo) |

| Método | Descrição |
|---|---|
| `forward(input_)` | Calcula `z = X @ W + b` e a ativação. Entrada 2D `(n_amostras, n_inputs)`, saída `(n_amostras, n_neurons)` |
| `backward(grad_output, learning_rate)` | Calcula os gradientes da camada, atualiza pesos e vieses e devolve o gradiente em relação à entrada |

---

### `MLP`

Gerencia as camadas instanciadas e o treinamento.

```python
MLP(loss, task, epochs, learning_rate, batch_size=None)
```

| Parâmetro | Tipo | Descrição |
|---|---|---|
| `loss` | `str` | Função de custo: `"mse"`, `"bce"` ou `"cce"` |
| `task` | `str` | Tipo de problema: `"regression"`, `"binary"` ou `"multiclass"` (define o `predict`) |
| `epochs` | `int` | Número de épocas de treinamento |
| `learning_rate` | `float` | Taxa de aprendizado do gradiente descendente |
| `batch_size` | `int \| None` | Tamanho do mini-lote; `None` usa o conjunto inteiro a cada atualização |

| Método | Descrição |
|---|---|
| `add_layer(n_inputs, n_neurons, weight_initialization, activation)` | Empilha uma camada. Valida que `n_inputs` coincide com a saída da camada anterior |
| `feedforward(X)` | Propagação direta. Devolve a saída da última camada, `(n_amostras, n_neurons)` |
| `backpropagation(y_true, y_pred)` | Retropropaga o erro, atualiza os parâmetros e devolve o valor da função de custo |
| `fit(X, y)` | Treina por `epochs` épocas, embaralhando as amostras e usando mini-lotes, se acionado. Devolve a lista do custo médio por época |
| `predict(X)` | Previsão final conforme `task`: valores (regressão), 0/1 com limiar 0,5 (binária) ou índice da classe com `argmax` (multiclasse) |

**Formatos esperados de `y`:**

| Tarefa | Neurônios na saída | Ativação da saída | Formato de `y` |
|---|---|---|---|
| Regressão | número de alvos | `linear` | `(n_amostras, n_alvos)` |
| Binária | 1 | `sigmoid` | `(n_amostras, 1)` com 0/1 |
| Multiclasse | número de classes | `softmax` | one-hot `(n_amostras, n_classes)` |

---

### Funções de Ativação (`src/activations.py`)

Cada ativação tem uma função e sua derivada, registradas no dicionário `ACTIVATION_FUNCTIONS`.

| Nome | Fórmula |
|---|---|
| `sigmoid` | 1 / (1 + e⁻ᶻ) |
| `tanh` | tanh(z) |
| `relu` | max(0, z) |
| `leaky_relu` | z se z > 0, αz caso contrário |
| `elu` | z se z > 0, α(eᶻ − 1) caso contrário |
| `softmax` | eᶻⁱ / Σ eᶻʲ (por amostra) |
| `linear` | z |


---

### Funções de Custo (`src/losses.py`)

Cada custo tem uma função e sua derivada em relação às previsões, registradas em `LOSS_FUNCTIONS`. As derivadas já dividem pelo tamanho do lote, portanto o `Layer.backward` não faz essa divisão.

| Nome | Par com | Uso |
|---|---|---|
| `mse` | `linear` | Regressão |
| `bce` | `sigmoid` | Classificação binária |
| `cce` | `softmax` | Classificação multiclasse |

---

### Inicializadores (`src/weight_initialization.py`)

Os vieses são inicializados com zero em todos os métodos.

| Nome | Desvio padrão dos pesos | Indicado para |
|---|---|---|
| `random` | 0,3 por padrão | Testes rápidos |
| `xavier` | √(2 / (n_entradas + n_neurônios)) | Sigmoid, Tanh, Softmax |
| `he` | √(2 / n_entradas) | ReLU, Leaky ReLU, ELU |

---

## Limitações

- **Sem regularização:** não há dropout nem parada antecipada.
- **Sem aceleração por GPU:** tudo roda em CPU via NumPy.
- **Sem salvamento em armazenamento persistente:** não há `save`/`load` dos pesos treinados. Quando reinicia-se o kernel do notebook, por exemplo, é necessário rodar novamente a MLP.
- **Gerador aleatório global:** a reprodutibilidade depende da semente do NumPy, que afeta a inicialização e o embaralhamento.
- **Sem conjunto de validação interno:** a separação em treino, validação e teste é feita nos notebooks.