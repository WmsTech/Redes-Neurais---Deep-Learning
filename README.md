# Classificação de imagens com CNN no CIFAR-10

Experimento em PyTorch para classificar imagens em dez categorias e devolver “Outro” quando a maior saída softmax fica abaixo de um limiar. O trabalho faz parte da disciplina de Inteligência Computacional da Universidade de Brasília.

![Relação entre o limiar de rejeição, a acurácia estrita e o número de imagens rejeitadas](docs/images/limiares-cifar10.png)

Gráfico preparado a partir dos resultados já salvos no notebook, sem executar um novo treinamento.

## A rede implementada

O notebook contém a arquitetura `Net3`: três blocos de convolução, normalização de lote, ReLU e max pooling. As convoluções têm 32, 64 e 128 canais. Depois vêm camadas densas com 512 e 128 unidades, dropout de 50% e a saída de dez classes.

O conjunto é carregado por `torchvision.datasets.CIFAR10`. As imagens RGB de 32 × 32 pixels são normalizadas para a faixa de -1 a 1, com lotes de quatro imagens. O treinamento usa entropia cruzada e SGD com taxa de 0,001 e momentum de 0,9.

**Tecnologias:** Python, PyTorch, torchvision, NumPy e Matplotlib. A tentativa de gerar a matriz de confusão também usa scikit-learn, pandas e seaborn.

## Resultados registrados

A saída salva informa **76% de acurácia nas 10.000 imagens de teste**, com valores por classe entre 60% e 89%. A função de rejeição registra:

| Limiar | Imagens classificadas como “Outro” | Acurácia estrita |
| --- | ---: | ---: |
| 0,4 | 528 de 10.000 | 74,15% |
| 0,7 | 2.523 de 10.000 | 65,20% |
| 0,9 | 4.265 de 10.000 | 53,24% |

“Outro” é uma decisão aplicada depois da classificação, sem treinar uma 11ª classe. Como o teste contém apenas classes conhecidas, cada rejeição entra como erro nessa acurácia. Esses resultados não medem o reconhecimento de objetos desconhecidos fora do CIFAR-10.

## Abrir o experimento

O arquivo principal é [`Ex3_IC_pyTorch.ipynb`](Ex3_IC_pyTorch.ipynb). Ele pode ser lido no GitHub, com as saídas preservadas, ou aberto em um ambiente Jupyter.

Para preparar um ambiente local de CPU no PowerShell:

```powershell
git clone https://github.com/WmsTech/Redes-Neurais---Deep-Learning.git
cd Redes-Neurais---Deep-Learning
python -m venv .venv
.\.venv\Scripts\python -m pip install torch torchvision numpy matplotlib scikit-learn seaborn pandas notebook
.\.venv\Scripts\python -m notebook
```

A célula de carregamento baixa o CIFAR-10 para `data/`. O código atual está configurado para 50 épocas; os logs preservados mostram uma execução até 15 épocas. O tempo depende do equipamento, e os resultados salvos não devem ser atribuídos automaticamente à configuração atual.

### Ajustes necessários antes de executar tudo

O notebook ainda precisa de uma revisão de execução completa. O treino envia o modelo e os lotes para a GPU quando disponível, mas as células seguintes não enviam todos os tensores ao mesmo dispositivo. Além disso, a avaliação não chama `net.eval()`, deixando dropout e normalização de lote em modo de treino.

A última célula termina com `TypeError`: a rede retorna uma tupla, mas o cálculo da matriz de confusão espera um tensor. As métricas acima são registros históricos do arquivo e precisam ser medidas novamente após esses ajustes.

## Proposta e próximos experimentos

O [roteiro da disciplina](redes_convolucionais_roteiro.pdf), do professor Adolfo Bauchspiess, pede a comparação de três topologias, separação de validação, mapas de características e análise da saída “Outro”. A versão presente contém uma arquitetura, treino e teste, além da lógica de rejeição. A comparação completa das três topologias e a matriz de confusão ainda estão pendentes.

O notebook parte do material didático de Adolfo Bauchspiess, com experimentos mantidos por Washington Marinho dos Santos.
