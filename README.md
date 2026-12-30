# Visualizador de arquitetura DeepCalib

Aplicação Python que carrega um modelo Keras compatível e produz um **diagrama em blocos** da sua arquitetura. O exemplo foi elaborado para uma rede de regressão inspirada no DeepCalib, com extrator InceptionV3 e duas saídas para parâmetros de câmera.

![Exemplo de diagrama da arquitetura](exemplo_arquitetura.png)

## Para que serve

- Documentar visualmente uma arquitetura em relatórios, apresentações e artigos.
- Inspecionar dimensões das camadas, funções de ativação, taxas de dropout e quantidades de parâmetros.
- Apoiar o estudo de modelos que estimam distância focal e distorção de câmera a partir de imagens.

**Este programa apenas visualiza o modelo:** ele não treina a rede, não recebe imagens para fazer previsões e não corrige fotografias. O diagrama é resumido, não uma representação de todas as operações internas.

## Como o diagrama é criado

1. O modelo completo é carregado com `load_model(..., compile=False)`.
2. O script verifica nomes, tipos e conexões da parte final compatível com o modelo utilizado.
3. Dimensões, ativações, taxas de dropout e números de parâmetros são lidos do modelo carregado.
4. O Matplotlib gera um PNG com grupos de camadas, legenda e resumo. Os blocos Mixed 4 a 6 são omitidos apenas no desenho e indicados por uma ligação tracejada.

A parte inicial e o agrupamento dos blocos Inception são representações esquemáticas, específicas desta arquitetura, e não uma reconstrução automática completa do grafo. Modelos com outros nomes ou estruturas podem falhar na validação ou não ser representados corretamente.

## Modelo usado no exemplo

| Característica | Valor observado |
|---|---|
| Entrada | 299 × 299 × 3 |
| Extrator | Blocos Inception Mixed 0 a Mixed 10 |
| Saída do extrator | 8 × 8 × 2048 |
| Flatten | 131.072 unidades |
| Camadas compartilhadas | Dense 120 (sigmoid), Dropout 0,1012, Dense 70 (ReLU), Dropout 0,4925 |
| Saídas | Distância focal e distorção; uma unidade ReLU em cada saída |
| Camadas totais | 318 |
| Parâmetros totais | 37.540.156 |
| Parâmetros treináveis | 37.505.724 |
| Parâmetros não treináveis | 34.432 |

As taxas de dropout na tabela estão arredondadas. Os valores do diagrama são extraídos do arquivo efetivamente fornecido e podem ser diferentes para outros modelos compatíveis. O exemplo não comprova origem dos pesos, dados de treinamento, métricas de desempenho ou pré-treinamento.

## Requisitos

- Python 3.10, versão usada no teste.
- TensorFlow, Keras, Matplotlib e h5py, nas versões especificadas em `requirements.txt`.
- Um arquivo H5 de **modelo Keras completo** compatível. Um arquivo contendo apenas pesos não é suficiente.

O arquivo de modelo **não está incluído** neste repositório. Providencie uma cópia por meio autorizado. Carregue apenas modelos de fontes confiáveis.

## Instalação

Clone o repositório e crie um ambiente virtual:

```powershell
git clone https://github.com/fabianofcn/visualizador-arquitetura-deepcalib.git
cd visualizador-arquitetura-deepcalib
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Em Linux/macOS, use `python3.10 -m venv .venv` e `.venv/bin/python -m pip install -r requirements.txt`.

## Uso

No Windows:

```powershell
.\.venv\Scripts\python.exe .\visualizar_arquitetura.py --model "C:\caminho\para\best_model.h5" --output "arquitetura_gerada.png"
```

Em Linux/macOS:

```bash
.venv/bin/python visualizar_arquitetura.py --model "/caminho/para/best_model.h5" --output "arquitetura_gerada.png"
```

Sem argumentos, o script procura `Downloads/best_model.h5` na pasta do usuário e grava `arquitetura_gerada.png` no diretório atual. A pasta de destino informada com `--output` deve existir; um arquivo com o mesmo nome será sobrescrito. O resumo detalhado do Keras é exibido no terminal.

Para consultar as opções:

```powershell
.\.venv\Scripts\python.exe .\visualizar_arquitetura.py --help
```

## Referência e contexto

O [DeepCalib original](https://github.com/alexvbogdan/DeepCalib) apresenta uma abordagem de calibração intrínseca baseada em aprendizado profundo. Este visualizador é uma aplicação separada para documentar um modelo compatível; não é uma distribuição oficial do projeto original.

Bogdan, O.; Eckstein, V.; Rameau, F.; Bazin, J.-C. “DeepCalib: a deep learning approach for automatic intrinsic calibration of wide field-of-view cameras”. *Proceedings of the 15th ACM SIGGRAPH European Conference on Visual Media Production*, 2018. Consulte o repositório original para referências e detalhes do trabalho.

## Limitações e licença

A aplicação depende da estrutura específica do modelo usado no exemplo e foi testada localmente com o ambiente indicado acima. A interpretação e o uso de resultados de calibração exigem validação própria. Nenhuma licença de distribuição foi definida para este repositório; as bibliotecas e o projeto original possuem seus próprios termos.
