import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from tensorflow.keras import backend as K
from tensorflow.keras.layers import Concatenate, Dense, Dropout, Flatten
from tensorflow.keras.models import load_model


parser = argparse.ArgumentParser(
    description="Gera um diagrama resumido da arquitetura de um modelo DeepCalib."
)
parser.add_argument(
    "--model",
    type=Path,
    default=Path.home() / "Downloads" / "best_model.h5",
    help="Caminho para o modelo Keras completo em formato H5.",
)
parser.add_argument(
    "--output",
    type=Path,
    default=Path("arquitetura_gerada.png"),
    help="Caminho para o arquivo PNG a gerar.",
)
args = parser.parse_args()
model_path = args.model
output_path = args.output

if not model_path.exists():
    raise FileNotFoundError(f"Modelo nao encontrado: {model_path}")

model = load_model(model_path, compile=False)
model.summary()

mixed_layers = [model.get_layer(f"mixed{i}") for i in range(11)]
if not all(isinstance(layer, Concatenate) for layer in mixed_layers):
    raise ValueError("O modelo nao possui os blocos Inception esperados.")

flatten = model.get_layer("phi-flattened")
head_names = ["dense_3", "dropout_3", "dense_4", "dropout_4"]
head = [model.get_layer(name) for name in head_names]
outputs = [model.get_layer("output_focal"), model.get_layer("output_distortion")]
if (
    not isinstance(flatten, Flatten)
    or not isinstance(head[0], Dense)
    or not isinstance(head[1], Dropout)
    or not isinstance(head[2], Dense)
    or not isinstance(head[3], Dropout)
    or not all(isinstance(layer, Dense) for layer in outputs)
):
    raise ValueError("O modelo nao possui as camadas esperadas para o diagrama.")

chain = [mixed_layers[-1], flatten, *head]
for previous, current in zip(chain, chain[1:]):
    if current.input._keras_history.operation is not previous:
        raise ValueError(f"Conexao inesperada na camada {current.name}.")
if any(layer.input._keras_history.operation is not head[-1] for layer in outputs):
    raise ValueError("As saidas nao estao conectadas a ultima camada compartilhada.")
if len(model.inputs) != 1 or len(model.outputs) != 2 or {
    tensor._keras_history.operation.name for tensor in model.outputs
} != {layer.name for layer in outputs}:
    raise ValueError("O modelo nao possui a entrada e as duas saidas esperadas.")


def shape_text(tensor):
    return " × ".join(str(dim) for dim in tensor.shape[1:])


def panel(ax, x, y, width, height, edge, fill="white", dashed=False):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.25,rounding_size=1",
            linewidth=1.1,
            edgecolor=edge,
            facecolor=fill,
            linestyle="--" if dashed else "-",
        )
    )


def box(ax, x, y, width, height, text, fill, edge, fontsize=8):
    panel(ax, x, y, width, height, edge, fill)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center",
            fontsize=fontsize, color="#172334", linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, dashed=False):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops={"arrowstyle": "-|>", "color": "#424b56", "lw": 1.2,
                    "linestyle": "--" if dashed else "-"},
    )


fig, ax = plt.subplots(figsize=(24, 12))
fig.patch.set_facecolor("white")
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

blue, green, purple, orange, red = "#527bbd", "#66956d", "#9274b5", "#d4a84e", "#d36a6a"
ax.text(35, 95, "EXTRATOR DE CARACTERÍSTICAS: InceptionV3",
        ha="center", fontsize=15, fontweight="bold")
ax.text(81, 95, "REDE NEURAL TOTALMENTE CONECTADA",
        ha="center", fontsize=15, fontweight="bold")
ax.plot([3, 69], [92, 92], color="#838383", lw=1)
ax.plot([71, 98], [92, 92], color="#838383", lw=1)

panel(ax, 10, 52, 18, 34, blue, dashed=True)
panel(ax, 30, 52, 39, 34, green, dashed=True)
panel(ax, 76.5, 52, 16, 34, purple, dashed=True)
ax.text(19, 88, "Bloco inicial", ha="center", color=blue, fontsize=12, fontweight="bold")
ax.text(49.5, 88, "Blocos Inception (Mixed 0 → Mixed 10)",
        ha="center", color="#3e7048", fontsize=12, fontweight="bold")
ax.text(84.5, 88, "Camadas compartilhadas", ha="center", color=purple, fontsize=11, fontweight="bold")

box(ax, 1, 65, 7, 9, f"Entrada\n{shape_text(model.inputs[0])}", "#eef3f8", "#70869f")
box(ax, 11, 64, 5, 11, "Conv × 3\nBN + ReLU", "#c5d6ef", blue)
box(ax, 17, 64, 4, 11, "Max\nPool", "#dddddd", "#777777")
box(ax, 22, 64, 5, 11, "Conv × 2\nBN + ReLU\n+ Pool", "#c5d6ef", blue)
for start, end in [(8, 11), (16, 17), (21, 22), (27, 31)]:
    arrow(ax, start, 69.5, end, 69.5)

indices = [0, 1, 2, 3, 7, 8, 9, 10]
for position, index in enumerate(indices):
    layer = mixed_layers[index]
    x = 31 + position * 4.65
    height, width, channels = layer.output.shape[1:]
    box(ax, x, 64, 4.05, 11, f"Mixed {index}\n{height} × {width}\n× {channels}",
        "#d9ebd8", green, fontsize=7.5)
    if position < len(indices) - 1:
        arrow(ax, x + 4.05, 69.5, x + 4.65, 69.5, dashed=index == 3)
ax.text(51.5, 59, "Mixed 4–6 omitidos apenas na visualização",
        ha="center", fontsize=8, color="#3e7048")
ax.text(49.5, 46, "Extração de características em múltiplas escalas",
        ha="center", fontsize=10, color="#3e7048", fontweight="bold")

box(ax, 69.8, 64, 5.7, 11,
    f"Flatten\n{shape_text(flatten.output)}", "#decfea", purple, fontsize=8)
arrow(ax, 68.2, 69.5, 69.8, 69.5)
arrow(ax, 75.5, 69.5, 77.3, 69.5)

head_colors = [("#f9e3b2", orange), ("#d5e5f7", blue),
               ("#f9e3b2", orange), ("#d5e5f7", blue)]
head_text = [
    f"Dense\n{head[0].units}\n{head[0].activation.__name__}",
    f"Dropout\np={head[1].rate:.4f}",
    f"Dense\n{head[2].units}\n{head[2].activation.__name__}",
    f"Dropout\np={head[3].rate:.4f}",
]
for i, (text, colors) in enumerate(zip(head_text, head_colors)):
    x = 77.3 + i * 3.8
    box(ax, x, 64, 3.4, 11, text, *colors, fontsize=7.5)
    if i < 3:
        arrow(ax, x + 3.4, 69.5, x + 3.8, 69.5)

ax.plot([92.2, 93], [69.5, 69.5], color="#424b56", lw=1.2)
ax.plot([93, 93], [62, 78], color="#424b56", lw=1.2)
for layer, y, title in zip(outputs, [78, 62], ["Distância focal", "Distorção"]):
    arrow(ax, 93, y, 94.2, y)
    box(ax, 94.2, y - 5, 5, 10,
        f"{title}\nDense ({layer.units})\n{layer.activation.__name__}",
        "#f8d7d7", red, fontsize=7.5)

trainable = sum(K.count_params(weight) for weight in model.trainable_weights)
non_trainable = sum(K.count_params(weight) for weight in model.non_trainable_weights)
panel(ax, 2, 5, 27, 32, "#9a9a9a")
panel(ax, 31, 5, 38, 32, "#9a9a9a")
panel(ax, 71, 5, 27, 32, "#9a9a9a")
ax.text(15.5, 33, "LEGENDA", ha="center", fontsize=12, fontweight="bold")
ax.text(50, 33, "RESUMO DA ARQUITETURA", ha="center", fontsize=12, fontweight="bold")
ax.text(84.5, 33, "INFORMAÇÕES", ha="center", fontsize=12, fontweight="bold")

legend = [
    ("#c5d6ef", blue, "Convolução + normalização + ReLU"),
    ("#dddddd", "#777777", "Max pooling"),
    ("#d9ebd8", green, "Bloco Inception"),
    ("#decfea", purple, "Flatten"),
    ("#f9e3b2", orange, "Dense"),
    ("#d5e5f7", blue, "Dropout"),
    ("#f8d7d7", red, "Saída de regressão"),
]
for i, (fill, edge, text) in enumerate(legend):
    y = 28.5 - i * 3.2
    panel(ax, 4, y - 1, 2.2, 2, edge, fill)
    ax.text(7, y, text, va="center", fontsize=9)

summary = [
    f"Camadas totais: {len(model.layers):,}",
    f"Parâmetros totais: {model.count_params():,}",
    f"Parâmetros treináveis: {trainable:,}",
    f"Parâmetros não treináveis: {non_trainable:,}",
    f"Entrada: {shape_text(model.inputs[0])}",
    f"Saída do extrator: {shape_text(mixed_layers[-1].output)}",
    f"Flatten: {shape_text(flatten.output)} unidades",
]
for i, text in enumerate(summary):
    ax.text(33, 28.5 - i * 3.2, f"• {text}", va="center", fontsize=9.5)

info = [
    "Regressão de parâmetros de câmera",
    "Duas saídas compartilhando o mesmo extrator",
    f"Distância focal: {outputs[0].activation.__name__}",
    f"Distorção: {outputs[1].activation.__name__}",
    "Diagrama resumido; não mostra todas as camadas.",
    "Dados extraídos do modelo carregado.",
]
for i, text in enumerate(info):
    ax.text(73, 28.5 - i * 3.4, f"• {text}", va="center", fontsize=9)

fig.savefig(output_path, dpi=200, facecolor="white", bbox_inches="tight")
plt.close(fig)
print(f"Imagem da arquitetura salva como: {output_path}")
