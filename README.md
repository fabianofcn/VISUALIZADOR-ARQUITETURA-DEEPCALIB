# DEEPCALIB ARCHITECTURE VISUALIZER

A Python application that loads a compatible Keras model and produces a **block diagram** of its architecture. The example uses a DeepCalib-inspired regression network with an InceptionV3 feature extractor and two outputs for camera parameters.

![Example architecture diagram](example_architecture.png)

## Applications

- Document a model architecture in reports, presentations, and research papers.
- Inspect layer dimensions, activation functions, dropout rates, and parameter counts.
- Support the study of models that estimate camera focal length and distortion from images.

**This application only visualizes the model:** it does not train the network, perform image predictions, or correct photographs. The diagram is a summary, not a representation of every internal operation.

## How the diagram is created

1. The complete model is loaded with `load_model(..., compile=False)`.
2. The script checks the names, types, and connections of the relevant final layers.
3. Dimensions, activation functions, dropout rates, and parameter counts are read from the loaded model.
4. Matplotlib generates a PNG with layer groups, a legend, and a summary. Mixed 4 through Mixed 6 are omitted only from the drawing and indicated by a dashed connection.

The initial block and Inception grouping are schematic representations specific to this architecture, not a complete automatic reconstruction of the graph. Models with different names or structures may fail validation or may not be represented correctly.

## Example model

| Characteristic | Observed value |
|---|---|
| Input | 299 × 299 × 3 |
| Feature extractor | Inception blocks Mixed 0 through Mixed 10 |
| Feature extractor output | 8 × 8 × 2048 |
| Flatten | 131,072 units |
| Shared layers | Dense 120 (sigmoid), Dropout 0.1012, Dense 70 (ReLU), Dropout 0.4925 |
| Outputs | Focal length and distortion; one ReLU unit for each output |
| Total layers | 318 |
| Total parameters | 37,540,156 |
| Trainable parameters | 37,505,724 |
| Non-trainable parameters | 34,432 |

Dropout rates in the table are rounded. The diagram reads values from the supplied model, which may differ for other compatible models. The example does not establish the origin of the weights, training data, performance metrics, or pretraining.

## Requirements

- Python 3.10, the version used for testing.
- TensorFlow, Keras, Matplotlib, and h5py, with versions specified in `requirements.txt`.
- A compatible H5 file containing the **complete Keras model**. A file containing only weights is insufficient.

The model file is **not included** in this repository. Obtain an authorized copy and load models only from trusted sources.

## Installation

Clone the repository and create a virtual environment:

```powershell
git clone https://github.com/fabianofcn/VISUALIZADOR-ARQUITETURA-DEEPCALIB.git
cd VISUALIZADOR-ARQUITETURA-DEEPCALIB
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

On Linux/macOS, use `python3.10 -m venv .venv` and `.venv/bin/python -m pip install -r requirements.txt`.

## Usage

On Windows:

```powershell
.\.venv\Scripts\python.exe .\visualize_architecture.py --model "C:\path\to\best_model.h5" --output "generated_architecture.png"
```

On Linux/macOS:

```bash
.venv/bin/python visualize_architecture.py --model "/path/to/best_model.h5" --output "generated_architecture.png"
```

Without arguments, the script looks for `Downloads/best_model.h5` in the user's home directory and writes `generated_architecture.png` in the current directory. The directory specified with `--output` must exist; an existing file with the same name will be overwritten. The detailed Keras summary is printed to the terminal.

To see the options:

```powershell
.\.venv\Scripts\python.exe .\visualize_architecture.py --help
```

## Citation

If you use this visualizer in your work, please cite this repository and credit [fabianofcn on GitHub](https://github.com/fabianofcn):

```bibtex
@misc{fabianofcn_deepcalib_visualizer,
  author       = {{fabianofcn}},
  title        = {DeepCalib Architecture Visualizer},
  howpublished = {\url{https://github.com/fabianofcn/VISUALIZADOR-ARQUITETURA-DEEPCALIB}},
  note         = {GitHub repository}
}
```

When referencing the DeepCalib method, please also cite the original work:

Bogdan, O.; Eckstein, V.; Rameau, F.; Bazin, J.-C. “DeepCalib: a deep learning approach for automatic intrinsic calibration of wide field-of-view cameras”. *Proceedings of the 15th ACM SIGGRAPH European Conference on Visual Media Production*, 2018. See the [original DeepCalib repository](https://github.com/alexvbogdan/DeepCalib) for further references and details.

This visualizer is a separate application for documenting a compatible model; it is not an official distribution of the original project.

## Limitations and license

The application depends on the specific model structure used in the example and was tested locally with the environment described above. Interpreting and using calibration results require independent validation. No distribution license has been specified for this repository; the libraries and original project have their own terms.
