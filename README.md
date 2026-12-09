# Lung Disease Classification from Chest X-rays

A final-year AI/ML lab project comparing a small CNN baseline with
ImageNet-pretrained ResNet18, DenseNet121, and EfficientNet-B0 models. It uses
PyTorch and `torchvision.datasets.ImageFolder` to discover class folders.

> **Educational use only. Not a medical diagnosis.** This project is not
> validated for clinical use and must not be used to guide medical decisions.

## Project layout

```text
app/streamlit_app.py
src/config.py
src/dataset.py
src/models.py
src/train.py
src/evaluate.py
src/gradcam.py
src/compare_models.py
src/utils.py
prepare_data.py
requirements.txt
outputs/                 # created automatically by training/evaluation
```

## Setup

Use Python 3.10 or newer and a virtual environment. On Windows Command Prompt:

```cmd
venv\Scripts\activate.bat
pip install -r requirements.txt
```

The project uses the four classes distributed with the Kaggle COVID-19
Radiography Database: `COVID`, `Normal`, `Lung_Opacity`, and `Viral Pneumonia`.
Obtain Kaggle API credentials by signing in at
[kaggle.com](https://www.kaggle.com/), opening **Settings** → **API** → **Create
New Token**, and saving the downloaded `kaggle.json` to
`%USERPROFILE%\.kaggle\kaggle.json`. Keep the credentials private. Then run:

```cmd
pip install kaggle
kaggle datasets download -d tawsifurrahman/covid19-radiography-database
mkdir raw
tar -xf covid19-radiography-database.zip -C raw
python prepare_data.py
```

`prepare_data.py` copies only image files from each class's `images` folder
into `data\<CLASS>\`; masks and unrelated files are not included. It prints
the number of copied images per class.

## Train and evaluate

The train/validation/test split is stratified 70/15/15 with a fixed seed. Its
indices are stored at `outputs/splits/split_indices.npz` and reused for later
runs. To change the dataset, remove this split file before training again.
Training automatically selects CUDA when available and otherwise CPU. The
default batch size is 32 on CUDA and 16 on CPU.

```cmd
python src\train.py --model resnet18 --epochs 2
python src\train.py --model resnet18 --epochs 10 --lr 0.0001 --batch_size 16
python src\evaluate.py --model resnet18
python src\gradcam.py --model resnet18
python src\compare_models.py
streamlit run app\streamlit_app.py
```

Supported model names are `baseline`, `resnet18`, `densenet121`, and
`efficientnet_b0`. The transfer-learning models use pretrained ImageNet
weights, which may need to download the first time they are created.
Training uses class-weighted cross entropy, training-only augmentation
(horizontal flip, small rotation, and brightness/contrast jitter), a
validation-loss learning-rate scheduler, and early stopping.

## Outputs

- Best checkpoints: `outputs/checkpoints/`
- Saved split indices: `outputs/splits/split_indices.npz`
- Training loss/accuracy plots: `outputs/plots/`
- Per-class classification report CSV: `outputs/<MODEL>_classification_report.csv`
- Confusion matrix PNG: `outputs/<MODEL>_confusion_matrix.png`
- Correct and misclassified test-image Grad-CAM overlays:
  `outputs/gradcam/<MODEL>/`
- Model comparison CSV and chart: `outputs/model_comparison.csv` and
  `outputs/model_comparison.png`

## Results

| Model | Test accuracy | Macro ROC-AUC | Per-class recall |
|---|---:|---:|---|
| To be completed after running the experiments | — | — | — |

Report measured test-set results from the generated evaluation reports. Do not
present placeholder values as experimental results.

## Limitations

- Results depend on this dataset, its class balance, image sources, and the
  particular train/validation/test split; they do not establish clinical
  performance or generalization to other hospitals or scanners.
- Images from the same patient may occur in multiple splits if the dataset
  does not provide patient-level grouping, which can inflate test performance.
- Image-level labels and dataset annotations may contain noise or bias.
- ImageNet transfer learning, Grad-CAM, and high accuracy do not establish
  causal explanations, calibration, fairness, or diagnostic safety.
- Small datasets, compute limits, and a short run may not identify optimal
  hyperparameters. Pretrained weights and full Grad-CAM exports require
  network access and storage.

## Future work

- Use patient-level splitting and test on an independent external dataset.
- Add calibration, subgroup/fairness analysis, and confidence intervals.
- Tune hyperparameters with a validation-only protocol and repeat with
  multiple seeds.
- Review Grad-CAM examples with domain experts and evaluate explanations
  quantitatively.
- Document dataset provenance, licensing, and responsible-use constraints.

## Author
**vishal ray**
Educational project, not for clinical use
