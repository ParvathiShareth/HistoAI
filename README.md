# HistoAI
### Deep Learning-Based Histopathology Image Classification Using PCam

**HistoAI** is a research-oriented deep learning project for binary histopathology image classification using the PatchCamelyon (PCam) dataset.

The project focuses on developing a reproducible and computationally efficient deep learning workflow for histopathology image classification using PyTorch, with model evaluation and Grad-CAM-based visual explainability.

> **Project Status: Work in Progress**
>
> Initial CNN development, exploratory data analysis, preliminary subset-based evaluation, and Grad-CAM explainability implementation have been completed. Full-dataset evaluation, architecture comparisons, and further model optimization remain in progress.

---

## 1. Project Overview

Histopathology image analysis plays an important role in cancer diagnosis. Deep learning approaches can assist in identifying tissue patterns associated with metastatic disease.

HistoAI explores the application of convolutional neural networks to automated classification of histopathology image patches.

### Objectives

- Develop a custom CNN for histopathology image classification.
- Implement memory-efficient loading of large HDF5 datasets.
- Establish a reproducible model training and evaluation workflow.
- Assess model performance using multiple classification metrics.
- Integrate Grad-CAM for visual interpretation of model predictions.
- Investigate additional deep learning architectures.

## 2. Dataset

This project uses the **PatchCamelyon (PCam)** benchmark dataset.

| Property | Description |
|---|---|
| Dataset | PatchCamelyon (PCam) |
| Total images | 327,680 |
| Image dimensions | 96 × 96 pixels |
| Image channels | RGB |
| Task | Binary classification |
| Class 0 | Negative |
| Class 1 | Positive (metastatic tissue) |
| Data format | HDF5 |

### Official Dataset Splits

| Split | Number of images |
|---|---:|
| Training | 262,144 |
| Validation | 32,768 |
| Test | 32,768 |
| **Total** | **327,680** |

**Dataset source:** https://github.com/basveeling/pcam

The dataset is not included in this repository. Users must download the dataset separately and place the required HDF5 files inside `data/raw/pcam/`.

## 3. Technology Stack

- **Programming:** Python 3.11
- **Deep Learning:** PyTorch
- **Data Processing:** NumPy, Pandas
- **HDF5 Handling:** h5py
- **Machine Learning:** scikit-learn
- **Visualization:** Matplotlib
- **Configuration:** PyYAML
- **Explainable AI:** Grad-CAM
- **Environment:** Linux / Ubuntu (WSL2)

## 4. Project Structure

```text
HistoAI/
├── configs/
│   └── training_config.yaml
├── data/
│   ├── raw/
│   │   └── pcam/
│   └── processed/
├── docs/
├── models/
├── notebooks/
├── results/
│   ├── baseline/
│   ├── figures/
│   │   ├── eda/
│   │   ├── evaluation/
│   │   └── explainability/
│   │       └── batch/
│   └── reports/
├── src/
│   ├── evaluation/
│   │   └── metrics.py
│   ├── explainability/
│   │   ├── gradcam.py
│   │   ├── test_gradcam.py
│   │   └── batch_gradcam.py
│   ├── models/
│   │   └── custom_cnn.py
│   ├── pcam_dataset.py
│   ├── pcam_eda.py
│   ├── prepare_pcam_eda.py
│   ├── train.py
│   └── evaluate.py
├── .gitignore
├── requirements.txt
└── README.md
```

## 5. Exploratory Data Analysis

Initial exploratory data analysis was performed on a reproducibly sampled subset of 2,000 images from the official validation split.

The EDA workflow includes:

- Class distribution analysis.
- Representative histopathology patch visualization.
- Pixel intensity distribution analysis.
- RGB channel statistics.
- Dataset structure and label inspection.

The analysis outputs are saved under `results/figures/eda/` and `results/reports/`.

## 6. Model Architecture

A lightweight custom Convolutional Neural Network (CNN) was developed as the initial baseline model.

### Architecture Components

1. Convolutional layer (3 → 32 channels)
2. Batch normalization and ReLU activation
3. Max pooling
4. Convolutional layer (32 → 64 channels)
5. Batch normalization and ReLU activation
6. Max pooling
7. Convolutional layer (64 → 128 channels)
8. Batch normalization and ReLU activation
9. Max pooling
10. Adaptive average pooling
11. Dropout regularization
12. Fully connected classification layer

### Model Specifications

| Parameter | Configuration |
|---|---|
| Input shape | 3 × 96 × 96 |
| Number of classes | 2 |
| Trainable parameters | 93,954 |
| Optimizer | Adam |
| Loss function | Cross-Entropy Loss |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 8 |

## 7. Data Loading and Preprocessing

A custom PyTorch Dataset implementation (`PCamDataset`) was developed to enable memory-efficient access to the HDF5 dataset.

Key implementation features:

- Lazy loading of image patches.
- On-demand HDF5 data access.
- Conversion of image arrays into PyTorch tensors.
- Pixel normalization to the range [0, 1].
- Compatibility with PyTorch DataLoader.

This approach avoids loading the entire image dataset into system memory.

## 8. Model Training

The initial CNN baseline was trained using a subset of the official PCam training dataset.

### Experimental Configuration

| Parameter | Value |
|---|---:|
| Training subset | 2,048 images |
| Validation subset | 512 images |
| Batch size | 8 |
| Configured epochs | 5 |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Random seed | 42 |
| Training device | CPU |

The best-performing checkpoint was selected based on validation loss.

Training configuration is maintained in `configs/training_config.yaml`.

## 9. Preliminary Model Evaluation

The current custom CNN checkpoint was evaluated on a reproducibly sampled subset of 512 images from the official validation split.

### Performance Metrics

| Metric | Result |
|---|---:|
| Accuracy | 80.08% |
| Precision | 77.06% |
| Sensitivity (Recall) | 76.36% |
| Specificity | 82.88% |
| F1-score | 76.71% |
| ROC-AUC | 0.8881 |

### Confusion Matrix

| Actual / Predicted | Class 0 | Class 1 |
|---|---:|---:|
| Class 0 | 242 | 50 |
| Class 1 | 52 | 168 |

### Evaluation Outputs

The evaluation workflow generates:

- Confusion matrix.
- ROC curve.
- Classification performance metrics.
- JSON-based evaluation report.

Results are saved under `results/figures/evaluation/` and `results/reports/`.

> **Important:** These are preliminary results obtained using a 512-image validation subset. They should not be interpreted as final benchmark performance. Evaluation on the complete validation set and official test set remains pending.

## 10. Explainable AI: Grad-CAM

Gradient-weighted Class Activation Mapping (Grad-CAM) was implemented to investigate the spatial regions contributing to the CNN's classification predictions.

The implementation uses gradients flowing into the final convolutional layer to generate class-specific activation maps.

### Implementation

The explainability module includes:

- Forward hooks to capture convolutional feature activations.
- Backward hooks to capture gradients.
- Gradient-based channel weighting.
- Generation of class-specific activation maps.
- ReLU activation and spatial upsampling.
- Normalization and overlay visualization.

The final convolutional layer (`model.features[8]`) of the custom CNN is used as the Grad-CAM target layer.

### Single-Sample Explainability

The single-sample implementation generates a three-panel visualization:

1. Original histopathology image.
2. Grad-CAM heatmap.
3. Grad-CAM overlay on the original image.

Output:

`results/figures/explainability/gradcam_sample.png`

### Batch Explainability Analysis

A batch analysis workflow was developed to examine multiple validation samples.

The workflow:

- Scans a seeded subset of up to 2,048 validation samples.
- Selects examples from both classes.
- Includes correctly and incorrectly classified examples where available.
- Generates individual Grad-CAM visualizations.
- Produces a combined comparison panel.
- Exports prediction information into a CSV report.

The completed batch analysis generated 10 sample visualizations, comprising six correct and four incorrect predictions.

**Important:** These ten examples were deliberately selected to include different prediction outcomes. Their distribution is not a measure of overall model accuracy.

### Grad-CAM Visualizations

**Combined comparison panel**

![Multi-Sample Grad-CAM Comparison](results/figures/explainability/batch/gradcam_comparison_panel.png)

Individual visualizations are available in:

`results/figures/explainability/batch/`

The combined comparison panel is exported at 600 DPI, while individual visualizations are exported at 300 DPI.

### Batch Analysis Report

Prediction details, including validation index, true label, predicted label, confidence, and prediction status, are recorded in:

`results/reports/gradcam_batch_report.csv`

### Interpretation and Limitations

Grad-CAM provides a visual representation of image regions influencing a model's predicted class. It is an interpretability aid rather than a ground-truth tissue segmentation method.

The generated heatmaps do not independently establish tumour localization or clinical relevance. Further validation against expert annotations would be required for such conclusions.

## 11. Reproducibility

The project incorporates reproducibility practices through:

- Fixed random seeds for data sampling.
- Centralized training configuration.
- Consistent dataset splits.
- Saved model checkpoints.
- Structured evaluation reports.
- Modular implementation of dataset, model, training, evaluation, and explainability components.

## 12. Planned Improvements

The following extensions are planned:

- Complete validation using all 32,768 validation images.
- Evaluation using the official PCam test split.
- Implementation of ResNet18 and EfficientNet architectures.
- Comparative analysis of custom and pretrained CNN models.
- Data augmentation and hyperparameter optimization.
- Training and validation learning curves.
- Detailed error analysis and model comparison.
- Further explainability analysis and validation.

## 13. Installation and Execution

### Clone the repository

```bash
git clone https://github.com/ParvathiShareth/HistoAI.git
cd HistoAI
```

### Create a Conda environment

```bash
conda create -n histoai python=3.11 -y
conda activate histoai
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Prepare the dataset

Download the PCam dataset from:

https://github.com/basveeling/pcam

Place the required HDF5 files in:

```text
data/raw/pcam/
```

Ensure that dataset paths in `configs/training_config.yaml` match the downloaded files.

### Run training

```bash
python src/train.py
```

### Run evaluation

```bash
python src/evaluate.py
```

### Generate single-sample Grad-CAM

```bash
python src/explainability/test_gradcam.py
```

### Generate batch Grad-CAM visualizations

```bash
python src/explainability/batch_gradcam.py
```

## 14. Limitations

- Current model performance is based on a limited training and validation subset.
- Full validation and independent test-set evaluation are pending.
- The current architecture is a baseline CNN and requires comparison with established architectures.
- Grad-CAM visualizations are qualitative explanations and do not establish biological or clinical validity.
- The project is intended for research and educational purposes and is not a clinically validated diagnostic system.

## 15. References

1. Veeling, B. S., Linmans, J., Winkens, J., Cohen, T., & Welling, M. (2018). *Rotation Equivariant CNNs for Digital Pathology*. MICCAI 2018.
   https://arxiv.org/abs/1806.03962

2. Ehteshami Bejnordi, B., et al. (2017). *Diagnostic Assessment of Deep Learning Algorithms for Detection of Lymph Node Metastases in Women With Breast Cancer*. JAMA, 318(22), 2199–2210.
   https://doi.org/10.1001/jama.2017.14585

---

**HistoAI | An ongoing research project in computational pathology and deep learning.**
