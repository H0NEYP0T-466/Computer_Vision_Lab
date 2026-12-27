<p align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="Computer Vision Lab — from pixels and filters to image understanding">
</p>

# 👁️ Computer_Vision_Lab

<p align="center">
  <img alt="GitHub License" src="https://img.shields.io/github/license/H0NEYP0T-466/Computer_Vision_Lab?style=for-the-badge&color=brightgreen">
  <img alt="GitHub Stars" src="https://img.shields.io/github/stars/H0NEYP0T-466/Computer_Vision_Lab?style=for-the-badge&color=yellow">
  <img alt="GitHub Forks" src="https://img.shields.io/github/forks/H0NEYP0T-466/Computer_Vision_Lab?style=for-the-badge&color=blue">
  <img alt="GitHub Issues" src="https://img.shields.io/github/issues/H0NEYP0T-466/Computer_Vision_Lab?style=for-the-badge&color=red">
  <img alt="GitHub Pull Requests" src="https://img.shields.io/github/issues-pr/H0NEYP0T-466/Computer_Vision_Lab?style=for-the-badge&color=orange">
  <img alt="Contributions Welcome" src="https://img.shields.io/badge/Contributions-Welcome-brightgreen?style=for-the-badge">
  <img alt="Last Commit" src="https://img.shields.io/github/last-commit/H0NEYP0T-466/Computer_Vision_Lab?style=for-the-badge&color=purple">
  <img alt="Commit Activity" src="https://img.shields.io/github/commit-activity/m/H0NEYP0T-466/Computer_Vision_Lab?style=for-the-badge&color=teal">
  <img alt="Repo Size" src="https://img.shields.io/github/repo-size/H0NEYP0T-466/Computer_Vision_Lab?style=for-the-badge&color=blueviolet">
  <img alt="Code Size" src="https://img.shields.io/github/languages/code-size/H0NEYP0T-466/Computer_Vision_Lab?style=for-the-badge&color=indigo">
  <img alt="Top Language" src="https://img.shields.io/github/languages/top/H0NEYP0T-466/Computer_Vision_Lab?style=for-the-badge&color=critical">
  <img alt="Languages Count" src="https://img.shields.io/github/languages/count/H0NEYP0T-466/Computer_Vision_Lab?style=for-the-badge&color=success">
  <img alt="Documentation" src="https://img.shields.io/badge/Docs-Available-green?style=for-the-badge&logo=readthedocs&logoColor=white">
  <img alt="Open Source Love" src="https://img.shields.io/badge/Open%20Source-%E2%9D%A4-red?style=for-the-badge">
</p>

👁️ Computer Vision Lab — Fall 2026 (BSCS 7th sem, LGU). Labs 1–14 + Assignments 01–04 cover image filtering, CNNs, object detection, segmentation, vision transformers & explainable AI. Python solutions, Kaggle notebooks & illustrated reports 📚

## 🔗 Links

[Results gallery](#gallery) · [Course outline](CV_Lab_Outline.docx) · [Lab index](#labs) · [Issues](https://github.com/H0NEYP0T-466/Computer_Vision_Lab/issues) · [Contributing](CONTRIBUTING.md)

<a id="gallery"></a>
### From noisy pixels to predictions

![Lab 7 grid showing clean, noisy and reconstructed handwritten digits](docs/images/task2a_restoration.png)

[Lab 7](LAB%207) compares two ways to train an autoencoder. Follow a digit down its column to see how much of the original shape each model recovers from the same noise.

## 📑 Table of Contents

[Installation](#installation) · [Usage examples](#usage) · [Features](#features) · [Labs](#labs) · [Assignments](#assignments) · [Folder structure](#structure) · [Submodules](#modules) · [Contributing](#contribute) · [License](#license-info) · [Security](#security-policy) · [Code of conduct](#conduct) · [Tech stack](#stack) · [Dependencies](#packages)

<a id="installation"></a>
## 🚀 Installation

For a first run, use Git and Python 3 with a virtual environment. These Bash commands install the packages for exploring the output images and running a notebook editor.

```bash
git clone https://github.com/H0NEYP0T-466/Computer_Vision_Lab.git
cd Computer_Vision_Lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib pillow jupyterlab
```

On Windows, activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell. For other labs, check the first import cell against the [package list](#packages). Some notebooks download datasets or pretrained weights. A GPU helps with the longer training runs.

<a id="usage"></a>
## ⚡ Usage Examples

**Inspect the Lab 7 denoising results.** Run this Bash example from the repository root. It reads a PNG directly from the Kaggle archive, prints its dimensions and displays the clean, noisy and reconstructed digits.

```bash
python - <<'PYTHON'
from pathlib import Path
from zipfile import ZipFile
from PIL import Image
import matplotlib.pyplot as plt

with ZipFile(next(Path("LAB 7").glob("*_outputs.zip"))) as archive:
    name = next(n for n in archive.namelist() if n.endswith("task2a_restoration.png"))
    with archive.open(name) as stream:
        image = Image.open(stream).convert("RGB")

print(image.size)
plt.figure(figsize=(12, 6))
plt.imshow(image)
plt.axis("off")
plt.tight_layout()
plt.show()
PYTHON
```

On a server without a display, replace `plt.show()` with `plt.savefig("restoration.png")`.

**Explore a notebook.** Run `jupyter lab`, open a notebook from the index and run its cells in order. For Labs 8 and 9, start with the FIXED copy. To use Kaggle, import the notebook there and check its input paths and accelerator settings before running.

**Inspect a saved run.** Open an Outputs link below and extract the ZIP to view the original figures without retraining. The gallery uses PNGs extracted directly from those archives.

<details>
<summary>Known issues when running the original Python submissions</summary>

With Python 3.11 and sample images from scikit-image, these scripts stopped at the following points. The reports remain available in the index.

- [Lab 2](LAB%202/MuhammadFezan_Fall-23-BSCS-466_Lab2.py#L360) adds arrays with incompatible shapes of 40 × 40 and 36 × 36.
- [Lab 3](LAB%203/MuhammadFezan_Fall-23-BSCS-466_Lab3.py#L113) requests a float64 filter output for a float32 image. OpenCV 5.0.0 rejected this combination.
- [Lab 4](LAB%204/MuhammadFezan_Fall-23-BSCS-466_Lab4.py#L208) uses the row index for a column endpoint. Empty slices produce NaN values that stop logistic regression on the built-in digits dataset.

</details>

<a id="features"></a>
## ✨ Features

| Edge detection · [Assignment 1](Assignment%201) | Object detection · [Assignment 3](Assignment%203) |
| --- | --- |
| ![Edge maps and edge counts for the same grayscale image](docs/images/q3_edges.png) | ![Overlapping detection boxes before and after non-maximum suppression](docs/images/q2_nms_boxes.png) |
| Compare which contours each detector preserves. | See which boxes survive when detections overlap. |

| Motion tracking · [Lab 8](LAB%208) | Instance segmentation · [Lab 12](LAB%2012) |
| --- | --- |
| ![Camera trajectory and frame-to-frame differences before and after stabilization](docs/images/task4b_stabilisation.png) | ![People in street scenes alongside predicted instance masks](docs/images/task4c_comparison.png) |
| Trace the effect of smoothing on camera motion. | Compare each person’s outline with the predicted mask. |

### What does the model look at?

![Grad-CAM heatmaps paired with vehicle images from Assignment 4](docs/images/q3_gradcam_pairs.png)

[Assignment 4](Assignment%204) pairs each input with a Grad-CAM overlay. Compare the highlighted regions on the vehicles with those in the background.

<details>
<summary>More examples from Labs 13 and 14</summary>

[Lab 13](LAB%2013) tracks attention across image patches.

![Vision transformer attention rollout across three examples](docs/images/task4c_rollout.png)

[Lab 14](LAB%2014) compares explanation maps for handwritten digits.

![Model explanation maps for digit predictions](docs/images/task4a_explanation_maps.png)

</details>

### Labs

| No. | Topic | Files |
| ---: | --- | --- |
| 1 | Image representation | [Manual](LAB%201/Computer_Vision_Lab_Manual_1.docx) · [Report](LAB%201/MuhammadFezan_Fall-23-BSCS-466_Lab1.pdf) |
| 2 | Sampling, histograms, noise and filtering | [Manual](LAB%202/Computer_Vision_Lab_Manual_2.docx) · [Report](LAB%202/MuhammadFezan_Fall-23-BSCS-466_Lab2.pdf) · [Python](LAB%202/MuhammadFezan_Fall-23-BSCS-466_Lab2.py) |
| 3 | Prewitt, Sobel, Marr–Hildreth and Canny edges | [Manual](LAB%203/Computer_Vision_Lab_Manual_3.docx) · [Report](LAB%203/MuhammadFezan_Fall-23-BSCS-466_Lab3.pdf) · [Python](LAB%203/MuhammadFezan_Fall-23-BSCS-466_Lab3.py) |
| 4 | Regression and classification on handwritten digits | [Manual](LAB%204/Computer_Vision_Lab_Manual_4.docx) · [Report](LAB%204/MuhammadFezan_Fall-23-BSCS-466_Lab4.pdf) · [Python](LAB%204/MuhammadFezan_Fall-23-BSCS-466_Lab4.py) |
| 5 | Neural networks with NumPy and Keras | [Manual](LAB%205/Computer_Vision_Lab_Manual_5.docx) · [Notebook](LAB%205/MuhammadFezan_Fall-23-BSCS-466_Lab5.ipynb) · [Report](LAB%205/MuhammadFezan_Fall-23-BSCS-466_Lab5.pdf) |
| 6 | Convolutional neural networks | [Manual](LAB%206/Computer_Vision_Lab_Manual_6.docx) · [Notebook](LAB%206/MuhammadFezan_Fall-23-BSCS-466_Lab6.ipynb) · [Report](LAB%206/MuhammadFezan_Fall-23-BSCS-466_Lab6.pdf) · [Python](LAB%206/MuhammadFezan_Fall-23-BSCS-466_Lab6.py) |
| 7 | Autoencoders and generative models | [Manual](LAB%207/Computer_Vision_Lab_Manual_7.docx) · [Notebook](LAB%207/MuhammadFezan_Fall-23-BSCS-466_Lab7.ipynb) · [Report](LAB%207/MuhammadFezan_Fall-23-BSCS-466_Lab7.pdf) · [Outputs](LAB%207/MuhammadFezan_Fall-23-BSCS-466_Lab7_outputs.zip) |
| 8 | Feature detection and interest points | [Manual](LAB%208/Computer_Vision_Lab_Manual_8.docx) · [Notebook](LAB%208/MuhammadFezan_Fall-23-BSCS-466_Lab8.ipynb) · [Report](LAB%208/MuhammadFezan_Fall-23-BSCS-466_Lab8.pdf) · [Notebook (fixed)](LAB%208/MuhammadFezan_Fall-23-BSCS-466_Lab8_FIXED.ipynb) · [Outputs](LAB%208/MuhammadFezan_Fall-23-BSCS-466_Lab8_outputs.zip) |
| 9 | Object localization and detection | [Manual](LAB%209/Computer_Vision_Lab_Manual_9.docx) · [Notebook](LAB%209/MuhammadFezan_Fall-23-BSCS-466_Lab9.ipynb) · [Report](LAB%209/MuhammadFezan_Fall-23-BSCS-466_Lab9.pdf) · [Notebook (fixed)](LAB%209/MuhammadFezan_Fall-23-BSCS-466_Lab9_FIXED.ipynb) |
| 10 | Sequence models and image captioning | [Report](LAB%2010/MuhammadFezan_Fall-23-BSCS-466_Lab10.pdf) · [Outputs](LAB%2010/MuhammadFezan_Fall-23-BSCS-466_Lab10_outputs.zip) · [Notebook](LAB%2010/lab10.ipynb) · [Python](LAB%2010/lab10_source.py) |
| 11 | Classical image segmentation | [Report](LAB%2011/MuhammadFezan_Fall-23-BSCS-466_Lab11.pdf) · [Outputs](LAB%2011/MuhammadFezan_Fall-23-BSCS-466_Lab11_outputs.zip) · [Notebook](LAB%2011/lab11.ipynb) · [Python](LAB%2011/lab11_source.py) |
| 12 | Semantic and instance segmentation | [Report](LAB%2012/MuhammadFezan_Fall-23-BSCS-466_Lab12.pdf) · [Outputs](LAB%2012/MuhammadFezan_Fall-23-BSCS-466_Lab12_outputs.zip) · [Notebook](LAB%2012/lab12.ipynb) · [Python](LAB%2012/lab12_source.py) |
| 13 | Vision transformers in PyTorch | [Report](LAB%2013/MuhammadFezan_Fall-23-BSCS-466_Lab13.pdf) · [Outputs](LAB%2013/MuhammadFezan_Fall-23-BSCS-466_Lab13_outputs.zip) · [Notebook](LAB%2013/lab13.ipynb) · [Python](LAB%2013/lab13_source.py) |
| 14 | Model evaluation, optimization and explainability | [Report](LAB%2014/MuhammadFezan_Fall-23-BSCS-466_Lab14.pdf) · [Outputs](LAB%2014/MuhammadFezan_Fall-23-BSCS-466_Lab14_outputs.zip) · [Notebook](LAB%2014/lab14.ipynb) · [Python](LAB%2014/lab14_source.py) |

### Assignments

| No. | Topic | Files |
| ---: | --- | --- |
| 1 | Image representation, filtering and edges | [Notebook](Assignment%201/MuhammadFezan_Fall-23-BSCS-466_Assignment1.ipynb) · [Report](Assignment%201/MuhammadFezan_Fall-23-BSCS-466_Assignment1.pdf) · [Outputs](Assignment%201/MuhammadFezan_Fall-23-BSCS-466_Assignment1_outputs.zip) |
| 2 | Machine learning, CNNs and generative models | [Notebook](Assignment%202/MuhammadFezan_Fall-23-BSCS-466_Assignment2.ipynb) · [Report](Assignment%202/MuhammadFezan_Fall-23-BSCS-466_Assignment2.pdf) · [Outputs](Assignment%202/MuhammadFezan_Fall-23-BSCS-466_Assignment2_outputs.zip) |
| 3 | Features, object detection and sequence models | [Notebook](Assignment%203/MuhammadFezan_Fall-23-BSCS-466_Assignment3.ipynb) · [Report](Assignment%203/MuhammadFezan_Fall-23-BSCS-466_Assignment3.pdf) · [Outputs](Assignment%203/MuhammadFezan_Fall-23-BSCS-466_Assignment3_outputs.zip) |
| 4 | Segmentation, vision transformers and explainability | [Notebook](Assignment%204/MuhammadFezan_Fall-23-BSCS-466_Assignment4.ipynb) · [Report](Assignment%204/MuhammadFezan_Fall-23-BSCS-466_Assignment4.pdf) · [Outputs](Assignment%204/MuhammadFezan_Fall-23-BSCS-466_Assignment4_outputs.zip) |

<a id="structure"></a>
## 📂 Folder Structure

```text
Computer_Vision_Lab/
├── LAB 1 … LAB 14/          Reports, available manuals, scripts, notebooks and outputs
├── Assignment 1 … Assignment 4/  Notebooks, reports and output archives
├── OEL/                     Open-ended lab: HOG+SVM vs CNN vs VGG16 classifier report, notebook and outputs
├── CV_Lab_Outline.docx      Course outline
├── _build/                  Generation scripts, Kaggle metadata, logs and run artifacts
├── docs/images/             Figures from the output ZIPs
├── .github/                 Issue forms and pull request template
└── README.md                Setup guide and file index
```

<a id="modules"></a>
## 📦 Submodules

No Git submodules are required.

<a id="contribute"></a>
## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for reproduction steps, testing and pull requests.

<a id="license-info"></a>
## 📜 License

The [MIT License](LICENSE) covers original project work. Check the terms of third-party course materials, datasets and model weights before reusing them.

<a id="security-policy"></a>
## 🛡 Security

Use the [private reporting instructions](SECURITY.md) for vulnerabilities or exposed credentials.

<a id="conduct"></a>
## 📏 Code of Conduct

The [Contributor Covenant](CODE_OF_CONDUCT.md) sets expectations for participation and explains how to report concerns.

<a id="stack"></a>
## 🛠 Tech Stack

**Languages**

![Python](https://img.shields.io/badge/Python-235472?style=for-the-badge&logo=python&logoColor=white)

**Frameworks & libraries**

![NumPy](https://img.shields.io/badge/NumPy-235472?style=for-the-badge&logo=numpy&logoColor=white) ![Pandas](https://img.shields.io/badge/Pandas-235472?style=for-the-badge&logo=pandas&logoColor=white) ![SciPy](https://img.shields.io/badge/SciPy-235472?style=for-the-badge&logo=scipy&logoColor=white) ![Matplotlib](https://img.shields.io/badge/Matplotlib-235472?style=for-the-badge&logo=matplotlib&logoColor=white) ![OpenCV](https://img.shields.io/badge/OpenCV-235472?style=for-the-badge&logo=opencv&logoColor=white) ![scikit_learn](https://img.shields.io/badge/scikit_learn-235472?style=for-the-badge&logo=scikitlearn&logoColor=white) ![scikit_image](https://img.shields.io/badge/scikit_image-235472?style=for-the-badge&logo=scikitimage&logoColor=white) ![Pillow](https://img.shields.io/badge/Pillow-235472?style=for-the-badge&logo=pillow&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-235472?style=for-the-badge&logo=pytorch&logoColor=white) ![TensorFlow](https://img.shields.io/badge/TensorFlow-235472?style=for-the-badge&logo=tensorflow&logoColor=white) ![Keras](https://img.shields.io/badge/Keras-235472?style=for-the-badge&logo=keras&logoColor=white) ![Ultralytics](https://img.shields.io/badge/Ultralytics-235472?style=for-the-badge&logo=ultralytics&logoColor=white)

**Tools**

![Jupyter](https://img.shields.io/badge/Jupyter-235472?style=for-the-badge&logo=jupyter&logoColor=white) ![Git](https://img.shields.io/badge/Git-235472?style=for-the-badge&logo=git&logoColor=white) ![GitHub](https://img.shields.io/badge/GitHub-235472?style=for-the-badge&logo=github&logoColor=white) ![ReportLab](https://img.shields.io/badge/ReportLab-235472?style=for-the-badge&logo=reportlab&logoColor=white)

**Cloud notebooks**

![Kaggle](https://img.shields.io/badge/Kaggle-235472?style=for-the-badge&logo=kaggle&logoColor=white) ![Colab](https://img.shields.io/badge/Colab-235472?style=for-the-badge&logo=colab&logoColor=white)

The exercises use files and in-memory arrays. No database or CI workflow is configured.

<a id="packages"></a>
## 📦 Dependencies & Packages

The package list comes from imports and installation cells. The repository has no lockfile or pinned environment. Badges show current PyPI releases. Each lab uses a subset.

### Runtime dependencies

[![numpy](https://img.shields.io/pypi/v/numpy?style=for-the-badge&label=numpy)](https://pypi.org/project/numpy/)
[![scipy](https://img.shields.io/pypi/v/scipy?style=for-the-badge&label=scipy)](https://pypi.org/project/scipy/)
[![pandas](https://img.shields.io/pypi/v/pandas?style=for-the-badge&label=pandas)](https://pypi.org/project/pandas/)
[![matplotlib](https://img.shields.io/pypi/v/matplotlib?style=for-the-badge&label=matplotlib)](https://pypi.org/project/matplotlib/)
[![pillow](https://img.shields.io/pypi/v/pillow?style=for-the-badge&label=pillow)](https://pypi.org/project/pillow/)
[![opencv-python](https://img.shields.io/pypi/v/opencv-python?style=for-the-badge&label=opencv-python)](https://pypi.org/project/opencv-python/)
[![scikit-image](https://img.shields.io/pypi/v/scikit-image?style=for-the-badge&label=scikit-image)](https://pypi.org/project/scikit-image/)
[![scikit-learn](https://img.shields.io/pypi/v/scikit-learn?style=for-the-badge&label=scikit-learn)](https://pypi.org/project/scikit-learn/)
[![tensorflow](https://img.shields.io/pypi/v/tensorflow?style=for-the-badge&label=tensorflow)](https://pypi.org/project/tensorflow/)
[![keras](https://img.shields.io/pypi/v/keras?style=for-the-badge&label=keras)](https://pypi.org/project/keras/)
[![torch](https://img.shields.io/pypi/v/torch?style=for-the-badge&label=torch)](https://pypi.org/project/torch/)
[![torchvision](https://img.shields.io/pypi/v/torchvision?style=for-the-badge&label=torchvision)](https://pypi.org/project/torchvision/)
[![nltk](https://img.shields.io/pypi/v/nltk?style=for-the-badge&label=nltk)](https://pypi.org/project/nltk/)

### Development and report generation

[![jupyterlab](https://img.shields.io/pypi/v/jupyterlab?style=for-the-badge&label=jupyterlab)](https://pypi.org/project/jupyterlab/)
[![reportlab](https://img.shields.io/pypi/v/reportlab?style=for-the-badge&label=reportlab)](https://pypi.org/project/reportlab/)

### Optional and task-specific packages

[![opencv-python-headless](https://img.shields.io/pypi/v/opencv-python-headless?style=for-the-badge&label=opencv-python-headless)](https://pypi.org/project/opencv-python-headless/)
[![ultralytics](https://img.shields.io/pypi/v/ultralytics?style=for-the-badge&label=ultralytics)](https://pypi.org/project/ultralytics/)
[![torchmetrics](https://img.shields.io/pypi/v/torchmetrics?style=for-the-badge&label=torchmetrics)](https://pypi.org/project/torchmetrics/)

Choose one OpenCV distribution per environment. Use the headless package on servers. Selected detection exercises use Ultralytics or check their metrics with TorchMetrics. Google Colab supplies `google.colab` for optional file downloads.

<p align="center">Made with ❤ by H0NEYP0T-466</p>
