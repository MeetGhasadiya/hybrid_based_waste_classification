# Waste Classification Using Image Processing and ML

## Overview
This project is a Streamlit web app for automatic waste image classification.
It uses EfficientNet-B0 as a pretrained feature extractor and an SVM model for final prediction.
The system is designed to help classify waste images into common recyclable and non-recyclable categories.

## Objective
The goal is to support smart waste segregation through image-based prediction.
The project shows how deep learning features and machine learning can be combined in one practical application.

## Predicted Classes
- battery
- biological
- cardboard
- clothes
- glass
- metal
- paper
- plastic
- shoes
- trash

## Workflow
1. Upload an image in the Streamlit app.
2. Convert the image to RGB and resize it to 224 x 224.
3. Normalize the image using ImageNet preprocessing.
4. Extract deep features with EfficientNet-B0.
5. Pass the feature vector to the trained SVM model.
6. Convert SVM scores to relative probabilities.
7. Show the top class, full ranking, and exportable CSV results.

## Project Structure
```text
waste_app/
|-- app.py
|-- README.md
|-- requirements.txt
|-- model/
|   `-- SVM_best_model.pkl
`-- utils/
        |-- feature_extractor.py
        `-- predictor.py
```

## File Summary
### app.py
Main Streamlit app for upload, prediction, display, and CSV export.

### utils/feature_extractor.py
Loads pretrained EfficientNet-B0 and returns a 1280-dimensional feature vector.

### utils/predictor.py
Loads the saved SVM model, stores class names, and returns prediction probabilities.

### model/SVM_best_model.pkl
Serialized trained model required for inference.

## Features
- image upload for JPG, JPEG, and PNG
- uploaded image preview
- top predicted class and confidence
- top 3 predictions
- full probability table
- CSV download of results

## Technology Stack
- Streamlit
- PyTorch
- Torchvision
- scikit-learn
- joblib
- Pillow
- NumPy
- pandas

## Dependency Information
The project dependencies listed in requirements.txt are:

- streamlit: builds the web interface for image upload and result display
- torch: runs the EfficientNet-B0 model for feature extraction
- torchvision: provides the pretrained EfficientNet-B0 model and image transforms
- scikit-learn: supports the SVM model used for classification
- joblib: loads the saved SVM model file from disk
- pillow: reads and converts uploaded image files
- numpy: handles feature vectors and probability calculations
- pandas: creates the prediction table and CSV export

Install all dependencies with:

```powershell
pip install -r requirements.txt
```

## Installation
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run
```powershell
streamlit run app.py
```

Local URL:
```text
http://localhost:8501
```

## Input and Output
### Input
- one waste image
- formats: JPG, JPEG, PNG

### Output
- predicted class
- confidence score
- ranked probabilities
- CSV file

## Limitations
- results depend on the training data used to build the SVM model
- the app assumes one dominant waste object in the image
- probabilities are derived from SVM scores and are not fully calibrated
- no training or evaluation pipeline is included in this repository

## Future Work
- add training and evaluation scripts
- include accuracy, precision, recall, and F1-score
- support batch image prediction
- add explainability methods such as Grad-CAM
- prepare deployment configuration

## How to Cite This Work
If someone uses your paper or this project, they should cite it with full author and title details.
Because the exact author list was not extracted from the PDF in this session, the templates below are ready to use and only need your real names, institution, venue, and year filled in.

### Paper Citation Template
Author 1, Author 2, and Author 3, "Waste Classification using Image Processing and ML," Institution or Journal/Conference Name, Year.

### Software Citation Template
Author or Team Name, Waste Classification Using Image Processing and ML, Streamlit application with EfficientNet-B0 feature extraction and SVM classification, 2026.

### BibTeX Template
```bibtex
@article{waste_classification_2026,
    author  = {Author One and Author Two and Author Three},
    title   = {Waste Classification using Image Processing and ML},
    journal = {Journal or Conference Name},
    year    = {2026}
}

@misc{waste_app_2026,
    author = {Author or Team Name},
    title  = {Waste Classification Using Image Processing and ML},
    year   = {2026},
    note   = {Streamlit app using EfficientNet-B0 and SVM}
}
```

## References
[1] Tan, M., and Le, Q. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML, 2019.

[2] PyTorch Contributors. PyTorch Documentation. https://pytorch.org/docs/stable/

[3] Torchvision Contributors. EfficientNet-B0 Model Documentation. https://pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html

[4] Streamlit Contributors. Streamlit Documentation. https://docs.streamlit.io/

[5] scikit-learn Developers. Support Vector Machines. https://scikit-learn.org/stable/modules/svm.html