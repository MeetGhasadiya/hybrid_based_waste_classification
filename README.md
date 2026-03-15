# Waste Classification Using Image Processing and ML

## Overview
This project is a Streamlit-based web application for waste image classification.
It predicts the type of waste from an uploaded image by combining deep feature extraction with a machine learning classifier.
The application uses EfficientNet-B0 to extract image features and a trained SVM model to classify the image into one of 10 waste categories.

## Objective
The main objective of this project is to support smart waste segregation using image-based prediction.
It demonstrates a practical hybrid approach where pretrained deep learning features are combined with a classical machine learning model.

## Predicted Waste Classes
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

## How the System Works
1. The user uploads an image in JPG, JPEG, or PNG format.
2. The image is converted to RGB format.
3. The image is resized to 224 x 224 and normalized using ImageNet preprocessing values.
4. EfficientNet-B0 extracts a 1280-dimensional feature vector.
5. The saved SVM model reads the feature vector and computes class scores.
6. Softmax is applied to convert scores into relative probabilities.
7. The app displays the top class, confidence, ranked predictions, and a downloadable CSV file.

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

## File Description
### app.py
This is the main Streamlit application.
It handles file upload, image preview, feature extraction, prediction display, and CSV export.

### utils/feature_extractor.py
This module loads the pretrained EfficientNet-B0 model from torchvision.
Its final classifier layer is removed so that the model returns feature vectors instead of class predictions.

### utils/predictor.py
This module loads the saved SVM model using joblib.
It also stores the class names and converts model scores into probabilities.

### model/SVM_best_model.pkl
This is the trained classification model used during inference.

## Features
- Upload waste images through a browser interface
- View the uploaded image before prediction
- Get the top predicted waste class and confidence score
- See top 3 predictions and full class ranking
- Download prediction results as a CSV file

## Dependencies
The project uses the following Python packages:

- streamlit: provides the web interface
- torch: runs the EfficientNet-B0 feature extractor
- torchvision: provides the pretrained model and image transforms
- scikit-learn: supports the SVM model used for prediction
- joblib: loads the serialized trained model
- pillow: handles uploaded image files
- numpy: manages feature arrays and probability calculations
- pandas: creates tabular output and CSV export

These dependencies are listed in requirements.txt.

## Installation
Create a virtual environment and install the required packages:

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run the Application
Start the Streamlit app with:

```powershell
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## Input and Output
### Input
- one waste image
- supported formats: JPG, JPEG, PNG

### Output
- predicted waste category
- confidence score
- ranked class probabilities
- downloadable CSV file

## Limitations
- Prediction quality depends on the training data used to create the SVM model.
- The application works best when a single dominant waste object appears in the image.
- Displayed probabilities are relative values derived from SVM scores and are not fully calibrated probabilities.
- This repository contains inference code only and does not include training or evaluation scripts.

## Future Improvements
- Add model training scripts
- Add evaluation metrics such as accuracy, precision, recall, and F1-score
- Support batch image classification
- Add explainable AI methods such as Grad-CAM
- Prepare deployment configuration for cloud hosting

## Citation
If someone uses your paper or this project, they can cite it using the templates below.
Replace the placeholder author names and publication details with your final information.

### Paper Citation Template
Author 1, Author 2, Author 3. "Waste Classification using Image Processing and ML." Institution, Journal, or Conference Name, 2026.

### Software Citation Template
Author or Team Name. Waste Classification Using Image Processing and ML. Streamlit application using EfficientNet-B0 and SVM, 2026.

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
	note   = {Streamlit app using EfficientNet-B0 feature extraction and SVM classification}
}
```

## References
[1] Tan, M., and Le, Q. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML, 2019.

[2] PyTorch Contributors. PyTorch Documentation. https://pytorch.org/docs/stable/

[3] Torchvision Contributors. EfficientNet-B0 Model Documentation. https://pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html

[4] Streamlit Contributors. Streamlit Documentation. https://docs.streamlit.io/

[5] scikit-learn Developers. Support Vector Machines. https://scikit-learn.org/stable/modules/svm.html
