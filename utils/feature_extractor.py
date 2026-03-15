import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn as nn

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load pre-trained EfficientNet-B0 model
model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

# Remove the final classification layer to extract features
# EfficientNet-B0 outputs 1280 features from the average pooling
model.classifier = nn.Identity()
model = model.to(device)
model.eval()

# Define the same transforms used for ImageNet pre-training
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def extract_features(image):
    """
    Extract features from image using EfficientNet-B0 pre-trained model.
    
    Args:
        image: PIL Image object
        
    Returns:
        numpy array of shape (1280,) containing the extracted features
        These features are then used by the SVM classifier for waste type prediction
    """
    # Prepare image
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Extract features without computing gradients
    with torch.no_grad():
        # Get the features from the model (after average pooling, before classification)
        features = model(image_tensor)
    
    # Convert to numpy and flatten to 1D array (1280 features)
    features_numpy = features.cpu().numpy().flatten()
    
    return features_numpy

