import torch as torch
import torch.nn as nn
from torchvision import models
from torchvision import transforms
from PIL import Image
from pathlib import Path
import os, os.path

PATH = Path(__file__).resolve().parents[1]
PATH_MODEL = PATH / "results" / "runs" / "resnet50-imagenet-r224-tf80-s0.pt"
# we'll use resnet since it's the one that's done the best in the test data
PATH_DATA = PATH / "data" / "climate_extension_10km" / "cnn_patches" / "barcelona" / "2018"
PATH_TRY = PATH / "data" / "EuroSAT_RGB" / "AnnualCrop"

CLASSES = [
    "AnnualCrop",
    "HerbaceousVegetation",
    "Residential",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "River",
    "SeaLake",
    "Forest",
]

city_classes = ["Residential", "Highway", "Industrial"]
green_classes = ["AnnualCrop", "HerbaceousVegetation", "Pasture", "PermanentCrop", "River", "SeaLake", "Forest"]

city_index = []
green_index = []

for c in CLASSES:
    if c in city_classes:
        city_index.append(CLASSES.index(c))
    else:
        green_index.append(CLASSES.index(c))

thing = torch.load(PATH_MODEL)

n_classes = 10

model = models.resnet50(weights = None)

model.fc = nn.Linear(model.fc.in_features, n_classes)

model.load_state_dict(state_dict = thing["state_dict"])

images = []
for f in os.listdir(PATH_TRY):
    ext = os.path.splitext(f)[1]
    images.append(Image.open(os.path.join(PATH_TRY,f)))

transform = transforms.ToTensor()

for i in range(len(images)):
    images[i] = transform(images[i])

image_tensor = torch.stack(images) # there's a missing dimension so we transform the whole vector into a torch object

model.eval()

with torch.no_grad():
    logits = model(image_tensor)
    probabilities = torch.softmax(logits, dim = 1)

city_probs = []
green_probs = []
pred_class = []

for a in probabilities:
    # city_probs.append(sum(a[city_index]))
    # green_probs.append(sum(a[green_index]))
    pred_class.append(CLASSES[a.argmax()])

# print(city_probs)
# print(green_probs)

for c in CLASSES:
    number = 0
    for a in pred_class:
        if a == c:
            number += 1
    print(f"{c}: {number}")
