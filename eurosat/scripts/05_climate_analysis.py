import rasterio
import numpy as np
import torch as torch
import torch.nn as nn
from torchvision import models
from torchvision import transforms

from PIL import Image

from pathlib import Path
import os, os.path

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import pearsonr
import re
from rasterio.transform import rowcol


PATH = Path(__file__).resolve().parents[1]
PATH_MODEL = PATH / "results" / "runs" / "resnet50-imagenet-r224-tf80-s0.zip"
# we'll use resnet since it's the one that's done the best in the test data

PATH_TEMP = PATH / "data" / "climate_extension_10km"
PATH_IMG = PATH_TEMP / "cnn_patches"

CLASSES = [
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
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

thing = torch.load(PATH_MODEL, map_location = "cpu", weights_only = False)

n_classes = 10

model = models.resnet50(weights = None)

model.fc = nn.Linear(model.fc.in_features, n_classes)

model.load_state_dict(state_dict = thing["state_dict"])

transformation = transforms.Compose([
    transforms.ToTensor(),
    transforms.Resize((224, 224)),
    transforms.Normalize(mean = thing["mean"], std = thing["std"]),
])

dataset = {os.listdir(PATH_IMG)[i]: [] for i in range(len(os.listdir(PATH_IMG)))}


for i in range(len(os.listdir(PATH_IMG))):
    NEW_PATH = PATH_IMG / os.listdir(PATH_IMG)[i] / "2018"
    PATH_TEMP_CITY = PATH_TEMP / os.listdir(PATH_IMG)[i] / "temperature_change_2025_minus_2018.tif"

    print(f"\n\nAnalysing the images from {os.listdir(PATH_IMG)[i].capitalize()}... \n")

    with rasterio.open(PATH_TEMP_CITY) as src:
        diff = src.read(1)          # 2D float32 array, roughly 100 x 100 (10 km at 100 m)
        nodata = src.nodata         # -9999.0
        transform = src.transform   # pixel <-> coordinate mapping
        crs = src.crs               # EPSG:25831 (metres)
        bounds = src.bounds         # left, bottom, right, top

        dx = src.res[0]
        dy = src.res[1]

    diff = np.where(diff == nodata, np.nan, diff)

    x0 = bounds[0]
    y0 = bounds[3]

    images = []
    images_temp_diff = []

    green_probs = []
    pred_class = []

    for f in os.listdir(NEW_PATH):

        temp_change = diff[int((y0 - int(f[-11:-4]))/dy)][int((int(f[-19:-13]) - x0)/dx)]

        # skip invalid temperature observations
        if not np.isfinite(temp_change):
            continue

        images.append(Image.open(os.path.join(NEW_PATH, f)))
        images_temp_diff.append(temp_change)

    print(f"Valid observations: {len(images)}")
    print(f"Discarded observations: {len(os.listdir(NEW_PATH)) - len(images)}")
    
    #stop if it was all invalid observations
    if not images:
        continue

    for j in range(len(images)):
        images[j] = transformation(images[j])

    image_tensor = torch.stack(images) # there's a missing dimension so we transform the whole vector into a torch object

    model.eval()

    with torch.no_grad():
        logits = model(image_tensor)
        probabilities = torch.softmax(logits, dim = 1)

    for a in probabilities:
        green_probs.append(sum(a[green_index]))
        pred_class.append(CLASSES[a.argmax()])

    for c in CLASSES:
        a = 0
        for p in pred_class:
            if p == c:
                a += 1
        if a > 0:
            print(f"{c}: {a}")

    print("\nMean change:", np.nanmean(diff), "°C")

    dataset[os.listdir(PATH_IMG)[i]] = list(zip(green_probs, images_temp_diff))

green_per_data = []
temp_data = []

for d in dataset:
    for a in dataset[d]:
        green_per_data.append(a[0].numpy())
        temp_data.append(a[1])

r = np.corrcoef(green_per_data, temp_data)

print(r)


sns.set_theme(style = "whitegrid")
fig, ax = plt.subplots()

sns.regplot(x = green_per_data, y = temp_data)
ax.set(title = "Correlation between greenery and temperature increase", xlabel = "Green %", ylabel = "Difference in temperature")

plt.show()

#calculating the correlation for each region:

# dataframe containing both regions
records = []

for region, observations in dataset.items():
    for prob, temp in observations:
        records.append({
            "Region": region.capitalize(),
            "NonUrban": float(prob),
            "TemperatureChange": temp
        })

df = pd.DataFrame(records)
df = df.replace([np.inf, -np.inf], np.nan).dropna()

# overall correlation and p-value
r, p = pearsonr(df["NonUrban"], df["TemperatureChange"])

print("\nCombined dataset:")
print(f"Correlation: {r:.4f}")
print(f"R-squared: {r**2:.4f}")
print(f"P-value: {p:.4e}")

# correlation separately for each region
for region, group in df.groupby("Region"):

    r, p = pearsonr(group["NonUrban"], group["TemperatureChange"])

    print(f"\n{region}:")
    print(f"Sample size: {len(group)}")
    print(f"Correlation: {r:.4f}")
    print(f"R-squared: {r**2:.4f}")
    print(f"P-value: {p:.4e}")

#plot
#each region separately
fig, ax = plt.subplots(figsize=(8, 6))

for region, group in df.groupby("Region"):
    sns.regplot(
        data=group,
        x="NonUrban",
        y="TemperatureChange",
        label=region,
        ci=None,
        scatter_kws={"alpha": 0.5},
        ax=ax
    )

# combined regression line
sns.regplot(
    data=df,
    x="NonUrban",
    y="TemperatureChange",
    scatter=False,
    ci=None,
    color="black",
    line_kws={"linestyle": "--"},
    label="Combined trend",
    ax=ax
)

ax.set(
    title="Land cover and surface temperature change",
    xlabel="Non-urban classification probability",
    ylabel="Temperature change (°C)",
    xlim=(0, 1)
)

ax.legend()
plt.tight_layout()
plt.show()


#control for the geographical region:

# Multiple linear regression controlling for region
regression = smf.ols(
    "TemperatureChange ~ NonUrban + C(Region)",
    data=df
).fit()

print("\nRegression controlling for geographical region:")
print("Regression coefficients:")
print(regression.params)

print(f"R-squared: {regression.rsquared:.4f}")