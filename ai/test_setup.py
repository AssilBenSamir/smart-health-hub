import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn
import torch
import transformers
import flask
import mlflow

print("✅ pandas      :", pd.__version__)
print("✅ numpy       :", np.__version__)
print("✅ matplotlib  :", plt.matplotlib.__version__)
print("✅ seaborn     :", sns.__version__)
print("✅ scikit-learn:", sklearn.__version__)
print("✅ torch       :", torch.__version__)
print("✅ transformers:", transformers.__version__)
print("✅ flask       :", flask.__version__)
print("✅ mlflow      :", mlflow.__version__)

print("\n🔥 GPU disponible :", torch.cuda.is_available())
print("🔥 GPU nom        :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "Pas de GPU détecté")

print("\n✅ TOUT EST INSTALLÉ — tu peux passer à l'étape suivante")