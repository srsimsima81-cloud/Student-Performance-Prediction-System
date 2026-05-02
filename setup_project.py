import os
import subprocess
import sys
import json

# ==========================
# CONFIG
# ==========================
NOTEBOOK_DIR = "notebooks"
NOTEBOOK_NAME = "ml_pipeline.ipynb"
KERNEL_NAME = "student_ai_kernel"
DISPLAY_NAME = "Python (Student AI)"

REQUIREMENTS = [
    "numpy",
    "pandas",
    "scikit-learn",
    "matplotlib",
    "seaborn",
    "joblib",
    "ipykernel"
]

# ==========================
# 1. CREATE NOTEBOOK FOLDER
# ==========================
os.makedirs(NOTEBOOK_DIR, exist_ok=True)

print("✅ Notebook folder ready")

# ==========================
# 2. INSTALL PACKAGES
# ==========================
print("⚡ Installing dependencies...")

for pkg in REQUIREMENTS:
    subprocess.run([sys.executable, "-m", "pip", "install", pkg])

print("✅ Packages installed")

# ==========================
# 3. REGISTER JUPYTER KERNEL
# ==========================
print("⚡ Registering Jupyter kernel...")

subprocess.run([
    sys.executable, "-m", "ipykernel", "install",
    "--user",
    "--name", KERNEL_NAME,
    "--display-name", DISPLAY_NAME
])

print("✅ Kernel registered")

# ==========================
# 4. CREATE NOTEBOOK STRUCTURE
# ==========================
notebook_content = {
    "cells": [
        {
            "cell_type": "markdown",
            "metadata": {},
            "source": [
                "# 🚀 Machine Learning Pipeline Notebook\n",
                "Auto-generated notebook for ML workflow"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 📦 Imports\n",
                "import numpy as np\n",
                "import pandas as pd\n",
                "import matplotlib.pyplot as plt\n",
                "import seaborn as sns\n",
                "from sklearn.model_selection import train_test_split\n",
                "from sklearn.ensemble import RandomForestClassifier\n",
                "from sklearn.metrics import accuracy_score\n",
                "import joblib"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 📊 Dataset (replace with your own data if needed)\n",
                "data = pd.DataFrame({\n",
                "    'feature1': np.random.randint(1, 100, 500),\n",
                "    'feature2': np.random.randint(1, 100, 500),\n",
                "    'feature3': np.random.randint(1, 100, 500)\n",
                "})\n",
                "\n",
                "data['target'] = (data['feature1'] + data['feature2'] > 100).astype(int)\n",
                "data.head()"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 🔧 Preprocessing\n",
                "X = data.drop('target', axis=1)\n",
                "y = data['target']\n",
                "\n",
                "X_train, X_test, y_train, y_test = train_test_split(\n",
                "    X, y, test_size=0.2, random_state=42\n",
                ")"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 🤖 Model Training\n",
                "model = RandomForestClassifier()\n",
                "model.fit(X_train, y_train)"
            ]
        },
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": [
                "# 📈 Evaluation\n",
                "pred = model.predict(X_test)\n",
                "print('Accuracy:', accuracy_score(y_test, pred))"
            ]
        }
    ],
    "metadata": {
        "kernelspec": {
            "display_name": DISPLAY_NAME,
            "language": "python",
            "name": KERNEL_NAME
        },
        "language_info": {
            "name": "python"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

# ==========================
# 5. SAVE NOTEBOOK
# ==========================
notebook_path = os.path.join(NOTEBOOK_DIR, NOTEBOOK_NAME)

with open(notebook_path, "w", encoding="utf-8") as f:
    json.dump(notebook_content, f, indent=2)

print(f"🚀 Notebook created at {notebook_path}")

print("\n✅ DONE! Open it in VS Code Jupyter.")