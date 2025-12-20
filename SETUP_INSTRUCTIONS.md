# Setup Instructions for Image Retrieval Project

## Virtual Environment Setup (Windows)

### Step 1: Create a Virtual Environment

Open PowerShell in your project directory (`D:\Images retrieval`) and run:

```powershell
python -m venv venv
```

This creates a virtual environment folder named `venv` in your project directory.

### Step 2: Activate the Virtual Environment

In PowerShell, run:

```powershell
.\venv\Scripts\Activate.ps1
```

**Note:** If you get an execution policy error, run this first to allow scripts:
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

Alternatively, you can use:
```powershell
.\venv\Scripts\activate.bat
```

You should see `(venv)` appear at the beginning of your command prompt, indicating the virtual environment is active.

### Step 3: Upgrade pip (Recommended)

```powershell
python -m pip install --upgrade pip
```

### Step 4: Install Required Libraries

Make sure you're in the project directory with `requirements.txt`, then run:

```powershell
pip install -r requirements.txt
```

This will install:
- **tensorflow** - Deep learning framework (for ResNet50 and feature extraction)
- **numpy** - Numerical operations
- **matplotlib** - Visualization
- **scikit-learn** - For KNN (NearestNeighbors)
- **joblib** - For saving/loading models

### Step 5: Verify Installation

You can verify the installation by running:

```powershell
pip list
```

Or test imports in Python:
```powershell
python -c "import tensorflow as tf; import numpy as np; import matplotlib.pyplot as plt; import sklearn; print('All libraries installed successfully!')"
```

---

## Using the Virtual Environment

### Activating (each time you work on the project):

```powershell
.\venv\Scripts\Activate.ps1
```

### Deactivating:

```powershell
deactivate
```

---

## Alternative: Using Command Prompt (CMD)

If you prefer Command Prompt instead of PowerShell:

```cmd
# Create virtual environment
python -m venv venv

# Activate
venv\Scripts\activate.bat

# Install libraries
pip install -r requirements.txt
```

---

## Jupyter Notebook Setup

If you want to use this virtual environment with Jupyter notebooks:

1. Activate your virtual environment
2. Install Jupyter:
   ```powershell
   pip install jupyter ipykernel
   ```
3. Register the kernel:
   ```powershell
   python -m ipykernel install --user --name=image_retrieval_env
   ```
4. Launch Jupyter:
   ```powershell
   jupyter notebook
   ```
5. In Jupyter, select Kernel → Change Kernel → image_retrieval_env

---

## Troubleshooting

### GPU Support (Optional)

If you have an NVIDIA GPU and want GPU acceleration for TensorFlow:

1. Install CUDA Toolkit (if not already installed)
2. Install cuDNN
3. Install TensorFlow with GPU support:
   ```powershell
   pip install tensorflow[and-cuda]
   ```

Or use the regular TensorFlow - it will work on CPU.

### Common Issues

- **"python is not recognized"**: Make sure Python is installed and added to PATH
- **"pip is not recognized"**: Use `python -m pip` instead of just `pip`
- **Permission errors**: Run PowerShell as Administrator, or use `--user` flag: `pip install --user -r requirements.txt`

