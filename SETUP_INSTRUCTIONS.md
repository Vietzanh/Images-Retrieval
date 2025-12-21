# Setup Instructions for Image Retrieval Project

## Virtual Environment Setup (Windows)

### Step 1: Create a Virtual Environment

Open Terminal in project directory (`D:\Images retrieval`) and run:

```
python -m venv venv
```

This creates a virtual environment folder named `venv` in project directory.

### Step 2: Activate the Virtual Environment

Run:

```
.\venv\Scripts\Activate.ps1
```

**Note:** If you get an execution policy error, run this first to allow scripts:
```
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

You should see `(venv)` appear at the beginning of your command prompt, indicating the virtual environment is active.

### Step 3: Upgrade pip
```
python -m pip install --upgrade pip
```

### Step 4: Install Required Libraries
Make sure you are in the project directory with `requirements.txt`, run:
```
pip install -r requirements.txt
```

This will install:
- **tensorflow** - Deep learning framework (for ResNet50 and feature extraction)
- **numpy** - Numerical operations
- **matplotlib** - Visualization
<!-- - **scikit-learn** - For KNN (NearestNeighbors) -->
- **joblib** - For saving/loading models
- **faiss** - FAISS - library helps retrieving similar images

---

## Using the Virtual Environment
### Activating (each time work on the project):
```powershell
.\venv\Scripts\Activate.ps1
```