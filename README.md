# 🌱 Smart Crop Disease Detection Using Deep Learning

An AI-powered web application that identifies potential crop diseases from plant leaf images using Deep Learning and Computer Vision.

## 📌 Project Overview

Smart Crop Disease Detection is a machine learning project developed to support the early identification of plant diseases through image classification.

The application allows users to upload plant leaf images and receive AI-generated predictions about plant health conditions, along with confidence scores and visual explanations.

## 🎯 Project Objectives

- Identify potential crop diseases using Deep Learning.
- Enable image-based plant health classification.
- Support early identification of possible plant diseases.
- Provide an interactive and user-friendly interface.
- Generate prediction reports and maintain prediction history.

## 🛠️ Technologies Used

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | TensorFlow, Keras |
| Model Architecture | MobileNetV2 |
| Frontend | Streamlit |
| Database | SQLite |
| Data Processing | NumPy, Pandas |
| Visualization | Matplotlib |
| Image Processing | Pillow (PIL) |

## ✨ Key Features

- 🌿 AI-based crop disease classification.
- 📷 Plant leaf image upload and analysis.
- 📊 Top 3 predictions with confidence scores.
- 🌐 English and Tamil language support.
- 🔥 Grad-CAM heatmap visualization.
- 🗄️ Prediction history using SQLite.
- 📄 PDF prediction report generation.
- 📥 CSV history export.
- 📈 Interactive analytics dashboard.
- 💡 Plant health information.

## 🧠 Model Performance

- **Model:** MobileNetV2
- **Validation Accuracy:** 90.40%
- **Approach:** Deep Learning and Image Classification

*Note: Prediction scores indicate the model's match with a category. They are not guaranteed diagnoses.*

## ⚙️ Project Workflow

1. Dataset collection and organization.
2. Image preprocessing and preparation.
3. Deep Learning model training.
4. Model validation and evaluation.
5. Streamlit application development.
6. Model integration with the application.
7. Database and report generation integration.
8. Testing with plant leaf images.

## 🚀 Installation and Execution

### Step 1: Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the project folder

```bash
cd Smart_Crop_Disease_Detection
```

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

### Step 4: Activate the environment (Windows)

```bash
venv\Scripts\activate
```

### Step 5: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the application

```bash
streamlit run app.py
```

## 📁 Project Structure

```text
Smart_Crop_Disease_Detection/
│
├── database/
├── dataset/
├── models/
│   ├── best_crop_disease_model.keras
│   └── class_names.json
│
├── reports/
├── app.py
├── app_local_backup.py
├── train_model.py
├── evaluate_model.py
├── prepare_dataset.py
├── check_dataset.py
├── requirements.txt
└── README.md
```

## 🔮 Future Enhancements

- Support for additional crop varieties.
- Improved disease classification performance.
- Enhanced prediction explanations.
- Additional agricultural information and recommendations.
