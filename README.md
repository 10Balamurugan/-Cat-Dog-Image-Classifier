# 🐱🐶 Cat & Dog Image Classifier

An end-to-end deep learning project that classifies images as either **cats** or **dogs** using Convolutional Neural Networks (CNN) with Transfer Learning. The model is deployed as an interactive **Streamlit web application** for real-time image prediction.

---

## 📌 Project Overview

| Field | Details |
|---|---|
| **Type** | Binary Image Classification |
| **Domain** | Computer Vision |
| **Model** | CNN with Transfer Learning (VGG16 / MobileNetV2) |
| **Framework** | TensorFlow / Keras |
| **Deployment** | Streamlit Web App |
| **Dataset** | Kaggle Dogs vs. Cats Dataset |

---

## 🎯 Objectives

- Build a deep learning model to accurately classify cat and dog images
- Apply Transfer Learning to leverage pretrained CNN weights for improved performance
- Deploy a user-friendly Streamlit app for real-time image upload and prediction
- Visualize model confidence scores for practical computer vision demonstration

---

## 🗂️ Project Structure

```
cat-dog-classifier/
│
├── app.py                  # Streamlit web application
├── model/
│   ├── train.py            # Model training script
│   ├── model.h5            # Saved trained model
│   └── evaluate.py         # Model evaluation script
│
├── dataset/
│   ├── train/
│   │   ├── cats/           # Training cat images
│   │   └── dogs/           # Training dog images
│   └── test/
│       ├── cats/           # Test cat images
│       └── dogs/           # Test dog images
│
├── notebooks/
│   └── Cat_Dog_Classifier.ipynb   # Jupyter notebook (EDA + training)
│
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

---

## 🧠 Model Architecture

### Transfer Learning with VGG16 / MobileNetV2

```
Input Image (224 x 224 x 3)
        ↓
Pretrained Base Model (VGG16 / MobileNetV2)
  - Frozen convolutional layers
  - Pretrained on ImageNet weights
        ↓
Global Average Pooling
        ↓
Dense Layer (256 units, ReLU)
        ↓
Dropout Layer (0.5)
        ↓
Output Layer (1 unit, Sigmoid)
        ↓
   Cat / Dog
```

---

## ⚙️ Tech Stack

| Category | Tools / Libraries |
|---|---|
| **Language** | Python 3.8+ |
| **Deep Learning** | TensorFlow, Keras |
| **Image Processing** | OpenCV, PIL (Pillow) |
| **Data Handling** | NumPy, Pandas |
| **Visualization** | Matplotlib, Seaborn |
| **Web App** | Streamlit |
| **Model Saving** | HDF5 (.h5) |

---

## 📊 Dataset

- **Source:** [Kaggle Dogs vs. Cats](https://www.kaggle.com/c/dogs-vs-cats/data)
- **Total Images:** 25,000 (12,500 cats + 12,500 dogs)
- **Image Size:** Resized to 224 × 224 pixels
- **Split:** 80% Training | 10% Validation | 10% Testing

### Data Augmentation Applied
- Horizontal Flip
- Rotation (up to 20°)
- Zoom (up to 20%)
- Width & Height Shift
- Shear Transformation

---

## 🔧 Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/cat-dog-classifier.git
cd cat-dog-classifier
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac/Linux
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

Download the dataset from [Kaggle](https://www.kaggle.com/c/dogs-vs-cats/data) and place it inside the `dataset/` folder as shown in the project structure above.

---

## 🚀 Run the Project

### Train the Model

```bash
python model/train.py
```

### Launch the Streamlit App

```bash
streamlit run app.py
```

Open your browser and navigate to `http://localhost:8501`

---

## 🌐 Streamlit App Features

- 📤 **Image Upload** — Upload any JPG/PNG image of a cat or dog
- 🔍 **Real-Time Prediction** — Instantly classifies the uploaded image
- 📊 **Confidence Score** — Displays prediction probability (e.g., 94.3% Dog)
- 🖼️ **Image Preview** — Shows the uploaded image alongside the result
- 🔄 **Reset Option** — Clear and upload a new image easily

---

## 📈 Model Performance

| Metric | Score |
|---|---|
| **Training Accuracy** | ~97% |
| **Validation Accuracy** | ~94% |
| **Test Accuracy** | ~93% |
| **Loss Function** | Binary Crossentropy |
| **Optimizer** | Adam |

> Results may vary slightly depending on the base model and number of epochs used.

---

## 📉 Training Curves

Training and validation accuracy/loss curves are plotted during training and saved in the `notebooks/` folder for reference.

---

## 🧪 Sample Predictions

| Image | Prediction | Confidence |
|---|---|---|
| 🐱 Cat image | Cat | 96.2% |
| 🐶 Dog image | Dog | 94.8% |
| 🐱 Cat image | Cat | 91.5% |

---

## 📦 Requirements

```
tensorflow>=2.10.0
keras>=2.10.0
streamlit>=1.20.0
numpy>=1.23.0
pandas>=1.5.0
pillow>=9.0.0
opencv-python>=4.7.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
```

Install all at once:

```bash
pip install -r requirements.txt
```

---

## 🔮 Future Improvements

- [ ] Add support for multi-class classification (breeds)
- [ ] Integrate Grad-CAM for visual explainability
- [ ] Deploy on Hugging Face Spaces or Streamlit Cloud
- [ ] Add batch image prediction feature
- [ ] Improve UI with custom CSS styling

---

## 🙋‍♂️ Author

**Balamurugan**
- 📧 Email: balamuruga1127@gmail.com
- 💼 LinkedIn: linkedin.com/in/10balamurugan
- 🐙 GitHub: github.com/10Balamurugan


---

## 🌟 Acknowledgements

- [Kaggle Dogs vs. Cats Dataset](https://www.kaggle.com/c/dogs-vs-cats)
- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Transfer Learning Guide](https://keras.io/guides/transfer_learning/)
- [Streamlit Documentation](https://docs.streamlit.io/)
