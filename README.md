# 🧠 Mental Health Prediction App  

This project is a simple web application for analyzing and predicting mental health trends using machine learning. It uses a dataset of mental health survey responses and provides a web interface for interacting with predictions.  

---

## 📂 Project Structure  

```
├── __pycache__            # Compiled Python files  
├── data/  
│   └── mental-health.csv  # Dataset used for training/testing  
├── models/                # Folder to save trained ML models  
├── templates/  
│   └── index.html         # Frontend (Flask template)  
├── app.py                 # Flask backend application  
├── mental-health.ipynb    # Jupyter Notebook for EDA & ML modeling  
```

---

## ⚙️ Features  

- Data preprocessing and analysis in Jupyter Notebook (`mental-health.ipynb`)  
- Machine learning model training & saving (`models/`)  
- Flask web app (`app.py`) to serve predictions  
- Simple frontend using HTML templates (`templates/index.html`)  
- CSV dataset for training (`data/mental-health.csv`)  

---

## 🚀 Installation & Setup  

### 1. Clone the repository  
```bash
git clone https://github.com/your-username/mental-health-app.git
cd mental-health-app
```

### 2. Create virtual environment (optional but recommended)  
```bash
python -m venv venv
source venv/bin/activate   # On Linux/Mac
venv\Scripts\activate      # On Windows
```

### 3. Install dependencies  
```bash
pip install -r requirements.txt
```

*(If `requirements.txt` is missing, you can install common dependencies manually:)*  
```bash
pip install flask pandas scikit-learn matplotlib seaborn jupyter
```

### 4. Run Jupyter Notebook (for data exploration/model training)  
```bash
jupyter notebook
```

### 5. Run the Flask app  
```bash
python app.py
```

Then open your browser at:  
👉 `http://127.0.0.1:5000/`  

---

## 📊 Dataset  

The dataset (`data/mental-health.csv`) contains survey responses related to workplace mental health, which are used for training the prediction model.  

---

## 🛠️ Tech Stack  

- **Python** (Flask, Pandas, Scikit-learn, Matplotlib, Seaborn)  
- **HTML (Jinja2 templates)** for frontend  
- **Jupyter Notebook** for model development  

---

## 📌 Future Improvements  

- Improve prediction model accuracy  
- Add interactive data visualizations in the frontend  
- Deploy app on **Heroku / AWS / Render**  
- Add authentication for multiple users  

---

## 📧 Contact

**Developer:**  
Mohamed Khaled

**Email:**  
qq11gharipqq11@gmail.com

**Project Link:**  
[https://github.com/ghreeb1/Eye_Disease.Classification](https://github.com/ghreeb1/Eye_Disease.Classification)

**LinkedIn:**  
[https://linkedin.com/in/mohamed-khaled-3a9021263](https://linkedin.com/in/mohamed-khaled-3a9021263)
