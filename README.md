# 🏥 Insurance Charges Predictor with 86% Score Rate 

An end-to-end machine learning project that predicts a person's **medical insurance charges** based on their profile (age, sex, BMI, number of children, and smoking status). Multiple regression models were trained and compared, with **K-Nearest Neighbors Regression (n_nabours)** selected as the best performer. The trained model is deployed through an interactive **Streamlit** web app for real-time predictions.

---

## 🎥 Demo

> Live demo: **[https://insurance-charges-estimator-2dappzqihj5xzskgrqd8eg.streamlit.app/]**

---

## ✨ Features

- Real-time insurance charge prediction from 5 simple inputs
- Clean, professional custom-styled UI (not default Streamlit theme)
- Multiple models compared before finalizing KNN Regression (Linear Regression, SVR, KNN)
- Feature scaling with `StandardScaler` for consistent predictions
- Fully reproducible — trained model, scaler, and feature columns are packaged together

---

## 🗂️ Project Structure

```
insurance-charges-predictor/
├── app.py                  # Streamlit web app
├── requirements.txt        # Python dependencies
├── Insurence_data.pkl      # Trained KNN Regressor model
├── scaler.pkl              # Fitted StandardScaler
├── columns.pkl             # Feature column order used by the model
├── insurance_2.ipynb       # Notebook: EDA, preprocessing, model training & comparison
└── README.md
```

---

## 📊 Dataset

The model was trained on the **Medical Cost Personal Dataset** (`insurance.csv`), which contains the following columns:

| Column     | Description                          |
|------------|---------------------------------------|
| `age`      | Age of the primary beneficiary        |
| `sex`      | Gender (male / female)                |
| `bmi`      | Body Mass Index                       |
| `children` | Number of dependents covered          |
| `smoker`   | Smoking status (yes / no)             |
| `region`   | Residential area in the US            |
| `charges`  | Individual medical costs billed (target) |

For the final model, the app only uses **age, sex, bmi, children, and smoker** as input features.

---

## 🧠 Model Details

Several regression models were trained and evaluated using R², MSE, and MAE:

| Model              | Notes                                  |
|---------------------|-----------------------------------------|
| Linear Regression    | Baseline model                         |
| SVR (linear kernel)  | Tested for comparison                  |
| **KNN Regressor (k=30)** | **Best performing — used in the app** |

Features were scaled with `StandardScaler` before training/prediction, and the final model, scaler, and column order were saved with `joblib` for consistent inference in the app.

---

## 🛠️ Tech Stack

- Python
- Pandas / NumPy
- scikit-learn
- Streamlit
- joblib

---

## ⚙️ Installation & Setup

**1. Clone the repository**
```bash
git clone https://github.com/<your-username>/insurance-charges-predictor.git
cd insurance-charges-predictor
```

**2. (Optional but recommended) Create a virtual environment**
```bash
python -m venv venv
source venv/bin/activate      # On Windows: venv\Scripts\activate
```

**3. Install the required dependencies**
```bash
pip install -r requirements.txt
```

**4. Run the app**
```bash
streamlit run app.py
```

**5. Open in browser**
Streamlit will print a local URL in the terminal (usually `http://localhost:8501`) — open it in your browser.

---

## ▶️ Usage

1. Enter the policyholder's **age**, **sex**, **BMI**, **number of children**, and **smoker status**.
2. Click **Predict Charges**.
3. The app instantly displays the estimated insurance charges based on the trained KNN model.

---

## 📓 Notebook

`insurance_2.ipynb` contains the full workflow: data cleaning, exploratory data analysis, feature encoding, model training/comparison, and exporting the final model, scaler, and columns.

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

## 👤 Author

Built by Ikram — feel free to connect or reach out with feedback and suggestions!
