# 🔒 Credit Card Fraud Detection System — Advanced Streamlit Application  
**(ML + Streamlit + SQLite + Visualizations + Admin Dashboard + Secure Login)**

This project is an **end-to-end Credit Card Fraud Detection System** built using  
**Machine Learning (Random Forest)** and deployed as an interactive **Streamlit web app**.

It includes:
- A full authentication system (Admin/User)
- Fraud prediction with auto-filled samples
- Fraud probability **gauge meter**
- Heatmaps & data visualizations
- **SQLite-based history storage**
- Admin-only **model retraining**
- Clean UI with Dark Theme

This project is built to demonstrate how real-world financial fraud systems work,  
including: data preprocessing, prediction, probability estimation, risk visualization,  
and secured multi-user access flow.

---

# 📌 **1. Project Overview**

Credit card fraud is a major challenge in the banking and fintech industry.  
Fraudulent transactions are rare but extremely costly.  
The goal of this system is to:

### ✔ Detect whether a transaction is **Fraud** or **Not Fraud**  
### ✔ Show the **fraud probability** (0–100%)  
### ✔ Provide a clear **risk category** (Low / Medium / High)  
### ✔ Visualize patterns using:
- Class distribution charts  
- Correlation heatmaps  
- Log-scale amount distributions  

### ✔ Track every prediction in a secure **SQLite database**  
### ✔ Allow admin users to:
- Retrain the ML model  
- View important features  
- Clear/export history  

---

# 🚀 **2. Features**

## 🔐 **Authentication System**
The app includes a built-in login system:

| Role     | Username | Password   | Permissions |
|----------|----------|-------------|--------------|
| Admin    | admin    | admin123   | Full access — retrain model, clear history |
| Standard | user     | user123    | Predict & view visuals |

---

## 🔮 **Fraud Prediction Module**

### Inputs:
Features from `creditcard.csv`:  
- V1–V28  
- Amount  
- Time  

### Additional features:
✔ Auto-fill buttons  
- Random row  
- Random fraud sample  
- Random normal sample  
- Reset to medians  

✔ Clear fraud prediction output  
✔ Fraud probability  
✔ Risk category  
✔ Fraud gauge meter  
✔ Download prediction as CSV  

---

## 📊 **Visualizations Module**
The app generates important insights:

### 1️⃣ **Class distribution (Fraud vs Normal)**  
Shows imbalance in dataset.

### 2️⃣ **Correlation heatmap**  
Shows strongest influencing features.

### 3️⃣ **Amount distribution (log-scale)**  
Reveals fraud spending patterns.

---

## 🧾 **Prediction History (SQLite Database)**
Every prediction stores:

| Field | Description |
|-------|--------------|
| timestamp | When prediction was made |
| user | Which logged-in user made the prediction |
| inputs | All transaction values used for prediction |
| prediction | Fraud or Not Fraud |
| probability | Fraud probability |

Stored in:  
`predictions_history.db`

Admin can:
- Clear entire history  
- Export CSV  
- View latest 500 predictions  

---

## ⚙️ **Admin Dashboard**

Admin controls include:

### ✔ Model retraining  
Rebuilds the RandomForest model using the dataset.

### ✔ Feature Importance  
Top 20 features influencing fraud decisions.

### ✔ Dataset Summary  
Mean, median, min, max, distribution.

### ✔ History Management  
Clear SQLite DB  
Export full history  

---

# 🧠 **3. Machine Learning Model**
### Algorithm Used:
**RandomForestClassifier**  
- n_estimators = 200  
- max_depth = 12  
- random_state = 42  

### Why Random Forest?
- Works well on highly imbalanced data  
- Provides feature importance  
- Very low overfitting  
- Highly interpretable  

### Target variable:
`Class`  
- 0 = Normal  
- 1 = Fraud  

---

# 📂 **4. Project Folder Structure**
project/
│── app.py # Main application
│── creditcard.csv # Dataset
│── credit_fraud_model.pkl # Saved model (auto-created)
│── predictions_history.db # SQLite history (auto-created)
│── requirements.txt
│── README.md


---

# 📥 **5. Dataset Explanation**
The dataset must contain:
- **V1 – V28:** PCA-transformed features  
- **Amount:** Transaction value  
- **Time:** Seconds elapsed  
- **Class:** Fraud (1) / Normal (0)  
This dataset is commonly used in fraud detection research.  
It is extremely imbalanced (fraud ≈ 0.17%).  

---

# 🧭 **6. Fraud Risk Gauge Explanation**
A gauge meter is used to visualize risk:
| Probability Range | Risk Level | Interpretation |
|-------------------|------------|----------------|
| 0–40%             | Low        | Likely safe transaction |
| 40–75%            | Medium     | Suspicious activity detected |
| 75–100%           | High       | Strong fraud indicators |

The gauge color shifts dynamically:
- Green → Safe  
- Yellow → Suspicious  
- Red → Fraud  

---

# 🧪 **7. How Prediction Works (Workflow)**
User inputs → Data is validated → Model predicts →
Fraud probability computed → Gauge displayed →
Results stored in SQLite → User downloads CSV


Run the Project
streamlit run app.py

