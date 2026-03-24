# 💳 Credit Card Fraud Detection using Deep Learning

## 📌 Overview

This project implements a **deep learning-based fraud detection system** using transaction-level features to classify whether a transaction is **fraudulent or legitimate**.

The model is trained on structured financial data and focuses on handling **class imbalance**, where fraudulent transactions are significantly rarer than normal ones.

---

## 🚀 Problem Statement

Credit card fraud detection is a **binary classification problem**:

* **Input:** Transaction features (amount, time, device trust, etc.)
* **Output:**

  * `0` → Legitimate
  * `1` → Fraud

### Key Challenges:

* ⚠️ Severe class imbalance
* ⚠️ High cost of false negatives (missing fraud)
* ⚠️ Noisy and overlapping feature space

---

## 📂 Project Structure

```text
.
├── notebook/
│   └── model.ipynb        # Complete pipeline (EDA → training → evaluation)
│
├── data/                  # Dataset (not included in repo)
│
├── README.md
└── .gitignore
└── requirements.txt
```

---

## 📊 Dataset

* Total samples: **10,000 transactions**

* Features include:

  * `amount`
  * `transaction_hour`
  * `merchant_category`
  * `foreign_transaction`
  * `location_mismatch`
  * `device_trust_score`
  * `velocity_last_24h`
  * `cardholder_age`

* Target:

  * `is_fraud` (0 or 1)

> Dataset is not included due to size/privacy constraints.

---

## ⚙️ Data Preprocessing

The preprocessing pipeline includes:

### 1. Feature Separation

* Input features (`X`)
* Target (`Y`)

### 2. Train-Test Split

* 80% training / 20% testing
* Stratified split to preserve class distribution

### 3. Encoding

* One-hot encoding applied to:

  * `merchant_category`

### 4. Feature Scaling

* StandardScaler applied to:

  * `amount`
  * `device_trust_score`
  * `velocity_last_24h`
  * `cardholder_age`

---

## 🧠 Model Architecture

A simple **Feedforward Neural Network (PyTorch)**:

```text
Input (11 features)
   ↓
Linear (11 → 8)
   ↓
ReLU
   ↓
Linear (8 → 1)
   ↓
Sigmoid
```

---

## 🧪 Training Details

* **Framework:** PyTorch
* **Loss Function:** BCEWithLogitsLoss
* **Optimizer:** SGD
* **Learning Rate:** 0.01
* **Epochs:** 25

---

## 📈 Evaluation Metrics

Due to class imbalance, multiple metrics are used:

* **Precision**
* **Recall**
* **F1 Score**
* **Confusion Matrix**

---

## 📊 Results

| Metric    | Value  |
| --------- | ------ |
| Precision | 0.0496 |
| Recall    | 0.9333 |
| F1 Score  | 0.0943 |

### Confusion Matrix:

```text
      Pred 0   Pred 1
True 0  1434     536
True 1     2      28
```

---

## 🔍 Key Observations

* ✅ **High Recall (93%)**

  * Model successfully detects most fraudulent transactions
* ❌ **Low Precision (~5%)**

  * Many false positives (legitimate transactions flagged as fraud)

👉 This indicates:

> The model is biased toward detecting fraud aggressively, which is common in imbalanced datasets.

---

## ⚠️ Limitations

* Poor precision leads to many false alarms
* Simple architecture limits learning capacity
* No advanced imbalance handling (e.g., SMOTE, weighted loss)
* Sigmoid used along with BCEWithLogitsLoss (can be improved)

---

## 🔮 Future Improvements

* Use **class-weighted loss** or **focal loss**
* Try deeper architectures or ensemble methods
* Implement **SMOTE / oversampling**
* Tune classification threshold more systematically
* Add ROC-AUC evaluation
* Remove Sigmoid when using BCEWithLogitsLoss (best practice)

---

## 🛠️ Tech Stack

* Python
* PyTorch
* NumPy
* Pandas
* Scikit-learn

---

## ▶️ How to Run

```bash
# Clone repository
git clone https://github.com/your-username/Credit-Card-Fraud-Detection

cd Credit-Card-Fraud-Detection

# Install dependencies
pip install -r requirements.txt

# Run notebook
jupyter notebook notebook/model.ipynb
```

---

## 🧠 Key Learning

This project demonstrates:

* Handling **imbalanced datasets**
* Building a **deep learning pipeline for tabular data**
* Understanding trade-offs between **precision and recall**

---

## 👨‍💻 Author

Piyush Garg

