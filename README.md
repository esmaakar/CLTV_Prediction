
#  Customer Lifetime Value (CLTV) Prediction

##  Project Overview

This project focuses on estimating **Customer Lifetime Value (CLTV)** using probabilistic modeling techniques. The goal is to predict how much value each customer will generate over a 6-month period and to segment customers based on their predicted value.

The model combines:

* **BG/NBD (Beta Geometric / Negative Binomial Distribution)** for predicting future purchase frequency
* **Gamma-Gamma model** for estimating average monetary value per transaction

These models are widely used in customer analytics and lifecycle marketing strategies.

---

## Business Objective

The main objective of this project is to:

* Predict future customer purchasing behavior
* Estimate customer lifetime monetary value
* Identify high-value customers
* Support marketing strategy and customer segmentation decisions

This enables data-driven decisions for retention, targeting, and resource allocation.

---

##  Dataset

The dataset contains **omni-channel retail transaction data (2020–2021)** including both online and offline purchases.

### Features:

* `master_id` → Unique customer ID
* `order_channel` → Purchase channel
* `first_order_date` → First purchase date
* `last_order_date` → Last purchase date
* `order_num_total_ever_online` → Total online purchases
* `order_num_total_ever_offline` → Total offline purchases
* `customer_value_total_ever_online` → Total online spend
* `customer_value_total_ever_offline` → Total offline spend
* `interested_in_categories_12` → Customer categories

---

##  Methodology

### 1. Data Preprocessing

* Outlier treatment using IQR method
* Feature engineering (total transactions & total monetary value)
* Date conversion to datetime format

### 2. CLTV Feature Engineering

* Recency calculation
* Customer age (T value)
* Frequency calculation
* Average monetary value per transaction

### 3. Modeling

#### BG/NBD Model

* Predicts expected number of future purchases
* Used for 3-month and 6-month predictions

#### Gamma-Gamma Model

* Estimates average revenue per transaction
* Used for monetary value prediction

### 4. CLTV Calculation

* Combined probabilistic model output
* 6-month CLTV estimation per customer

### 5. Customer Segmentation

* Customers divided into 4 segments using quantiles:

  * A → High value customers
  * B → Good customers
  * C → Medium value customers
  * D → Low value customers

---

##  Output

The final dataset includes:

* Expected 3-month purchases
* Expected 6-month purchases
* Expected average order value
* 6-month CLTV score
* Customer segment (A–D)

---

##  Key Insights

* A small group of customers contributes to a large portion of revenue
* CLTV-based segmentation enables targeted marketing strategies
* Predictive modeling improves long-term planning over historical analysis

---

##  Technologies Used

* Python
* Pandas
* NumPy
* Lifetimes Library
* Matplotlib

---

##  How to Run

```bash
pip install pandas lifetimes matplotlib
```

Then run:

```python
python cltv_model.py
```

---

## Future Improvements

* Hyperparameter tuning for BG/NBD and Gamma-Gamma
* Automated pipeline (Sklearn-style)
* Deployment as API (FastAPI)
* Dashboard (Power BI / Streamlit)



---


