# Marketing-Analytics-CIA-2
# Marketing Campaign Response Prediction

Predictive analytics for bank term deposit subscription — scoring customers **before** a call is made so telemarketing effort can be focused on the leads most likely to convert.

**Author:** Sthita Pragyan Khilar (2528149) — BA3
**Domain:** Marketing Analytics | **Technique:** Supervised Classification
**Dataset:** [UCI Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)

---

## Business Problem

A bank runs outbound telemarketing campaigns to sell term deposits, but only about **1 in 9 calls converts**. Every call carries a real cost in agent time and customer goodwill, which drags down marketing ROI.

**Business question:** Can we predict, before the call is made, which customers are most likely to subscribe — so the bank can prioritize high-probability leads, cut low-value calls, and improve campaign efficiency?

---

## Dataset

| Attribute | Detail |
|---|---|
| Source | UCI Machine Learning Repository — Bank Marketing Dataset |
| Records | 45,211 customers |
| Features | 17 columns (16 predictors + 1 target) |
| Feature types | Demographic (age, job, marital, education), financial (balance, housing/personal loan, default), campaign contact history (contact, day, month, campaign, pdays, previous, poutcome), call duration |
| Target | `y` — whether the customer subscribed to a term deposit (yes/no) |
| Class balance | 39,922 'no' (88.3%) vs. 5,289 'yes' (11.7%) — moderately imbalanced |

**Note on `duration`:** This column (length of the last call) is only known *after* a call is completed, so it isn't available at the moment the bank decides whom to call. It was **dropped** before modeling to avoid data leakage and keep the model deployable in a real pre-call scoring scenario.

---

## Methodology

1. **Data prep** — loaded the semicolon-delimited CSV, dropped `duration`, encoded the target as binary, one-hot encoded categorical predictors (dropping first category to avoid multicollinearity).
2. **Train/test split** — 80/20 stratified split (36,168 / 9,043 rows), `random_state=42` for reproducibility.
3. **Models trained:**

| Model | Key Configuration |
|---|---|
| Logistic Regression | `max_iter=3000`, `class_weight='balanced'` |
| Decision Tree | `max_depth=6`, `class_weight='balanced'`, `random_state=42` |
| Random Forest | `n_estimators=200`, `class_weight='balanced'`, `random_state=42` |
| XGBoost | `n_estimators=200`, `eval_metric='logloss'`, `random_state=42` |

4. **Evaluation** — Accuracy, Precision, Recall, F1-Score, and ROC-AUC (the primary selection metric, most robust under class imbalance).

---

## Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | 0.8942 | 0.6563 | 0.2004 | 0.3070 | **0.7959** |
| XGBoost | 0.8931 | 0.5901 | 0.2817 | 0.3813 | 0.7821 |
| Logistic Regression | 0.7546 | 0.2668 | 0.6276 | 0.3744 | 0.7724 |
| Decision Tree | 0.8238 | 0.3418 | 0.5463 | 0.4205 | 0.7465 |

**Best model: Random Forest** (ROC-AUC = 0.796), narrowly ahead of XGBoost (0.782).

- **Random Forest** — highest precision (66%): when it flags a customer, it's right about 2 out of 3 times, but low recall (20%) means it misses many true subscribers at the default 0.5 threshold.
- **XGBoost** — close second on ROC-AUC, with a more balanced precision/recall trade-off.
- **Logistic Regression** — highest recall (63%), catches the most true subscribers, at the cost of low precision (27%).
- **Decision Tree** — best F1-score (0.421), a simple and interpretable middle ground.

---

## Proposed Solution

Deploy **Random Forest** (with XGBoost as a close runner-up) as a pre-call lead-scoring engine:

- **Nightly/weekly scoring** of the current calling pool to generate a subscription-probability for each customer.
- **Ranked call list** — agents work down a probability-sorted list instead of calling randomly.
- **Adjustable threshold** — lower it to reach more people when call capacity allows, raise it to focus on the surest bets when capacity is tight.
- **Feedback loop** — log actual outcomes and retrain periodically as customer behavior shifts.

## Business Recommendations

- Adopt Random Forest (or XGBoost) to replace/supplement blanket outbound calling with a probability-ranked list.
- Set the decision threshold based on call center capacity, not the default 0.5 cutoff.
- Pilot with an A/B test: model-ranked list vs. current calling order, compared on realized conversion rate and cost per acquisition.
- Never use `duration` as a live model input — it isn't known before the call.
- Retrain periodically (e.g., quarterly) and combine model scores with business rules (existing relationships, do-not-call lists, regulatory constraints).

## Limitations & Future Work

- Data reflects a single Portuguese bank's 2008–2010 campaigns; may not generalize directly to other markets or time periods.
- Recall for the top models (Random Forest, XGBoost) is low at the default threshold — needs threshold tuning in production.
- No exhaustive hyperparameter tuning (grid/random search, cross-validation) was performed.
- Unexplored feature engineering — e.g., combining `pdays` and `previous` into recency/frequency features, or adding external economic indicators.
- A live pilot with financial outcome tracking would let the bank quantify ROI directly.

---

## Repository Structure

```
├── MA_CIA2_2528149.ipynb          # Full source notebook: data prep, model training, evaluation, leaderboard
├── bank-full.csv                  # UCI Bank Marketing dataset (semicolon-delimited)
├── Marketing_Campaign_Response_Prediction.pptx   # Project presentation deck
├── model_leaderboard.csv          # Output: model comparison leaderboard
├── target_distribution.png        # Output: target class distribution chart
├── confusion_matrix_*.png         # Output: confusion matrices per model
└── README.md
```

## Tech Stack

- **Language:** Python 3
- **Data handling:** pandas
- **Visualization:** matplotlib, seaborn
- **Modeling:** scikit-learn (Logistic Regression, Decision Tree, Random Forest), XGBoost
- **Environment:** Google Colab

## Reproducibility

All models were trained with a fixed random seed (`random_state=42`) and an 80/20 stratified train-test split. Results can be reproduced exactly by re-running the notebook against `bank-full.csv`.

### How to Run

```bash
pip install pandas matplotlib seaborn scikit-learn xgboost
jupyter notebook MA_CIA2_2528149.ipynb
```

Ensure `bank-full.csv` is in the same directory as the notebook before running.
