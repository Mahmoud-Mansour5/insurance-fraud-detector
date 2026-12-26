# Insurance Fraud Detection

A vehicle-insurance claim fraud classifier with a Streamlit app in front of it: enter a claim, get a
fraud probability and a decision against a risk threshold.

**Live app:** https://insurance-fraud-detector-552005.streamlit.app/

## The data

`fraud_oracle.csv` — 15,420 claims, 33 columns (policy, vehicle, driver, accident and claim fields).
Fraud is about 6% of claims, so accuracy alone is a misleading score.

## The model

- Categorical fields label-encoded; a preliminary Random Forest ranks feature importance.
- The top **23 of 32** features are kept, then a Random Forest classifier is trained on a 80/20 split.
- The app scores against a **0.3 threshold** rather than 0.5, because the class is imbalanced.

| Setup | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- |
| Random Forest, 0.5 threshold | 0.908 | 0.178 | 0.146 | 0.160 |
| SMOTE + 0.3 threshold | 0.840 | 0.186 | 0.492 | 0.270 |

The second row is the point of the project: at 0.5 the model misses most fraud. Resampling plus a
lower threshold trades accuracy for recall, which is the right trade when a missed fraudulent claim
costs more than a false alarm.

## The app

- **Manual entry** — fill the claim fields, get a fraud probability and a decision line.
- **Dataset exploration** — look at the data and the model's behaviour without leaving the app.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

`fraud_model.pkl`, `label_encoders.pkl` and `selected_features.pkl` are the saved artifacts the app loads.

## Files

```
app.py                 the Streamlit app
fraud_model.ipynb      EDA, feature selection, training, evaluation
fraud_oracle.csv       the dataset
fraud_model.pkl        trained Random Forest
label_encoders.pkl     encoders for the categorical fields
selected_features.pkl  the 23 features kept
requirements.txt
```
