# 🏨 Hotel Reservation Cancellation Prediction

A machine learning model that predicts whether a hotel booking will be cancelled, helping hotels optimize revenue management and resource planning.

## 🔍 Problem Statement
Hotel cancellations are a major source of revenue loss. By predicting which bookings are likely to be cancelled, hotels can take proactive steps — like overbooking strategically or targeting at-risk customers with incentives.

## 🛠️ Tech Stack
- **Python** — Pandas, NumPy, Scikit-learn
- **Visualization** — Matplotlib, Seaborn
- **Deployment** — Streamlit

## 📊 Models Used
- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Gradient Boosting

## ⚙️ Key Features Analyzed
- Lead time (days between booking and arrival)
- Number of special requests
- Previous cancellation history
- Room type reserved vs assigned
- Market segment and distribution channel

## 🚀 How to Run
```bash
pip install -r requirements.txt
streamlit run Hotel_cancl.py
```

## 📁 Project Structure
```
├── HotelReservations.ipynb     # Full EDA and model building
├── Hotel_cancl.py              # Streamlit web app
├── Hotel Reservations.csv      # Dataset
```

## 📌 Key Insights
- Lead time is the strongest predictor — longer lead time = higher cancellation risk
- Customers with previous cancellations are significantly more likely to cancel again
- Non-refundable bookings have near-zero cancellation rates

---
*Project completed as part of Data Science internship at Spinnaker Analytics LLC (2024–2025)*
