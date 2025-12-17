import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# ==============================
# 1. Load Dataset
# ==============================
data = pd.read_csv('dataset/diabetes.csv')

# ==============================
# 2. Data Preprocessing
# ==============================
# Mengganti nilai 0 yang tidak logis dengan nilai mean
kolom_tidak_logis = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
for kolom in kolom_tidak_logis:
    data[kolom] = data[kolom].replace(0, data[kolom].mean())

# ==============================
# 3. Pemisahan Fitur dan Label
# ==============================
X = data.drop('Outcome', axis=1)
y = data['Outcome']

# ==============================
# 4. Pembagian Data Training dan Testing
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ==============================
# 5. Model Decision Tree
# ==============================
model_dt = DecisionTreeClassifier(criterion='entropy', random_state=42)
model_dt.fit(X_train, y_train)

pred_dt = model_dt.predict(X_test)

# ==============================
# 6. Model Naive Bayes
# ==============================
model_nb = GaussianNB()
model_nb.fit(X_train, y_train)

pred_nb = model_nb.predict(X_test)

# ==============================
# 7. Evaluasi Model
# ==============================
print('=== Decision Tree ===')
print('Akurasi :', accuracy_score(y_test, pred_dt))
print('Confusion Matrix:\n', confusion_matrix(y_test, pred_dt))
print('Classification Report:\n', classification_report(y_test, pred_dt))

print('\n=== Naive Bayes ===')
print('Akurasi :', accuracy_score(y_test, pred_nb))
print('Confusion Matrix:\n', confusion_matrix(y_test, pred_nb))
print('Classification Report:\n', classification_report(y_test, pred_nb))
