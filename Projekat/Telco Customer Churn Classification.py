import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
# ---------------------------------------------------------------
# Funkcija za evaluaciju modela
# ---------------------------------------------------------------
def evaluate_model(model, X_test, y_test, name, scaled=False, results_list=None, show_cm=True):
    X_input = X_test_scaled if scaled else X_test
    y_pred = model.predict(X_input)

    print(f"\n=== {name} ===")
    if hasattr(model, "best_params_"):
        print("Najbolji parametri:", model.best_params_)
    print(classification_report(y_test, y_pred, zero_division=0))

    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    if results_list is not None:
        results_list.append({"Model": name, "F1_Churn": report['1']['f1-score']})

    if show_cm:
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["No Churn", "Churn"])
        disp.plot(cmap='Blues')
        plt.title(f"Confusion Matrix - {name}")
        plt.tight_layout()
        plt.show()

# ---------------------------------------------------------------
# Funkcija za predikciju sa fiksnim pragom
# ---------------------------------------------------------------
def predict_with_threshold(model, X, threshold=0.5, scaled=False):
    X_input = X_test_scaled if scaled else X
    y_proba = model.predict_proba(X_input)[:, 1]
    return (y_proba >= threshold).astype(int)

# ---------------------------------------------------------------
# 1. Učitavanje i čišćenje podataka
# ---------------------------------------------------------------
DATA_PATH = r'C:\Users\Hp\Documents\projekat sausau\telco_data.csv'
df = pd.read_csv(DATA_PATH)

df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df.dropna(subset=['TotalCharges'], inplace=True)
df.drop(['customerID', 'gender'], axis=1, inplace=True)

df.drop_duplicates(inplace=True)

df['ChargeRatio'] = df['MonthlyCharges'] / (df['TotalCharges'] + 1)
df['TenureGroup'] = pd.cut(df['tenure'], bins=[0, 12, 24, 48, 72], labels=False)

binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling', 'Churn']
for col in binary_cols:
    df[col] = LabelEncoder().fit_transform(df[col])

df = pd.get_dummies(df, columns=[
    'MultipleLines', 'InternetService', 'OnlineSecurity', 'OnlineBackup',
    'DeviceProtection', 'TechSupport', 'StreamingTV', 'StreamingMovies',
    'Contract', 'PaymentMethod'
])

# ---------------------------------------------------------------
# Korelaciona matrica - analiza numeričkih kolona
# ---------------------------------------------------------------
def draw_correlation_heatmap(df, title):
    corr_matrix = df.corr().round(2)

    if 'Churn' in corr_matrix.columns:
        sorted_cols = corr_matrix['Churn'].abs().sort_values(ascending=False).index
        corr_matrix = corr_matrix.loc[sorted_cols, sorted_cols]

    plt.figure(figsize=(16, 14))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.8}
    )
    plt.title(title, fontsize=18)
    plt.xticks(rotation=45, ha='right', fontsize=10)
    plt.yticks(rotation=0, fontsize=10)
    plt.tight_layout()
    plt.show()
# Samo numeričke kolone
df_numeric = df.select_dtypes(include='number')

# Crtanje matrice
draw_correlation_heatmap(df_numeric, "Korelaciona matrica - Telco podaci")

# ---------------------------------------------------------------
# 2. Podela na trening i test skup + skaliranje
# ---------------------------------------------------------------
X = df.drop(columns=['Churn'])
y = df['Churn']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------------
# 3. Definisanje modela
# ---------------------------------------------------------------
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "XGBoost": XGBClassifier(eval_metric='logloss', random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=5000, class_weight='balanced', random_state=42)
}
# ---------------------------------------------------------------
# 4. Evaluacija osnovnih modela
# ---------------------------------------------------------------
print("\n=== REZULTATI OSNOVNIH MODELA ===\n")
results = []

for name, model in models.items():
    scaled = name in ["Logistic Regression"]
    model.fit(X_train_scaled if scaled else X_train, y_train)
    evaluate_model(model, X_test, y_test, name, scaled=scaled, results_list=results)

# ---------------------------------------------------------------
# 5. RandomizedSearchCV za Random Forest
# ---------------------------------------------------------------
rf_params = {
    'n_estimators': [100, 200, 300],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'max_features': ['sqrt', 'log2'],
    'class_weight': ['balanced']
}

rf_random = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_distributions=rf_params,
    n_iter=30,
    scoring='f1',
    cv=5,
    n_jobs=-1,
    verbose=1,
    random_state=42
)

rf_random.fit(X_train, y_train)
rf_best = rf_random.best_estimator_
evaluate_model(rf_best, X_test, y_test, "Random Forest (opt)", results_list=results)

# ---------------------------------------------------------------
# 6. GridSearchCV za XGBoost
# ---------------------------------------------------------------
xgb_params = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5, 7],
    'learning_rate': [0.05, 0.1, 0.2],
    'scale_pos_weight': [1, 3, 5],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

xgb_grid = GridSearchCV(
    estimator=XGBClassifier(eval_metric='logloss', random_state=42),
    param_grid=xgb_params,
    scoring='f1',
    cv=5,
    n_jobs=-1,
    verbose=1
)

xgb_grid.fit(X_train, y_train)
xgb_best = xgb_grid.best_estimator_
evaluate_model(xgb_best, X_test, y_test, "XGBoost (opt)", results_list=results)

# ---------------------------------------------------------------
# 7. GridSearchCV za Logistic Regression
# ---------------------------------------------------------------
lr_params = {
    'C': [0.1, 1, 10],
    'penalty': ['l2'],
    'class_weight': ['balanced']
}

lr_grid = GridSearchCV(
    estimator=LogisticRegression(max_iter=5000, solver='lbfgs', random_state=42),
    param_grid=lr_params,
    scoring='f1',
    cv=5,
    n_jobs=-1,
    verbose=1
)

lr_grid.fit(X_train_scaled, y_train)
lr_best = lr_grid.best_estimator_
evaluate_model(lr_best, X_test, y_test, "Logistic Regression (opt)", scaled=True, results_list=results)

# ---------------------------------------------------------------
# 8. Evaluacija sa fiksnim pragovima
# ---------------------------------------------------------------
# XGBoost tuned
y_pred_xgb_tuned = predict_with_threshold(xgb_best, X_test, threshold=0.57)
report_xgb_tuned = classification_report(y_test, y_pred_xgb_tuned, output_dict=True, zero_division=0)
results.append({"Model": "XGBoost (opt tuned)", "F1_Churn": report_xgb_tuned['1']['f1-score']})
print("\n=== XGBoost (opt tuned) ===")
print(classification_report(y_test, y_pred_xgb_tuned, zero_division=0))

cm_xgb_tuned = confusion_matrix(y_test, y_pred_xgb_tuned)
disp_xgb_tuned = ConfusionMatrixDisplay(confusion_matrix=cm_xgb_tuned, display_labels=["No Churn", "Churn"])
disp_xgb_tuned.plot(cmap='Blues')
plt.title("Confusion Matrix - XGBoost (opt tuned)")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# 9. Vizualizacija F1-score za churn (uključujući tuned modele)
# ---------------------------------------------------------------
results_df = pd.DataFrame(results).sort_values(by="F1_Churn", ascending=False)
plt.figure(figsize=(10, 6))
sns.barplot(x="F1_Churn", y="Model", data=results_df, palette="mako", hue="Model", legend=False)
for i, v in enumerate(results_df["F1_Churn"]):
    plt.text(v + 0.01, i, f"{v:.2f}", color='black', va='center')
plt.title("Uporedna F1-score vrednost za Churn (klasa 1)")
plt.xlabel("F1-score za Churn")
plt.tight_layout()
plt.show()

# ---------------------------------------------------------------
# Feature Importance za najbolje modele
# ---------------------------------------------------------------
# 1. XGBoost (opt tuned)
xgb_importance = pd.Series(xgb_best.feature_importances_, index=X.columns)
xgb_top = xgb_importance.sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 5))
sns.barplot(x=xgb_top.values, y=xgb_top.index, palette="flare", hue=xgb_top.index, legend=False)
plt.title("Top 10 Feature Importance - XGBoost (opt tuned)")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

# 3. Logistic Regression (opt)
lr_coeffs = pd.Series(lr_best.coef_[0], index=X.columns)
lr_top = lr_coeffs.abs().sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 5))
sns.barplot(x=lr_top.values, y=lr_top.index, palette="rocket", hue=lr_top.index, legend=False)
plt.title("Top 10 Coefficients - Logistic Regression (opt)")
plt.xlabel("Absolute Coefficient Value")
plt.tight_layout()
plt.show()

# 4. Logistic Regression (basic)
lr_basic_coeffs = pd.Series(models["Logistic Regression"].coef_[0], index=X.columns)
lr_basic_top = lr_basic_coeffs.abs().sort_values(ascending=False).head(10)

plt.figure(figsize=(8, 5))
sns.barplot(x=lr_basic_top.values, y=lr_basic_top.index, palette="coolwarm", hue=lr_basic_top.index, legend=False)
plt.title("Top 10 Coefficients - Logistic Regression (basic)")
plt.xlabel("Absolute Coefficient Value")
plt.tight_layout()
plt.show()
