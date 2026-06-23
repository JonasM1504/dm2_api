"""
Treina e salva os modelos de predição de risco de DM2.
Dataset: Pima Indians Diabetes Database (UCI / Kaggle — 768 registros reais)
Execute este script antes de rodar a API.
"""
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import joblib

DATASET_URL = (
    'https://raw.githubusercontent.com/jbrownlee/Datasets/master/'
    'pima-indians-diabetes.data.csv'
)

COLUMNS = [
    'Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness',
    'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age', 'Outcome'
]

FEATURES = ['Pregnancies', 'Glucose', 'BloodPressure', 'BMI', 'Age']
TARGET = 'Outcome'


def load_data():
    print("Baixando dataset Pima Indians Diabetes (768 registros reais)...")
    df = pd.read_csv(DATASET_URL, header=None, names=COLUMNS)
    print(f"Dataset carregado: {len(df)} registros | {df[TARGET].sum()} positivos para DM2 ({df[TARGET].mean()*100:.1f}%)")
    return df


def print_metrics(name, y_test, y_pred, y_prob):
    print(f"\n  [{name}]")
    print(f"  Acuracia:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"  Precisao:  {precision_score(y_test, y_pred):.4f}")
    print(f"  Recall:    {recall_score(y_test, y_pred):.4f}")
    print(f"  F1-Score:  {f1_score(y_test, y_pred):.4f}")
    print(f"  ROC-AUC:   {roc_auc_score(y_test, y_prob):.4f}")


def train():
    df = load_data()

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nDivisao: {len(X_train)} treino / {len(X_test)} teste")

    # Regressao Logistica com normalizacao via Pipeline
    lr_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LogisticRegression(max_iter=1000, random_state=42)),
    ])
    lr_pipeline.fit(X_train, y_train)
    print_metrics(
        'Regressao Logistica',
        y_test,
        lr_pipeline.predict(X_test),
        lr_pipeline.predict_proba(X_test)[:, 1],
    )

    # Random Forest
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    print_metrics(
        'Random Forest',
        y_test,
        rf_model.predict(X_test),
        rf_model.predict_proba(X_test)[:, 1],
    )

    joblib.dump(lr_pipeline, 'model_lr.pkl')
    joblib.dump(rf_model, 'model_rf.pkl')
    print("\nModelos salvos: model_lr.pkl e model_rf.pkl")
    print("Inicie a API com: python api_web.py")


if __name__ == '__main__':
    train()
