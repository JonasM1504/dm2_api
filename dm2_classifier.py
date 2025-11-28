import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib # Para salvar e carregar modelos

# O trabalho menciona o Pima Indians Diabetes Database.
# Você precisará baixar o arquivo CSV ou simulá-lo.
# Se for simular, pode usar dados fictícios por enquanto.

# --- Simulação de Dados (Substitua pela sua carga de dados real) ---
def load_data():
    # Colunas conforme o Pima Indians:
    # Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
    # DiabetesPedigreeFunction, Age, Outcome (0 ou 1)
    
    # URL para o dataset (se for carregar da web):
    # url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    # col_names = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DPF', 'Age', 'Outcome']
    # data = pd.read_csv(url, header=None, names=col_names)
    
    # Criando dados fictícios para demonstração
    print("Carregando dados fictícios para demonstração...")
    data = {
        'Pregnancies': [1, 5, 2, 8, 0],
        'Glucose': [148, 183, 89, 197, 120],
        'BloodPressure': [72, 64, 66, 70, 80],
        'BMI': [33.6, 23.3, 28.1, 45.8, 26.5],
        'Age': [50, 35, 25, 33, 22],
        'Outcome': [1, 0, 0, 1, 0] # 1: DM2, 0: Não DM2
    }
    df = pd.DataFrame(data)
    return df

def train_and_save_models(df):
    # Selecionar variáveis clínicas e demográficas
    features = ['Pregnancies', 'Glucose', 'BloodPressure', 'BMI', 'Age']
    X = df[features]
    y = df['Outcome']

    # Divisão treino/teste
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # 1. Regressão Logística
    print("Treinando Regressão Logística...")
    model_lr = LogisticRegression(solver='liblinear')
    model_lr.fit(X_train, y_train)
    
    # Salvar o modelo
    joblib.dump(model_lr, 'model_lr.pkl')
    print("Modelo de Regressão Logística salvo como 'model_lr.pkl'")
    
    # Avaliação (Opcional, apenas para ver a acurácia)
    y_pred_lr = model_lr.predict(X_test)
    print(f"Acurácia LR: {accuracy_score(y_test, y_pred_lr):.2f}")


    # 2. Random Forest
    print("\nTreinando Random Forest...")
    model_rf = RandomForestClassifier(n_estimators=100, random_state=42)
    model_rf.fit(X_train, y_train)
    
    # Salvar o modelo
    joblib.dump(model_rf, 'model_rf.pkl')
    print("Modelo Random Forest salvo como 'model_rf.pkl'")
    
    # Avaliação (Opcional)
    y_pred_rf = model_rf.predict(X_test)
    print(f"Acurácia RF: {accuracy_score(y_test, y_pred_rf):.2f}")

    print("\nTreinamento concluído e modelos salvos.")


if __name__ == '__main__':
    data_df = load_data()
    train_and_save_models(data_df)