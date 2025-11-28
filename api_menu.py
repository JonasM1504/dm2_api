import joblib
import pandas as pd
import numpy as np

# Apenas para limpar a tela para um menu mais limpo
import os
def clear_screen():
    # Comando 'cls' no Windows, 'clear' em Linux/Mac
    os.system('cls' if os.name == 'nt' else 'clear')

# --- Carregar Modelos ---
try:
    model_lr = joblib.load('model_lr.pkl')
    model_rf = joblib.load('model_rf.pkl')
    print("✅ Modelos carregados com sucesso!")
except FileNotFoundError:
    print("❌ Erro: Arquivos de modelo (.pkl) não encontrados.")
    print("Execute 'python dm2_classifier.py' primeiro para treinar e salvar os modelos.")
    model_lr = None
    model_rf = None

# --- Funções de Previsão ---
def get_patient_data():
    """Coleta os dados do paciente via entrada do usuário."""
    print("\n--- 📝 Entrada de Dados do Paciente ---")
    try:
        data = {
            'Pregnancies': int(input("Número de gestações: ")),
            'Glucose': float(input("Concentração plasmática de Glicose (jejum): ")),
            'BloodPressure': float(input("Pressão Arterial Diastólica: ")),
            'BMI': float(input("Índice de Massa Corporal (IMC): ")),
            'Age': int(input("Idade: "))
        }
        return data
    except ValueError:
        print("\n⚠️ Erro: Por favor, insira valores numéricos válidos.")
        return None

def predict_risk(data, model, model_name):
    """Realiza a previsão e retorna o resultado."""
    # O modelo espera um DataFrame com as colunas na ordem correta
    input_df = pd.DataFrame([data])
    
    # Previsão (0: Não DM2, 1: DM2)
    prediction = model.predict(input_df)[0]
    
    # Probabilidade (Explicabilidade/Insights - XAI)
    # P(DM2) é a segunda coluna ([0][1])
    prob_dm2 = model.predict_proba(input_df)[0][1] 

    if prediction == 1:
        result = f"ALTO RISCO DE DM2"
    else:
        result = f"BAIXO RISCO DE DM2"

    print(f"\n--- 📊 Resultado do Modelo {model_name} ---")
    print(f"Previsão: **{result}**")
    print(f"Probabilidade de DM2: **{prob_dm2 * 100:.2f}%**")
    
    # Para Regressão Logística, mostrar o peso das variáveis (Insight)
    if model_name == "Regressão Logística":
        print("\n--- 🔬 Insights (Importância Relativa) ---")
        # Esta parte é complexa, mas tenta dar o insight que o trabalho propõe.
        features = ['Pregnancies', 'Glucose', 'BloodPressure', 'BMI', 'Age']
        coefficients = pd.Series(model.coef_[0], index=features).sort_values(ascending=False)
        print("Coeficientes (Peso no Risco):")
        print(coefficients.to_string())

# --- Menu Principal ---
def main_menu():
    if model_lr is None or model_rf is None:
        return # Sai se os modelos não carregaram
        
    while True:
        clear_screen()
        print("="*40)
        print("🔬 Predição de Risco de DM2 - Menu")
        print("="*40)
        print("1. Inserir Dados e Prever com Regressão Logística")
        print("2. Inserir Dados e Prever com Random Forest")
        print("3. Sair")
        print("-"*40)
        
        choice = input("Escolha uma opção: ")
        
        if choice == '1':
            clear_screen()
            data = get_patient_data()
            if data:
                predict_risk(data, model_lr, "Regressão Logística")
                input("\nPressione ENTER para continuar...")
        
        elif choice == '2':
            clear_screen()
            data = get_patient_data()
            if data:
                predict_risk(data, model_rf, "Random Forest")
                input("\nPressione ENTER para continuar...")

        elif choice == '3':
            print("\nObrigado por usar o sistema de triagem. Até mais!")
            break
        
        else:
            print("\nOpção inválida. Tente novamente.")
            input("Pressione ENTER para continuar...")

if __name__ == '__main__':
    main_menu()