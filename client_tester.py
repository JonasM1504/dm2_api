import requests
import json
import time

# URL base da sua API Flask
BASE_URL = 'http://127.0.0.1:5000/predict'

# Dados de exemplo do paciente 1 (Alto Risco Esperado - Glicose Alta)
patient_data_high_risk = {
    "Pregnancies": 3,
    "Glucose": 180.0,
    "BloodPressure": 80.0,
    "BMI": 38.0,
    "Age": 55
}

# Dados de exemplo do paciente 2 (Baixo Risco Esperado)
patient_data_low_risk = {
    "Pregnancies": 0,
    "Glucose": 90.0,
    "BloodPressure": 60.0,
    "BMI": 22.5,
    "Age": 25
}

def call_api(model_endpoint, data):
    """
    Envia a requisição POST para a API e trata a resposta.
    """
    full_url = f"{BASE_URL}/{model_endpoint}"
    
    print(f"\n--- 📤 Enviando para o Modelo: {model_endpoint} ---")
    print(f"Dados do Paciente: {data}")
    
    try:
        # Envia a requisição POST com os dados JSON
        response = requests.post(full_url, json=data)
        
        # Verifica se a requisição foi bem-sucedida (código 200)
        if response.status_code == 200:
            print("\n✅ Resposta Recebida (Status 200 OK)")
            
            # Formata e exibe a resposta JSON
            response_json = response.json()
            print(json.dumps(response_json, indent=4, ensure_ascii=False))
            
            # Extrai e exibe o status de risco
            risk_status = response_json.get("risk_status", "N/A")
            probability = response_json.get("probability_dm2", 0.0)
            
            print(f"\n📢 Resultado Final: **{risk_status}** (Probabilidade: {probability:.2%})")
            
        else:
            # Em caso de erro (400, 500, etc.)
            print(f"\n❌ Erro na API. Status Code: {response.status_code}")
            print(f"Mensagem de Erro: {response.text}")
            
    except requests.exceptions.ConnectionError:
        print("\n❌ ERRO DE CONEXÃO: Verifique se a API Flask (`api_web.py`) está em execução em http://127.0.0.1:5000")
    except Exception as e:
        print(f"\n❌ Ocorreu um erro inesperado: {e}")

if __name__ == '__main__':
    
    # --- Teste 1: Regressão Logística (Alto Risco) ---
    call_api(
        model_endpoint='logistic_regression', 
        data=patient_data_high_risk
    )
    
    time.sleep(1)
    print("\n" + "="*60 + "\n")
    
    # --- Teste 2: Random Forest (Baixo Risco) ---
    call_api(
        model_endpoint='random_forest', 
        data=patient_data_low_risk
    )
    
    time.sleep(1)
    print("\n" + "="*60 + "\n")
    
    # --- Teste 3: Regressão Logística (Baixo Risco, com XAI) ---
    call_api(
        model_endpoint='logistic_regression', 
        data=patient_data_low_risk
    )