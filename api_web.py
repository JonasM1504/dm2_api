import joblib
import pandas as pd
from flask import Flask, request, jsonify

# 1. Configuração do Flask
app = Flask(__name__)

# 2. Carregar Modelos (feito uma única vez ao iniciar a API)
try:
    MODEL_LR = joblib.load('model_lr.pkl')
    MODEL_RF = joblib.load('model_rf.pkl')
    # O trabalho utiliza estas features, que devem ser mantidas na ordem correta
    FEATURES = ['Pregnancies', 'Glucose', 'BloodPressure', 'BMI', 'Age']
    print("✅ Modelos carregados e API pronta.")
except FileNotFoundError:
    print("❌ Erro: Arquivos de modelo (.pkl) não encontrados. Execute 'dm2_classifier.py' primeiro.")
    # Permite que o Flask inicie, mas as rotas de previsão falharão
    MODEL_LR = None
    MODEL_RF = None
    FEATURES = []
except Exception as e:
    print(f"❌ Erro ao carregar modelos: {e}")
    MODEL_LR = None
    MODEL_RF = None
    FEATURES = []


# 3. Função de Previsão Principal
def get_prediction(model, data_json, model_name):
    """
    Recebe os dados JSON, transforma em DataFrame e executa a previsão.
    """
    try:
        # Cria um DataFrame a partir dos dados recebidos, garantindo a ordem das FEATURES
        input_data = pd.DataFrame([data_json], columns=FEATURES)

        # Previsão binária (0 ou 1)
        prediction = int(model.predict(input_data)[0])
        
        # Probabilidade (XAI - Explicabilidade)
        # Probabilidade de ser 1 (DM2)
        prob_dm2 = float(model.predict_proba(input_data)[0][1]) 

        risk_label = "ALTO RISCO DE DM2" if prediction == 1 else "BAIXO RISCO DE DM2"
        
        # Estrutura do resultado
        result = {
            "model_used": model_name,
            "prediction_code": prediction,
            "risk_status": risk_label,
            "probability_dm2": round(prob_dm2, 4)
        }
        
        # Adicionar o insight de Explicabilidade (XAI) para Regressão Logística
        if model_name == "Regressão Logística":
            coefficients = MODEL_LR.coef_[0]
            # Cria um dicionário com a importância de cada variável
            importance = {feature: round(float(coef), 4) for feature, coef in zip(FEATURES, coefficients)}
            result["XAI_features_importance"] = importance
            result["XAI_note"] = "Valores positivos aumentam o risco. Glicose é geralmente o fator mais forte."

        return result, 200 # Retorna o resultado e o código HTTP 200 (OK)

    except KeyError:
        return {"error": "Dados de entrada incompletos. Verifique se todas as chaves obrigatórias estão presentes.", "required_features": FEATURES}, 400
    except Exception as e:
        return {"error": f"Ocorreu um erro interno durante a previsão: {str(e)}"}, 500


# 4. Definição das Rotas (Endpoints)

@app.route('/')
def home():
    """Rota inicial para verificar se a API está funcionando."""
    return "API de Predição de Risco de DM2 (Machine Learning) está rodando. Use /predict/<modelo> com dados POST."

@app.route('/predict/<model_type>', methods=['POST'])
def predict(model_type):
    """Rota unificada para fazer previsões."""
    
    # Verifica o tipo de modelo solicitado na URL
    if model_type.lower() == 'logistic_regression':
        if MODEL_LR is None:
             return {"error": "Modelo de Regressão Logística não carregado."}, 503
        model = MODEL_LR
        model_name = "Regressão Logística"
    elif model_type.lower() == 'random_forest':
        if MODEL_RF is None:
             return {"error": "Modelo Random Forest não carregado."}, 503
        model = MODEL_RF
        model_name = "Random Forest"
    else:
        return {"error": "Modelo inválido. Use 'logistic_regression' ou 'random_forest'."}, 400

    # Recebe o JSON da requisição
    data = request.get_json(silent=True)
    if not data:
        return {"error": "Nenhum dado JSON recebido."}, 400

    # Executa a função de previsão
    result, status_code = get_prediction(model, data, model_name)
    return jsonify(result), status_code

# 5. Execução do Servidor
if __name__ == '__main__':
    # Para rodar no VS Code, o modo 'debug=True' é útil
    app.run(debug=True)