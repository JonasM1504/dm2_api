import joblib
import pandas as pd

FEATURES = ['Pregnancies', 'Glucose', 'BloodPressure', 'BMI', 'Age']

FEATURE_RANGES = {
    'Pregnancies':   (0,    20),
    'Glucose':       (44,   500),
    'BloodPressure': (24,   200),
    'BMI':           (10.0, 80.0),
    'Age':           (1,    120),
}


def load_models():
    try:
        lr = joblib.load('model_lr.pkl')
        rf = joblib.load('model_rf.pkl')
        print("✅ Modelos carregados com sucesso.")
        return lr, rf
    except FileNotFoundError:
        print("❌ Arquivos .pkl não encontrados. Execute 'python dm2_classifier.py' primeiro.")
        return None, None
    except Exception as e:
        print(f"❌ Erro ao carregar modelos: {e}")
        return None, None


def validate_input(data):
    errors = []
    for feature, (lo, hi) in FEATURE_RANGES.items():
        if feature not in data:
            errors.append(f"Campo obrigatório ausente: '{feature}'")
            continue
        val = data[feature]
        if not isinstance(val, (int, float)):
            errors.append(f"'{feature}' deve ser numérico.")
            continue
        if not (lo <= val <= hi):
            errors.append(f"'{feature}' fora do intervalo válido [{lo}, {hi}].")
    return errors


def run_prediction(model, model_name, data, lr_model=None):
    input_df = pd.DataFrame([data], columns=FEATURES)

    prediction = int(model.predict(input_df)[0])
    prob_dm2 = float(model.predict_proba(input_df)[0][1])

    result = {
        'model_used': model_name,
        'prediction_code': prediction,
        'risk_status': 'ALTO RISCO DE DM2' if prediction == 1 else 'BAIXO RISCO DE DM2',
        'probability_dm2': round(prob_dm2, 4),
    }

    if model_name == 'Regressão Logística' and lr_model is not None:
        coefs = lr_model.coef_[0]
        result['XAI_features_importance'] = {
            f: round(float(c), 4) for f, c in zip(FEATURES, coefs)
        }
        result['XAI_note'] = (
            'Valores positivos aumentam o risco. '
            'Glicose é geralmente o fator mais forte.'
        )

    return result
