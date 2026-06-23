import os
from flask import Flask, request, jsonify
from predictor import load_models, validate_input, run_prediction, FEATURES

app = Flask(__name__)

MODEL_LR, MODEL_RF = load_models()

MODELS = {
    'logistic_regression': (MODEL_LR, 'Regressão Logística'),
    'random_forest':       (MODEL_RF, 'Random Forest'),
}


@app.route('/')
def home():
    return jsonify({
        'status': 'online',
        'descricao': 'API de Predição de Risco de DM2',
        'endpoints': {
            'POST /predict/logistic_regression': 'Previsão com Regressão Logística',
            'POST /predict/random_forest':       'Previsão com Random Forest',
        },
        'campos_obrigatorios': FEATURES,
    })


@app.route('/predict/<model_type>', methods=['POST'])
def predict(model_type):
    if model_type.lower() not in MODELS:
        return jsonify({'error': "Modelo inválido. Use 'logistic_regression' ou 'random_forest'."}), 400

    model, model_name = MODELS[model_type.lower()]
    if model is None:
        return jsonify({'error': f'Modelo {model_name} não carregado. Execute dm2_classifier.py primeiro.'}), 503

    data = request.get_json(silent=True)
    if not data:
        return jsonify({'error': 'Corpo da requisição JSON ausente ou inválido.'}), 400

    errors = validate_input(data)
    if errors:
        return jsonify({'error': 'Dados de entrada inválidos.', 'detalhes': errors}), 400

    try:
        result = run_prediction(model, model_name, data, lr_model=MODEL_LR)
        return jsonify(result), 200
    except Exception as e:
        return jsonify({'error': f'Erro interno durante a previsão: {str(e)}'}), 500


if __name__ == '__main__':
    debug = os.getenv('FLASK_DEBUG', 'false').lower() == 'true'
    port = int(os.getenv('PORT', 5000))
    app.run(debug=debug, port=port)
