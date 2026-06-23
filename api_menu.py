import os
from predictor import load_models, validate_input, run_prediction

MODEL_LR, MODEL_RF = load_models()

MODELS = {
    '1': (MODEL_LR, 'Regressão Logística'),
    '2': (MODEL_RF, 'Random Forest'),
}


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


def get_patient_data():
    print("\n--- Entrada de Dados do Paciente ---")
    try:
        return {
            'Pregnancies':   int(input("Número de gestações: ")),
            'Glucose':       float(input("Glicose plasmática em jejum: ")),
            'BloodPressure': float(input("Pressão arterial diastólica: ")),
            'BMI':           float(input("IMC (Índice de Massa Corporal): ")),
            'Age':           int(input("Idade: ")),
        }
    except ValueError:
        print("\n⚠️  Insira apenas valores numéricos.")
        return None


def print_result(result):
    print(f"\n--- Resultado: {result['model_used']} ---")
    print(f"Status:        {result['risk_status']}")
    print(f"Probabilidade: {result['probability_dm2'] * 100:.2f}%")
    if 'XAI_features_importance' in result:
        print("\nImportância das variáveis (coeficientes):")
        for feat, coef in sorted(result['XAI_features_importance'].items(), key=lambda x: -abs(x[1])):
            print(f"  {feat:<18} {coef:+.4f}")
        print(f"\nNota: {result['XAI_note']}")


def main_menu():
    if MODEL_LR is None or MODEL_RF is None:
        return

    while True:
        clear_screen()
        print("=" * 42)
        print("   Predição de Risco de DM2 — Menu")
        print("=" * 42)
        print("  1. Regressão Logística")
        print("  2. Random Forest")
        print("  3. Sair")
        print("-" * 42)

        choice = input("Opção: ").strip()

        if choice not in ('1', '2', '3'):
            input("Opção inválida. Pressione ENTER...")
            continue

        if choice == '3':
            print("\nAté mais!")
            break

        data = get_patient_data()
        if data is None:
            input("\nPressione ENTER para tentar novamente...")
            continue

        errors = validate_input(data)
        if errors:
            print("\n⚠️  Dados inválidos:")
            for e in errors:
                print(f"  • {e}")
            input("\nPressione ENTER para continuar...")
            continue

        model, model_name = MODELS[choice]
        result = run_prediction(model, model_name, data, lr_model=MODEL_LR)
        print_result(result)
        input("\nPressione ENTER para continuar...")


if __name__ == '__main__':
    main_menu()
