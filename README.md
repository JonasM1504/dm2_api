# 🔬 API de Predição de Risco de Diabetes Mellitus Tipo 2 (DM2)

Este projeto implementa uma **API Web** leve, utilizando **Flask** e modelos de **Machine Learning (ML)** treinados no *Pima Indians Diabetes Database*, para prever o risco individual de desenvolvimento de Diabetes Mellitus Tipo 2 (DM2). O foco principal é servir como uma ferramenta de **apoio à decisão clínica (CDS)** na Atenção Primária, com ênfase na **Explicabilidade (XAI)**.

## 🌟 Funcionalidades Principais

* **Modelos ML:** Implementação e comparação entre **Regressão Logística** e **Random Forest**, conforme sugerido no trabalho.
* **API RESTful:** Rota de previsão (`/predict/<modelo>`) que aceita dados do paciente via JSON e retorna o status de risco.
* **Explicabilidade (XAI):** O resultado da **Regressão Logística** inclui *insights* sobre a importância relativa dos fatores de risco (coeficientes).
* **Triagem:** Suporta a identificação proativa e focada de indivíduos em alto risco.

---

## ⚙️ Pré-requisitos

Para rodar o projeto, você precisa ter o **Python (3.7+)** instalado no seu sistema.

### Dependências

Instale as bibliotecas necessárias listadas no `requirements.txt`:

```bash
pip install -r requirements.txt
```
