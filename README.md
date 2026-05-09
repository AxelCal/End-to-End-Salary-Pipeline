# Salary Insight API: End-to-End ML Pipeline

Este proyecto implementa una solución integral de **Machine Learning** para la estimación de salarios corporativos. El sistema abarca desde el procesamiento de datos crudos hasta el despliegue de una interfaz de predicción funcional basada en microservicios.

## Características Técnicas

El proyecto destaca por implementar un flujo de trabajo de ciencia de datos robusto y profesional:

*   **Ingeniería de Variables (Feature Engineering):** Implementación de segmentación demográfica mediante la creación de grupos de edad (Joven, Adulto, Senior) para capturar patrones no lineales en los datos salariales.
*   **Optimización de Hiperparámetros:** Uso de `GridSearchCV` para la sintonización automática del algoritmo **Random Forest**, garantizando la selección de la configuración más eficiente (n_estimators, max_depth, etc.).
*   **Validación Cruzada (K-Fold CV):** Sistema de validación con 5 particiones para asegurar que el modelo tenga una alta capacidad de generalización y mitigar el sobreajuste (*overfitting*).
*   **Preprocesamiento Automatizado:** Uso de `StandardScaler` para la normalización de variables numéricas, asegurando que el modelo sea agnóstico a las escalas de entrada.
*   **Arquitectura de Microservicio:** API REST desarrollada con **FastAPI**, optimizada para una respuesta inmediata y documentación automática.

## 🛠️ Stack Tecnológico

*   **Lenguaje:** Python 3.14
*   **Machine Learning:** Scikit-Learn, Pandas, NumPy
*   **Serialización:** Joblib
*   **Servidor Web:** FastAPI, Uvicorn


##   Guía de Uso
1. Preparación y Entrenamiento
Para procesar los datos, ejecutar la optimización de parámetros y generar los artefactos finales del modelo:

Bash
python src/modelo_ml.py
2. Despliegue de la API
Para iniciar el servicio de predicción en un entorno local:

Bash
uvicorn src.app:app --reload
3. Interfaz de Pruebas
Una vez iniciada la API, puedes acceder a la documentación interactiva (Swagger UI) y realizar pruebas de inferencia en tiempo real en:
http://127.0.0.1:8000/docs

##  Estructura del Repositorio

```text
ML-Driven Salary API/
├── data/
│   ├── empleados.csv         # Dataset de entrenamiento (30 registros)
│   ├── modelo_salarios.pkl   # Modelo optimizado exportado
│   └── scaler_salarios.pkl   # Escalador de variables guardado
├── src/
│   ├── modelo_ml.py          # Pipeline de entrenamiento y optimización
│   └── app.py                # Servidor de producción (API)
└── README.md                 # Documentación técnica

