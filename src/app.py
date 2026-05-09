from fastapi import FastAPI
import pandas as pd
import joblib
import os

# --- 1. CONFIGURACIÓN DE LA APP ---
app = FastAPI(
    title="Salary Insight API",
    description="API profesional para la estimación de salarios basada en ML (Random Forest + GridSearchCV)",
    version="2.0.0"
)

# --- 2. CARGA DE ACTIVOS CON RUTA SEGURA ---
ruta_actual = os.path.dirname(os.path.abspath(__file__))
ruta_modelo = os.path.normpath(os.path.join(ruta_actual, "..", "data", "modelo_salarios.pkl"))
ruta_scaler = os.path.normpath(os.path.join(ruta_actual, "..", "data", "scaler_salarios.pkl"))

try:
    modelo = joblib.load(ruta_modelo)
    scaler = joblib.load(ruta_scaler)
    print(" Modelo y Escalador cargados exitosamente.")
except Exception as e:
    print(f" Error crítico al cargar activos: {e}")
    # Nota: No lanzamos el error aquí para permitir que la app inicie y muestre errores controlados

@app.get("/")
def home():
    return {"mensaje": "Bienvenido a Salary Insight API. Ve a /docs para probarla."}

@app.get("/predict")
def predict(edad: int, departamento: str):
    # --- 3. VALIDACIÓN DE ENTRADA ---
    deptos_validos = {
        "IT": "IT",
        "MARKETING": "Marketing",
        "VENTAS": "Ventas",
        "MKT": "Marketing"
    }
    
    depto_upper = departamento.strip().upper()

    if edad < 18 or edad > 80:
        return {"estatus": "error", "mensaje": "La edad debe estar entre 18 y 80 años."}

    if depto_upper not in deptos_validos:
        return {
            "estatus": "error", 
            "mensaje": f"Departamento '{departamento}' no reconocido. Usa: IT, Marketing o Ventas."
        }

    # --- 4. REPLICAR FEATURE ENGINEERING ---
    grupo_edad = "Joven" if edad <= 25 else "Adulto" if edad <= 40 else "Senior"

    # --- 5. ESTRUCTURA DE COLUMNAS (Exacta al entrenamiento) ---
    columnas_finales = [
        "edad", 
        "departamento_IT", "departamento_Marketing", "departamento_Ventas",
        "edad_grupo_Joven", "edad_grupo_Adulto", "edad_grupo_Senior"
    ]
    
    datos_para_df = {col: 0 for col in columnas_finales}
    datos_para_df["edad"] = edad
    
    # Activación de variables Dummy
    depto_formateado = deptos_validos[depto_upper]
    datos_para_df[f"departamento_{depto_formateado}"] = 1
    datos_para_df[f"edad_grupo_{grupo_edad}"] = 1

    # --- 6. PROCESAMIENTO Y PREDICCIÓN ---
    try:
        df_input = pd.DataFrame([datos_para_df])[columnas_finales]
        
        # Escalado y Predicción
        df_escalado = scaler.transform(df_input)
        pred = modelo.predict(df_escalado)
        
        return {
            "estatus": "exitoso",
            "resultado": {
                "salario_estimado": round(float(pred[0]), 2),
                "moneda": "USD",
                "detalles": {
                    "edad": edad,
                    "segmento": grupo_edad,
                    "departamento": depto_formateado
                }
            }
        }
    except Exception as e:
        return {"estatus": "error", "mensaje": f"Error en el motor de predicción: {str(e)}"}