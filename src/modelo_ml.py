import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score

# --- 1. CARGA Y LIMPIEZA ---
def cargar_datos():
    ruta = os.path.join(os.path.dirname(__file__), "..", "data", "empleados.csv")
    return pd.read_csv(ruta)

# --- 2. FEATURE ENGINEERING (Día 21) ---
def preparar_datos(df):
    # Creamos categorías de edad para ayudar al modelo
    df["edad_grupo"] = pd.cut(
        df["edad"],
        bins=[0, 25, 40, 100],
        labels=["Joven", "Adulto", "Senior"]
    )
    # One-Hot Encoding para departamentos y grupos de edad
    df = pd.get_dummies(df, columns=["departamento", "edad_grupo"])
    
    X = df.drop(columns=["nombre", "salario"])
    y = df["salario"]
    return train_test_split(X, y, test_size=0.3, random_state=42)

# --- 3. OPTIMIZACIÓN CON GRID SEARCH Y CV  ---
def optimizar_modelo(X_train, y_train):
    print("\n Iniciando búsqueda del mejor modelo (GridSearchCV + CV)...")
    
    modelo_base = RandomForestRegressor(random_state=42)
    
    # Definimos la malla de hiperparámetros
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [None, 10, 20],
        "min_samples_split": [2, 5, 10]
    }
    
    # GridSearch aplica Cross Validation (cv=5) internamente
    grid = GridSearchCV(
        estimator=modelo_base,
        param_grid=param_grid,
        cv=5,
        scoring="r2",
        n_jobs=-1
    )
    
    grid.fit(X_train, y_train)
    print(f" Mejores parámetros: {grid.best_params_}")
    return grid.best_estimator_

# --- 4. MOTOR PRINCIPAL ---
def main():
    # A. Cargar y Preparar
    df = cargar_datos()
    X_train, X_test, y_train, y_test = preparar_datos(df)
    
    # B. Escalado (Fundamental para producción)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # C. Optimizar y Entrenar
    mejor_modelo = optimizar_modelo(X_train_scaled, y_train)
    
    # D. Evaluación Final (El momento de la verdad)
    predicciones = mejor_modelo.predict(X_test_scaled)
    r2 = r2_score(y_test, predicciones)
    mae = mean_absolute_error(y_test, predicciones)
    
    print(f"\n RESULTADOS FINALES:")
    print(f"R² Score: {r2:.4f}")
    print(f"Error Promedio (MAE): ${mae:.2f}")

    # E. Guardar Activos
    ruta_data = os.path.join(os.path.dirname(__file__), "..", "data")
    joblib.dump(mejor_modelo, os.path.join(ruta_data, "modelo_salarios.pkl"))
    joblib.dump(scaler, os.path.join(ruta_data, "scaler_salarios.pkl"))
    print("\n Modelo y Escalador guardados. ¡Listo para la API!")

if __name__ == "__main__":
    main()