import numpy as np
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# -----------------
# 1. Generación de datos
# -----------------

# La "verdadera" relación entre horas de estudio y la nota
# (representa la "verdad" que el modelo debe aprender)
def generar_notas(horas, ruido):
    return 10 + 5 * horas + np.random.randn(len(horas)) * ruido

# Generamos datos para el conjunto de prueba (test)
# para evaluar ambos modelos de forma justa
np.random.seed(42)  # Para reproducibilidad
horas_test = np.linspace(1, 10, 50)
notas_test = generar_notas(horas_test, ruido=2)

# -----------------
# 2. Configuración de los modelos
# -----------------

# Modelo tradicional (Grande y subentrenado):
# - Pocos datos (10 estudiantes).
# - Muchas características (variables), algunas de ellas sin relación.
horas_grande = np.linspace(1, 10, 10)
notas_grande = generar_notas(horas_grande, ruido=2)

# Añadimos ruido como características extra irrelevantes (simulando más parámetros)
caracteristicas_ruido = np.random.randn(10, 20)
X_grande = np.hstack([horas_grande.reshape(-1, 1), caracteristicas_ruido])
y_grande = notas_grande

# Modelo Chinchilla (más pequeño y mejor entrenado):
# - Muchos datos (100 estudiantes).
# - Pocas características, pero relevantes (solo las horas de estudio).
horas_chinchilla = np.linspace(1, 10, 100)
notas_chinchilla = generar_notas(horas_chinchilla, ruido=2)
X_chinchilla = horas_chinchilla.reshape(-1, 1)
y_chinchilla = notas_chinchilla

print("Características y tamaños de los datos:")
print(f"Modelo Grande: {X_grande.shape[0]} datos, {X_grande.shape[1]} características.")
print(f"Modelo Chinchilla: {X_chinchilla.shape[0]} datos, {X_chinchilla.shape[1]} característica.")

# 2222222222222222222222222222222222222222222222222222222222222222222222222222222222222222
# -----------------
# 3. Entrenamiento de los modelos
# Entrenamos los dos modelos y comparamos su rendimiento tanto en los datos con los que fueron 
# entrenados como en los datos de prueba, que son nuevos y nunca antes vistos por los modelos.
# -----------------
modelo_grande = LinearRegression()
modelo_grande.fit(X_grande, y_grande)

modelo_chinchilla = LinearRegression()
modelo_chinchilla.fit(X_chinchilla, y_chinchilla)

# -----------------
# 4. Evaluación del rendimiento
# -----------------

# Hacemos las predicciones
# En datos de entrenamiento
pred_grande_train = modelo_grande.predict(X_grande)
pred_chinchilla_train = modelo_chinchilla.predict(X_chinchilla)

# En datos de prueba
# (El modelo_grande solo usa las horas de estudio, las otras 20 características son cero)
pred_grande_test = modelo_grande.predict(np.hstack([horas_test.reshape(-1, 1), np.zeros((50, 20))]))
pred_chinchilla_test = modelo_chinchilla.predict(horas_test.reshape(-1, 1))

# Calculamos el error cuadrático medio (MSE)
from sklearn.metrics import mean_squared_error

mse_grande_train = mean_squared_error(y_grande, pred_grande_train)
mse_chinchilla_train = mean_squared_error(y_chinchilla, pred_chinchilla_train)
mse_grande_test = mean_squared_error(notas_test, pred_grande_test)
mse_chinchilla_test = mean_squared_error(notas_test, pred_chinchilla_test)

print("\nResultados del rendimiento (MSE):")
print(f"Modelo Grande (entrenamiento): {mse_grande_train:.2f}")
print(f"Modelo Grande (prueba): {mse_grande_test:.2f}")
print("-" * 30)
print(f"Modelo Chinchilla (entrenamiento): {mse_chinchilla_train:.2f}")
print(f"Modelo Chinchilla (prueba): {mse_chinchilla_test:.2f}")


#3333333333333333333333333333333333333333333333333333333333333333333333

# -----------------
# 5. Visualización de los resultados
# -----------------

# Gráfico para el modelo grande
plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.scatter(horas_grande, y_grande, color='red', label='Datos de Entrenamiento (Grande)')
plt.scatter(horas_test, notas_test, color='blue', alpha=0.5, label='Datos de Prueba (Real)')
plt.plot(horas_test, pred_grande_test, color='black', label='Predicción del Modelo Grande')
plt.title(f'Modelo Grande y Subentrenado (Overfitting)\nMSE en prueba: {mse_grande_test:.2f}')
plt.xlabel('Horas de Estudio')
plt.ylabel('Nota')
plt.legend()

# Gráfico para el modelo Chinchilla
plt.subplot(1, 2, 2)
plt.scatter(horas_chinchilla, y_chinchilla, color='green', label='Datos de Entrenamiento (Chinchilla)')
plt.scatter(horas_test, notas_test, color='blue', alpha=0.5, label='Datos de Prueba (Real)')
plt.plot(horas_test, pred_chinchilla_test, color='black', label='Predicción del Modelo Chinchilla')
plt.title(f'Modelo Chinchilla (Optimizado)\nMSE en prueba: {mse_chinchilla_test:.2f}')
plt.xlabel('Horas de Estudio')
plt.ylabel('Nota')
plt.legend()
plt.tight_layout()
plt.show()
