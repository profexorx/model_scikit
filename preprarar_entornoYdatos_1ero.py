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
