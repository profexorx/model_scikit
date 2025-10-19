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
