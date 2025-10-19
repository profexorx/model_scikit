import numpy as np
from sklearn.linear_model import LinearRegression
# El paquete correcto es `scikit-learn` (no `sklearn`).
# from sklearn.linear_model  import LinearRegression as lm # importo con alias lm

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
import argparse
import os
import time
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

import matplotlib
import matplotlib.pyplot as plt


def generar_notas(horas, ruido):
    return 10 + 5 * horas + np.random.randn(len(horas)) * ruido


def build_and_train(random_seed=42):
    np.random.seed(random_seed)
    horas_test = np.linspace(1, 10, 50)
    notas_test = generar_notas(horas_test, ruido=2)

    # Modelo Grande
    horas_grande = np.linspace(1, 10, 10)
    notas_grande = generar_notas(horas_grande, ruido=2)
    caracteristicas_ruido = np.random.randn(10, 20)
    X_grande = np.hstack([horas_grande.reshape(-1, 1), caracteristicas_ruido])
    y_grande = notas_grande

    # Modelo Chinchilla
    horas_chinchilla = np.linspace(1, 10, 100)
    notas_chinchilla = generar_notas(horas_chinchilla, ruido=2)
    X_chinchilla = horas_chinchilla.reshape(-1, 1)
    y_chinchilla = notas_chinchilla

    modelo_grande = LinearRegression()
    modelo_grande.fit(X_grande, y_grande)

    modelo_chinchilla = LinearRegression()
    modelo_chinchilla.fit(X_chinchilla, y_chinchilla)

    # Predicciones
    pred_grande_train = modelo_grande.predict(X_grande)
    pred_chinchilla_train = modelo_chinchilla.predict(X_chinchilla)
    pred_grande_test = modelo_grande.predict(np.hstack([horas_test.reshape(-1, 1), np.zeros((50, 20))]))
    pred_chinchilla_test = modelo_chinchilla.predict(horas_test.reshape(-1, 1))

    mse_grande_train = mean_squared_error(y_grande, pred_grande_train)
    mse_chinchilla_train = mean_squared_error(y_chinchilla, pred_chinchilla_train)
    mse_grande_test = mean_squared_error(notas_test, pred_grande_test)
    mse_chinchilla_test = mean_squared_error(notas_test, pred_chinchilla_test)

    info = {
        'horas_test': horas_test,
        'notas_test': notas_test,
        'horas_grande': horas_grande,
        'y_grande': y_grande,
        'horas_chinchilla': horas_chinchilla,
        'y_chinchilla': y_chinchilla,
        'pred_grande_test': pred_grande_test,
        'pred_chinchilla_test': pred_chinchilla_test,
        'mse_grande_train': mse_grande_train,
        'mse_chinchilla_train': mse_chinchilla_train,
        'mse_grande_test': mse_grande_test,
        'mse_chinchilla_test': mse_chinchilla_test,
    }
    return info


def plot_results(info, ax=None):
    horas_test = info['horas_test']
    notas_test = info['notas_test']
    horas_grande = info['horas_grande']
    y_grande = info['y_grande']
    horas_chinchilla = info['horas_chinchilla']
    y_chinchilla = info['y_chinchilla']
    pred_grande_test = info['pred_grande_test']
    pred_chinchilla_test = info['pred_chinchilla_test']
    mse_grande_test = info['mse_grande_test']
    mse_chinchilla_test = info['mse_chinchilla_test']

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.scatter(horas_grande, y_grande, color='red', label='Datos de Entrenamiento (Grande)')
    plt.scatter(horas_test, notas_test, color='blue', alpha=0.5, label='Datos de Prueba (Real)')
    plt.plot(horas_test, pred_grande_test, color='black', label='Predicción del Modelo Grande')
    plt.title(f'Modelo Grande y Subentrenado (Overfitting)\nMSE en prueba: {mse_grande_test:.2f}')
    plt.xlabel('Horas de Estudio')
    plt.ylabel('Nota')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.scatter(horas_chinchilla, y_chinchilla, color='green', label='Datos de Entrenamiento (Chinchilla)')
    plt.scatter(horas_test, notas_test, color='blue', alpha=0.5, label='Datos de Prueba (Real)')
    plt.plot(horas_test, pred_chinchilla_test, color='black', label='Predicción del Modelo Chinchilla')
    plt.title(f'Modelo Chinchilla (Optimizado)\nMSE en prueba: {mse_chinchilla_test:.2f}')
    plt.xlabel('Horas de Estudio')
    plt.ylabel('Nota')
    plt.legend()
    plt.tight_layout()


def main(argv=None):
    parser = argparse.ArgumentParser(description='Comparación modelos: Grande vs Chinchilla')
    parser.add_argument('--save', action='store_true', help='Guardar la figura en lugar de mostrarla')
    parser.add_argument('--show', action='store_true', help='Mostrar la figura (si hay GUI)')
    parser.add_argument('--timestamp', action='store_true', help='Añadir timestamp al nombre del archivo guardado')
    args = parser.parse_args(argv)

    info = build_and_train()

    # Imprimir resultados
    print('Características y tamaños de los datos:')
    print(f"Modelo Grande: {info['horas_grande'].shape[0]} datos, 21 características.")
    print(f"Modelo Chinchilla: {info['horas_chinchilla'].shape[0]} datos, 1 característica.")
    print('\nResultados del rendimiento (MSE):')
    print(f"Modelo Grande (entrenamiento): {info['mse_grande_train']:.2f}")
    print(f"Modelo Grande (prueba): {info['mse_grande_test']:.2f}")
    print('-' * 30)
    print(f"Modelo Chinchilla (entrenamiento): {info['mse_chinchilla_train']:.2f}")
    print(f"Modelo Chinchilla (prueba): {info['mse_chinchilla_test']:.2f}")

    # Plot
    if args.save:
        # usar backend no interactivo para guardar sin GUI
        matplotlib.use('Agg')
        plot_results(info)
        fname = 'result_plot.png'
        if args.timestamp:
            ts = time.strftime('%Y%m%d-%H%M%S')
            fname = f"result_plot_{ts}.png"
        plt.savefig(fname)
        print(f'Figura guardada en {fname}')
        plt.close()
    elif args.show:
        # mostrar (si hay GUI disponible)
        plot_results(info)
        plt.show()
    else:
        # por defecto, guardar sin timestamp
        matplotlib.use('Agg')
        plot_results(info)
        plt.savefig('result_plot.png')
        print('Figura guardada en result_plot.png')
        plt.close()


if __name__ == '__main__':
    main()
