import statistics as stats # Importamos la librería para estadísticas
import matplotlib.pyplot as plt # Importamos la librería para hacer gráficos

# Datos del juego
lanzamientos_juan = [4, 5, 2, 6, 4]
lanzamientos_sofia = [6, 6, 1, 3, 5]

print("Análisis de los lanzamientos de Juan:")
print("Resultados:", lanzamientos_juan)

# Calculamos la media (el promedio) para ver el lanzamiento promedio
media_juan = stats.mean(lanzamientos_juan)
print(f"Lanzamiento promedio de Juan: {media_juan}")

# Calculamos la moda (el valor que más se repite) para ver el resultado más común
try:
    moda_juan = stats.mode(lanzamientos_juan)
    print(f"Lanzamiento más común de Juan: {moda_juan}")
except stats.StatisticsError:
    print("Juan no tiene un lanzamiento que se repita más que los otros.")

print("\nAnálisis de los lanzamientos de Sofía:")
print("Resultados:", lanzamientos_sofia)

# Calculamos la media
media_sofia = stats.mean(lanzamientos_sofia)
print(f"Lanzamiento promedio de Sofía: {media_sofia}")

# Calculamos la moda
try:
    moda_sofia = stats.mode(lanzamientos_sofia)
    print(f"Lanzamiento más común de Sofía: {moda_sofia}")
except stats.StatisticsError:
    print("Sofía no tiene un lanzamiento que se repita más que los otros.")

# ¡Vamos a visualizar los resultados!
jugadores = ["Juan", "Sofía"]
medias = [media_juan, media_sofia]

plt.bar(jugadores, medias, color=['blue', 'pink'])
plt.xlabel("Jugador")
plt.ylabel("Promedio de lanzamiento")
plt.title("¡El promedio de los lanzamientos!")
plt.show()

