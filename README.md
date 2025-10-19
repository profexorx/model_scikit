# Modelo Estadístico Simple — instrucciones de entorno

Este repositorio contiene un ejemplo simple de regresión lineal (`juntos_1ero_2do_3ero.py`). Aquí hay instrucciones reproducibles para instalar dependencias tanto con `pip`/`venv` como con `conda`.

## Requisitos recomendados
- Python 3.11 (probado)
- Windows PowerShell (instrucciones para PowerShell incluidas)

---

## Usando virtualenv y pip (PowerShell)

1. Crear y activar el virtualenv:

```powershell
python -m venv .venv
& .venv\Scripts\Activate.ps1
```

2. Actualizar pip y herramientas de construcción e instalar desde `requirements.txt`:

```powershell
& .venv\Scripts\python.exe -m pip install --upgrade pip setuptools wheel
& .venv\Scripts\python.exe -m pip install -r requirements.txt
```

3. Ejecutar el script:

```powershell
& .venv\Scripts\python.exe juntos_1ero_2do_3ero.py
```

---

## Usando conda (recomendado si tienes problemas de compilación en Windows)

1. Crear el entorno con `environment.yml`:

```powershell
conda env create -f environment.yml
conda activate modelo_stadistico_simple
```

2. Ejecutar el script:

```powershell
python juntos_1ero_2do_3ero.py
```

---

Notas:
- El paquete correcto es `scikit-learn` (no `sklearn`).
- Si alguna instalación intenta compilar y falla en Windows, considera instalar "Build Tools for Visual Studio" o usar `conda` para ruedas precompiladas.
