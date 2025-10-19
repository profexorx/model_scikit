import subprocess
import sys
import os
import glob
import tempfile


def test_script_crea_png(tmp_path):
    # Ejecutar el script en un subprocess usando el python del entorno actual
    script = os.path.join(os.path.dirname(__file__), '..', 'juntos_1ero_2do_3ero.py')
    script = os.path.abspath(script)
    # Usar -u para salida sin buffering
    cmd = [sys.executable, script, '--save', '--timestamp']
    env = os.environ.copy()
    # Ejecutar desde el tmp_path para que los archivos se creen allí
    proc = subprocess.run(cmd, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"Script falló: {proc.stderr}"

    # Buscar un png con prefijo result_plot_
    files = list(tmp_path.glob('result_plot_*.png'))
    assert len(files) == 1, f"No se encontró archivo result_plot_*.png en {tmp_path} (salida: {proc.stdout})"
    # El archivo encontrado debe tener tamaño mayor que 1000 bytes
    assert files[0].stat().st_size > 1000
