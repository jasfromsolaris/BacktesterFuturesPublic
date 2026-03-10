# -*- mode: python ; coding: utf-8 -*-
"""
PyInstaller spec file for BananaAlgo (Qt/PySide6 + WebEngine).
If the built exe fails to start (missing Qt/WebEngine), try:
  pyinstaller --collect-all PySide6 backtester.spec
"""

import os
from pathlib import Path

block_cipher = None

# Get base directory (where this spec file is located)
# Use current working directory (where build is run from)
base_dir = Path(os.getcwd()).absolute()

# Collect all data files
# Note: optimizer_templates and saved_backtests are NOT included
# These folders will be created empty at runtime by the app
# app.py is bundled as data so the frozen exe can import it (sys.path includes _MEIPASS)
_datasets = [
    (str(base_dir / 'app.py'), '.'),
    (str(base_dir / 'static'), 'static'),
    (str(base_dir / 'data'), 'data'),
    (str(base_dir / 'set-cartoon-banana-drawings-single-600nw-1205236333-removebg-preview.png'), 'static'),
    (str(base_dir / 'VERSION.txt'), '.'),
]
if (base_dir / 'app_icon.ico').exists():
    _datasets.append((str(base_dir / 'app_icon.ico'), '.'))
datas = _datasets

# Hidden imports (modules that PyInstaller might miss)
# 'app' is required: run_desktop_app imports it inside _run_server(), so it must be forced in
hiddenimports = [
    'app',
    'uvicorn.lifespan.on',
    'uvicorn.lifespan.off',
    'uvicorn.protocols.http.auto',
    'uvicorn.protocols.http.h11_impl',
    'uvicorn.protocols.http.httptools_impl',
    'uvicorn.protocols.websockets.auto',
    'uvicorn.protocols.websockets.websockets_impl',
    'uvicorn.loops.auto',
    'uvicorn.loops.asyncio',
    'uvicorn.logging',
    'fastapi',
    'fastapi.staticfiles',
    'fastapi.responses',
    'pydantic',
    'pydantic.fields',
    'pydantic.types',
    'starlette',
    'starlette.routing',
    'starlette.responses',
    'numba',
    'numba.core',
    'numba.core.types',
    'numba.core.typing',
    'numba.core.typing.templates',
    'numba.np',
    'numba.np.arraymath',
    'numba.np.linalg',
    'numpy',
    'numpy.core',
    'numpy.core._multiarray_umath',
    'numpy.linalg',
    'numpy.linalg.lapack_lite',
    'numpy.linalg._umath_linalg',
    'scipy',
    'scipy.optimize',
    'scipy.stats',
    'sklearn',
    'sklearn.ensemble',
    'sklearn.gaussian_process',
    'optuna',
    'optuna.samplers',
    'optuna.pruners',
    'optuna.trial',
    'cma',
    'psutil',
    'PySide6',
    'PySide6.QtCore',
    'PySide6.QtGui',
    'PySide6.QtWidgets',
    'PySide6.QtWebEngineCore',
    'PySide6.QtWebEngineWidgets',
]

# Binaries (DLLs and shared libraries)
binaries = []

a = Analysis(
    [str(base_dir / 'run_desktop_app.py')],
    pathex=[str(base_dir)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='BananaAlgo',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,  # Enable console to see errors during debugging
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    # Icon: .icns on macOS (add app_icon.icns for Mac build), .ico on Windows
    icon=(str(base_dir / 'app_icon.icns') if (base_dir / 'app_icon.icns').exists() else str(base_dir / 'app_icon.ico') if (base_dir / 'app_icon.ico').exists() else None),
)
