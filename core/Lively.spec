# -*- mode: python ; coding: utf-8 -*-
from PyInstaller.utils.hooks import collect_submodules

hiddenimports = ['dxcam', 'dxcam.processor.numpy_processor', 'comtypes', 'PIL.Image',
                 'numpy', 'sounddevice', 'webrtcvad', 'config', 'asr', 'voice',
                 'fast_loop', 'executor_desktop', 'stream_sampler',
                 # 2027-01-02 真全双工: duplex.py (orch 直接 import，显式列出防 --clean 分析遗漏)
                 # and aec.py (imported lazily inside voice_chat._start_worker's try/except)
                 'duplex', 'aec']
hiddenimports += collect_submodules('dxcam')


a = Analysis(
    ['D:/workbuddy/2026-12-21-16-31-09/Lively/core/main.py'],
    pathex=['D:/workbuddy/2026-12-21-16-31-09/Lively/core', 'D:/Skydive'],
    binaries=[],
    datas=[],
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='Lively',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
