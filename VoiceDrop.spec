# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for VoiceDrop portable Windows build (lightweight Audio Mode bundle)

import os

block_cipher = None

datas = [
    ("config.example.json", "."),
    ("hotwords.example.json", "."),
    ("README.md", "."),
    ("LICENSE", "."),
]
datas = [(src, dst) for src, dst in datas if os.path.exists(src)]

icon_path = "voicedrop.ico" if os.path.exists("voicedrop.ico") else None

a = Analysis(
    ["app.py"],
    pathex=[],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "PIL._tkinter_finder",
        "_sounddevice_data",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "sherpa_onnx",
        "onnxruntime",
        "matplotlib",
        "scipy",
        "pandas",
        "pytest",
        "unittest",
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="VoiceDrop",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    icon=icon_path,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="VoiceDrop",
)
