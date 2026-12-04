Installation and Tutorial
=========================

Installation instructions given on the `wiki page <https://github.com/kylechampley/XrayPhysics/wiki>`_

Example scripts for most features can be found in the `demo folder <https://github.com/kylechampley/XrayPhysics/tree/main/demo>`_

See also `LEAP <https://github.com/LLNL/LEAP/>`_ which is a software package of 3D tomography algorithms designed to work with the XrayPhysics package

Windows build from source
-------------------------

With Visual Studio 2022 C++ Build Tools and CMake installed, run these commands
from the repository root in PowerShell:

.. code-block:: powershell

   cmake -S . -B win_build -G "Visual Studio 17 2022"
   cmake --build win_build --config Release

To use the Python bindings from the source tree, select the desired Python
interpreter in VS Code and use that interpreter's full path in PowerShell.
Add ``src`` to ``PYTHONPATH`` before running a script:

.. code-block:: powershell

   $python = "C:\path\to\selected\python.exe"
   $env:PYTHONPATH = (Resolve-Path .\src).Path
   & $python .\demo\xrayphysics_example.py
