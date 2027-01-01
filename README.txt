MACHINE FAILURE PREDICTION - SIMPLE WINDOWS VERSION
===================================================

HOW TO RUN
----------
1. Extract the ZIP file completely.
2. Open the extracted folder.
3. Double-click START_HERE.bat.
4. On the first run, it creates a private .venv and installs packages.
   Internet is required only to install the packages.
5. It then runs the model automatically. Results appear in the outputs folder.

REQUIREMENTS
------------
- Windows 10 or 11
- Python 3.10, 64-bit, with the Python Launcher (py)
- Internet connection for first-time package installation

FILES
-----
START_HERE.bat  Double-click this to set up and run everything.
main.py         Model training and evaluation code.
ai4i2020.csv    Bundled 10,000-row practice dataset.
requirements.txt Pinned Python package versions.

RUN AGAIN
---------
Double-click START_HERE.bat again. It reuses the .venv and runs the project.

DATASET NOTE
------------
The included CSV is a generated synthetic practice dataset using the AI4I
2020 Predictive Maintenance column structure. It is NOT the original UCI
AI4I dataset and is NOT the private dataset from the Saarthi360 exam.

MODEL NOTE
----------
The false-negative and false-positive costs in main.py are illustrative
assumptions. Replace them with real maintenance and downtime costs before
making operational decisions.
