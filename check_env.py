import sys
import os

sys.path.insert(0, r"C:\Users\ann\Documents\MagistersAI\Moscow_regression — streamlit")
os.chdir(r"C:\Users\ann\Documents\MagistersAI\Moscow_regression — streamlit")

print("Python:", sys.executable)
print("Version:", sys.version)

# Test imports
print("\n--- Testing imports ---")
try:
    import streamlit as st
    print("streamlit:", st.__version__, "OK")
except Exception as e:
    print("streamlit FAIL:", e)

try:
    import joblib
    print("joblib OK")
except Exception as e:
    print("joblib FAIL:", e)

try:
    import numpy as np
    print("numpy:", np.__version__, "OK")
except Exception as e:
    print("numpy FAIL:", e)

try:
    import pandas as pd
    print("pandas:", pd.__version__, "OK")
except Exception as e:
    print("pandas FAIL:", e)

try:
    import catboost
    print("catboost OK")
except Exception as e:
    print("catboost FAIL:", e)

# Test model loading
print("\n--- Testing model loading ---")
try:
    pipeline = joblib.load(r"C:\Users\ann\Documents\MagistersAI\Moscow_regression — streamlit\models\saved\best_pipeline.pkl")
    print("Pipeline loaded OK")
    print("Pipeline steps:", list(pipeline.named_steps.keys()))
except Exception as e:
    print("Pipeline FAIL:", e)

try:
    smearing = np.load(r"C:\Users\ann\Documents\MagistersAI\Moscow_regression — streamlit\models\saved\smearing_factor.npy")
    print("Smearing factor loaded:", smearing)
except Exception as e:
    print("Smearing FAIL:", e)

# Test data loading
print("\n--- Testing data loading ---")
import json
try:
    with open(r"C:\Users\ann\Documents\MagistersAI\Moscow_regression — streamlit\data\unique_values.json", "r", encoding="utf-8") as f:
        ref = json.load(f)
    print("Metro stations:", len(ref["metro_stations"]))
    print("Apt types:", len(ref["apartment_types"]))
    print("Regions:", ref["regions"])
except Exception as e:
    print("Data FAIL:", e)

print("\n--- All checks done ---")
