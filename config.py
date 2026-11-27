"""
config.py - minimal configuration for the Flask backend.
"""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "ladies_dresses.csv")

HOST = "0.0.0.0"
PORT = 5000
DEBUG = True
