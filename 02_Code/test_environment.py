import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import seaborn as sns
import sklearn

print("Data Mining Environment is Ready!")
print("Python:", sys.version.split()[0])
print("NumPy:", np.__version__)
print("Pandas:", pd.__version__)
print("Matplotlib:", matplotlib.__version__)
print("Seaborn:", sns.__version__)
print("Scikit-learn:", sklearn.__version__)

data_file = Path(__file__).resolve().parents[1] / "03_Datasets" / "spambase.data"
print("Spambase dataset found:", data_file.exists())