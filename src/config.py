from pathlib import Path

RANDOM_STATE = 42
TARGET = "Diabetes_binary"
DATA_PATH=Path("../data/diabetes_binary_health_indicators_BRFSS2015.csv")

EDA_FEATURES = [
    "BMI", "GenHlth", "MentHlth", "PhysHlth", "Age", "Education", "Income"
]
