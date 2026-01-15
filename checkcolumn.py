import pandas as pd

# Define correct column names for the dataset
columns = ['target', 'ids', 'date', 'flag', 'user', 'text']

# Load dataset with specified column names
df = pd.read_csv("training.1600000.processed.noemoticon.csv", 
                 encoding='latin-1', 
                 names=columns)

print("✅ Dataset loaded successfully!")
print("Shape of dataset:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())

