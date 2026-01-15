import pandas as pd
import re

# Define column names
columns = ['target', 'ids', 'date', 'flag', 'user', 'text']

# Load dataset
df = pd.read_csv("training.1600000.processed.noemoticon.csv", encoding='latin-1', names=columns)

print("✅ Data loaded successfully!")

# Clean text function
def clean_text(text):
    text = re.sub(r'http\S+', '', text)  # remove URLs
    text = re.sub(r'@\w+', '', text)     # remove mentions
    text = re.sub(r'#\w+', '', text)     # remove hashtags
    text = re.sub(r'[^A-Za-z\s]', '', text)  # remove non-alphabetic characters
    text = text.lower()                  # convert to lowercase
    text = text.strip()                  # remove extra spaces
    return text

# Apply cleaning
df['clean_text'] = df['text'].apply(clean_text)

print("\n✅ Cleaning done successfully!")
print("Before Cleaning:\n", df['text'].head(3))
print("\nAfter Cleaning:\n", df['clean_text'].head(3))

# Save cleaned data (optional)
df.to_csv("cleaned_feedback.csv", index=False)
print("\n📁 Cleaned data saved as 'cleaned_feedback.csv'")
