import pandas as pd

df = pd.read_csv("data/cleaned_dataset.csv")

df['text_length'] = df['text'].str.len()
df['word_count'] = df['text'].str.split().str.len()

print("=== BASIC STATISTICS ===")
print("\nHuman text stats:")
human = df[df['label']==0]
print(f"  Count: {len(human)}")
print(f"  Avg length: {human['text_length'].mean():.1f} chars")
print(f"  Avg words: {human['word_count'].mean():.1f} words")
print(f"  Min words: {human['word_count'].min()}")
print(f"  Max words: {human['word_count'].max()}")

print("\nAI text stats:")
ai = df[df['label']==1]
print(f"  Count: {len(ai)}")
print(f"  Avg length: {ai['text_length'].mean():.1f} chars")
print(f"  Avg words: {ai['word_count'].mean():.1f} words")
print(f"  Min words: {ai['word_count'].min()}")
print(f"  Max words: {ai['word_count'].max()}")

df.to_csv("data/cleaned_dataset.csv", index=False)
print("\nStats saved back to cleaned_dataset.csv")
print("\nPhase 2 Complete! Dataset is ready for feature engineering.")
