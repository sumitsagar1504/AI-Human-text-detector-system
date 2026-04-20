import pandas as pd

print("Loading HC3...")
hc3 = pd.read_csv("data/hc3/hc3_train.csv")
print("HC3 columns:", hc3.columns.tolist())

# HC3 has 'human_answers' and 'chatgpt_answers' columns
# We need to flatten it into text + label format
human_rows = []
ai_rows = []

for _, row in hc3.iterrows():
    # Human answers
    if pd.notna(row.get('human_answers')):
        human_rows.append({'text': str(row['human_answers']), 'label': 0, 'source': 'hc3'})
    # ChatGPT answers
    if pd.notna(row.get('chatgpt_answers')):
        ai_rows.append({'text': str(row['chatgpt_answers']), 'label': 1, 'source': 'hc3'})

hc3_flat = pd.DataFrame(human_rows + ai_rows)
print("HC3 flattened shape:", hc3_flat.shape)
print("HC3 label distribution:")
print(hc3_flat['label'].value_counts())

print("\nLoading DAIGT...")
daigt = pd.read_csv("data/daigt/train_v2_drcat_02.csv")

# DAIGT already has text and label columns
# Find the text column name
print("DAIGT columns:", daigt.columns.tolist())
text_col = 'text' if 'text' in daigt.columns else daigt.columns[0]
daigt_flat = daigt[[text_col, 'label']].copy()
daigt_flat.columns = ['text', 'label']
daigt_flat['source'] = 'daigt'
print("DAIGT shape:", daigt_flat.shape)

print("\nMerging both datasets...")
combined = pd.concat([hc3_flat, daigt_flat], ignore_index=True)

# Drop nulls and empty texts
combined = combined.dropna(subset=['text'])
combined = combined[combined['text'].str.strip() != '']

print("Combined shape:", combined.shape)
print("Label distribution:")
print(combined['label'].value_counts())
print("Source distribution:")
print(combined['source'].value_counts())

combined.to_csv("data/combined_dataset.csv", index=False)
print("\nSaved to data/combined_dataset.csv")
