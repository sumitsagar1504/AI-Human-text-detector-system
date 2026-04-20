import pickle
with open('data/best_model.pkl','rb') as f:
    s=pickle.load(f)
print('model:', s['model_name'])
print('features count:', len(s['feature_cols']))
print('features:', s['feature_cols'])
