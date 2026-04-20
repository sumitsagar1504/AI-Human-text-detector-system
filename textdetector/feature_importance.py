import pickle
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

print("Loading best model...")
with open("data/best_model.pkl", "rb") as f:
    saved = pickle.load(f)

model = saved['model']
feature_cols = saved['feature_cols']
model_name = saved['model_name']

print(f"Best model: {model_name}")

# Get feature importances (works for RF and LightGBM)
if hasattr(model, 'feature_importances_'):
    importances = model.feature_importances_
    feat_imp = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': importances
    }).sort_values('Importance', ascending=False)

    print("\nFeature Importances:")
    print(feat_imp.to_string(index=False))

    # Save plot
    plt.figure(figsize=(10, 6))
    plt.barh(feat_imp['Feature'][::-1], feat_imp['Importance'][::-1], color='steelblue')
    plt.xlabel('Importance')
    plt.title(f'Feature Importance - {model_name}')
    plt.tight_layout()
    plt.savefig("data/feature_importance.png")
    print("\nPlot saved to data/feature_importance.png")
else:
    print("\nFeature importance not available directly for SVM.")
    print("Calculating Logistic Regression coefficients for feature insight...")
    with open("data/train_test_split.pkl", "rb") as f:
        data = pickle.load(f)
    
    # data[4] is X_train_scaled, data[2] is y_train
    X_train_scaled, y_train = data[4], data[2]
    feature_cols = data[7]
    
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    
    coefs = pd.DataFrame({
        'Feature': feature_cols,
        'Coefficient': lr.coef_[0]
    }).sort_values('Coefficient', ascending=False, key=abs)
    
    print("\nLogistic Regression Coefficients (sorted by absolute value):")
    print(coefs.to_string(index=False))
    
    # Save plot of coefficients
    plt.figure(figsize=(10, 6))
    plt.barh(coefs['Feature'][::-1], coefs['Coefficient'][::-1], color='coral')
    plt.xlabel('Coefficient Value')
    plt.title('Feature Impact (Logistic Regression Coefficients)')
    plt.tight_layout()
    plt.savefig("data/feature_importance.png")
    print("\nImpact plot saved to data/feature_importance.png")
