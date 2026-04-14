import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pandas as pd
import os

def evaluate_model(y_test, y_pred, output_dir='outputs'):
    """Prints metrics and saves confusion matrix plot."""
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Healthy', 'Failure'], yticklabels=['Healthy', 'Failure'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    print(f"Confusion matrix saved to {output_dir}/confusion_matrix.png")
    plt.close()

def plot_feature_importance(model, feature_names, output_dir='images'):
    """Plots and saves feature importance."""
    os.makedirs(output_dir, exist_ok=True)
    
    importances = model.feature_importances_
    feat_importances = pd.Series(importances, index=feature_names)
    feat_importances = feat_importances.sort_values(ascending=False)
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=feat_importances.values, y=feat_importances.index, palette='viridis')
    plt.title('Feature Importance (Random Forest)')
    plt.xlabel('Score')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'feature_importance.png'))
    print(f"Feature importance plot saved to {output_dir}/feature_importance.png")
    plt.close()

def plot_sensor_trends(df, machine_id, output_dir='images'):
    """Plots sensor trends for a specific machine to visualize degradation."""
    os.makedirs(output_dir, exist_ok=True)
    
    machine_data = df[df['machine_id'] == machine_id]
    sensor_cols = [col for col in df.columns if 'sensor' in col and 'rolling' not in col]
    
    plt.figure(figsize=(12, 8))
    for i, col in enumerate(sensor_cols, 1):
        plt.subplot(len(sensor_cols), 1, i)
        plt.plot(machine_data['cycle'], machine_data[col], label=col)
        # Highlight failure zone
        failure_zone = machine_data[machine_data['failure'] == 1]
        if not failure_zone.empty:
            plt.axvspan(failure_zone['cycle'].min(), failure_zone['cycle'].max(), color='red', alpha=0.2, label='Failure Warning Zone')
        
        plt.ylabel(col)
        plt.legend(loc='upper left')
    
    plt.xlabel('Cycles')
    plt.suptitle(f'Sensor Trends for Machine ID: {machine_id}')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'sensor_trends_m{machine_id}.png'))
    print(f"Sensor trends plot saved to {output_dir}/sensor_trends_m{machine_id}.png")
    plt.close()
