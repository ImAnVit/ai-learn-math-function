import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from pathlib import Path
import joblib

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Path management
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / 'data'
MODELS_DIR = BASE_DIR / 'models'
DATA_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

def generate_data():
    """Generate data for y = sin(x)"""
    x = np.linspace(-10, 10, 1000)
    y = np.sin(x)
    return x, y

def prepare_data(x, y):
    """Prepare and split data"""
    X = x.reshape(-1, 1)
    # Split data into training and testing sets (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale the features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, X_test, scaler

def build_model():
    """Define the neural network model"""
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(128, activation='relu', input_dim=1),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dense(1)  # Output layer with 1 neuron for regression task
    ])
    return model

def train_model(model, X_train_scaled, y_train, X_test_scaled, y_test):
    """Compile and train the model"""
    optimizer = Adam(learning_rate=0.001)
    model.compile(optimizer=optimizer, loss='mse')
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=20, restore_best_weights=True)
    
    history = model.fit(
        X_train_scaled, y_train,
        epochs=500,
        validation_data=(X_test_scaled, y_test),
        batch_size=32,
        callbacks=[early_stopping]
    )
    return history

def evaluate_model(model, X_test_scaled, y_test):
    """Evaluate the model and return predictions and metrics"""
    predictions = model.predict(X_test_scaled)
    
    mse = mean_squared_error(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print(f'Mean Squared Error: {mse}')
    print(f'Mean Absolute Error: {mae}')
    print(f'R² Score: {r2}')
    
    return predictions

def plot_loss(history):
    """Plot training and validation loss"""
    plt.figure(figsize=(10, 6))
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.savefig(MODELS_DIR / 'loss_plot.png')
    plt.show()

def plot_predictions(x, y, X_test, predictions):
    """Plot true function vs AI predictions"""
    # Sort X_test and predictions for better visualization
    sorted_indices = np.argsort(X_test.flatten())
    X_test_sorted = X_test[sorted_indices]
    predictions_sorted = predictions[sorted_indices]
    
    plt.figure(figsize=(10, 6))
    plt.plot(x, y, label='True Function', color='b')
    plt.scatter(X_test_sorted, predictions_sorted, label='AI Prediction', color='r', s=10)
    plt.title('True Function vs AI Prediction')
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.savefig(MODELS_DIR / 'predictions_plot.png')
    plt.show()

def save_model_and_scaler(model, scaler):
    """Save the trained model and scaler"""
    model.save(MODELS_DIR / 'sine_model.h5')
    joblib.dump(scaler, MODELS_DIR / 'scaler.pkl')
    print("Model and scaler saved.")

if __name__ == "__main__":
    # Generate data
    x, y = generate_data()
    
    # Prepare data
    X_train_scaled, X_test_scaled, y_train, y_test, X_test, scaler = prepare_data(x, y)
    
    # Build and train model
    model = build_model()
    history = train_model(model, X_train_scaled, y_train, X_test_scaled, y_test)
    
    # Evaluate model
    predictions = evaluate_model(model, X_test_scaled, y_test)
    
    # Plot results
    plot_loss(history)
    plot_predictions(x, y, X_test, predictions)
    
    # Save model and scaler
    save_model_and_scaler(model, scaler)