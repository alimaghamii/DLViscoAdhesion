import numpy as np
from utilities_unsteady import sym_log
from utilities_unsteady import recommend_log_transform_numpy
import pandas as pd
from utilities_unsteady import visualize_flat_distribution
import os
os.system('cls' if os.name == 'nt' else 'clear')
import matplotlib.pyplot as plt
from matplotlib import cm
import seaborn as sns
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, InputLayer
import tensorflow as tf
from tensorflow.keras.models import load_model
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from utilities_unsteady import plot_y_vs_x_colormap
from utilities_unsteady import PullOffTimeMAE
import json
from math import floor
from tensorflow.keras.layers import RepeatVector

folder_map = {
     50: "data/processed/seq2seq_50/slice_{}.csv",
     75: "data/processed/seq2seq_75/slice_{}.csv",
     100: "data/processed/seq2seq_100/slice_{}.csv"
}

for dataset_version in [50, 75, 100]:
    print(f"\n\nProcessing dataset version: {dataset_version}\n{'='*40}")

    # Define the file paths dynamically based on the chosen version
    file_paths = [
        folder_map[dataset_version].format(1),
        folder_map[dataset_version].format(2),
        folder_map[dataset_version].format(3),
        folder_map[dataset_version].format(4)
    ]

    # Load the CSV files into numpy arrays
    time_data = np.loadtxt(file_paths[0], delimiter=',', skiprows=1)
    displacement_data = np.loadtxt(file_paths[1], delimiter=',', skiprows=1)
    force_data = np.loadtxt(file_paths[2], delimiter=',', skiprows=1)
    tabor_param_data = np.loadtxt(file_paths[3], delimiter=',', skiprows=1)

    # Identify the indices of samples with any component in time_data exceeding 300
    outlier_indices = [i for i in range(time_data.shape[0]) if np.any(time_data[i] > 300)]
    # Identify the indices of samples with displacement_data exceeding 200
    outlier_indices += [i for i in range(displacement_data.shape[0]) if np.any(displacement_data[i] > 200)]
    # Remove the outlier samples from all datasets
    time_data = np.delete(time_data, outlier_indices, axis=0)
    displacement_data = np.delete(displacement_data, outlier_indices, axis=0)
    force_data = np.delete(force_data, outlier_indices, axis=0)
    tabor_param_data = np.delete(tabor_param_data, outlier_indices, axis=0)

    print(f"Removed {len(outlier_indices)} outlier sample(s).")

    # Call the recommend_log_transform_numpy function
    arrays = [time_data, displacement_data, force_data, tabor_param_data]
    names = ['time', 'displacement', 'force', 'tabor_param']
    results = recommend_log_transform_numpy(arrays, names)
    print(pd.DataFrame(results))

    # Check the size of each numpy array
    print(f"Time's dimension: {time_data.shape}")
    print(f"Displacement's dimension: {displacement_data.shape}")
    print(f"Force's dimension: {force_data.shape}")
    print(f"Tabor parameter's dimension: {tabor_param_data.shape}")

    # Compare the size of each channel
    if time_data.shape == displacement_data.shape == force_data.shape == tabor_param_data.shape:
        print("The sizes of all channels are the same. The data is OK.")
    else:
        print("The sizes of the channels are not the same. Please check the data.")

    # Compute the symmetric logarithm base 10 of the neg and pos input value.
    time_data_scl = sym_log(sym_log(time_data))
    displacement_data_scl = sym_log(displacement_data)
    force_data_scl = sym_log(force_data)
    tabor_param_data_scl = sym_log(tabor_param_data)

    # Call the recommend_log_transform_numpy function
    arrays = [time_data_scl, displacement_data_scl, force_data_scl, tabor_param_data_scl]
    names = ['time_scaled', 'displacement_scaled', 'force_scaled', 'tabor_param_scaled']
    results = recommend_log_transform_numpy(arrays, names)
    print(pd.DataFrame(results))

    # Create a 3D matrix that contains time, displacement, and Tabor parameter in each channel
    input_data = np.stack((time_data_scl, displacement_data_scl, tabor_param_data_scl), axis=-1)
    print(f"Input data shape: {input_data.shape}")

    output_data = force_data_scl
    print(f"Output data shape: {output_data.shape}")

    num_samples = input_data.shape[0]
    num_timesteps = input_data.shape[1]
    num_features = input_data.shape[2]
    print("Number of samples:", num_samples)
    print("Number of steps:", num_timesteps)
    print("Number of features:", num_features)

    # Split the data into training and testing
    X_train, X_test, y_train, y_test = train_test_split(
        input_data, output_data, test_size=0.2, random_state=42)

    # List of models to test
    models = [
        ("model0", Sequential([
            InputLayer(input_shape=(num_timesteps, num_features)),
            LSTM(num_timesteps, return_sequences=True, activation='tanh'),
            LSTM(1, return_sequences=True, activation='linear'),
        ])),
        #("model0-1", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps*2, return_sequences=True, activation='tanh'),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model0-1", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps*4, return_sequences=True, activation='tanh'),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model1", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh'),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh'),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model1-1", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps*2, return_sequences=True, activation='tanh'),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh'),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        ("model1-2", Sequential([
            InputLayer(input_shape=(num_timesteps, num_features)),
            LSTM(num_timesteps*4, return_sequences=True, activation='tanh'),
            LSTM(num_timesteps, return_sequences=True, activation='tanh'),
            LSTM(1, return_sequences=True, activation='linear'),
        ])),
        #("model1-1d", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps*2, return_sequences=True, dropout=0.2, recurrent_dropout=0.2, activation='tanh'),
        #    LSTM(num_timesteps, return_sequences=True, dropout=0.2, recurrent_dropout=0.2, activation='tanh'),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model1-2d", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps*4, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model2", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh'),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh'),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh'),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model2-1", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps*2, return_sequences=True, activation='tanh'),
        #    LSTM(num_timesteps*2, return_sequences=True, activation='tanh'),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh'),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model2-2", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps*4, return_sequences=True, activation='tanh'),
        #    LSTM(num_timesteps*4, return_sequences=True, activation='tanh'),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh'),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model2d", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model2-1d", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps*2, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(num_timesteps*2, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model2-2d", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps*4, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(num_timesteps*4, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model3d", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(max(1, num_timesteps // 2), return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model4d", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(num_timesteps // 2, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(max(1, num_timesteps // 4), return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model5d", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(2*num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(max(1, num_timesteps // 2), return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model6d", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(2*num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(2*num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(num_timesteps//2, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(max(1, num_timesteps // 4), return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        ("model7", Sequential([
            InputLayer(input_shape=(num_timesteps, num_features)),
            LSTM(num_timesteps, return_sequences=True, activation='tanh'),
            LSTM(max(1, num_timesteps // 2), return_sequences=True, activation='tanh'),
            LSTM(max(1, num_timesteps // 4), return_sequences=True, activation='tanh'),
            LSTM(max(1, num_timesteps // 8), return_sequences=True, activation='tanh'),
            LSTM(max(1, num_timesteps // 16), return_sequences=True, activation='tanh'),
            LSTM(max(1, num_timesteps // 32), return_sequences=True, activation='tanh'),
            LSTM(1, return_sequences=True, activation='linear'),
        ])),
        #("model7d", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(max(1, num_timesteps // 2), return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(max(1, num_timesteps // 4), return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(max(1, num_timesteps // 8), return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(max(1, num_timesteps // 16), return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(max(1, num_timesteps // 32), return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
        #("model8d", Sequential([
        #    InputLayer(input_shape=(num_timesteps, num_features)),
        #    LSTM(2 * num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(num_timesteps, return_sequences=False, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    RepeatVector(num_timesteps),
        #    LSTM(num_timesteps, return_sequences=True, activation='tanh', dropout=0.2, recurrent_dropout=0.2),
        #    LSTM(1, return_sequences=True, activation='linear'),
        #])),
    ]

    results = []

    for model_name, model in models:
        print(f"\nTraining {model_name} ...")
        model.compile(optimizer='adam', loss=tf.keras.losses.MeanSquaredError(), metrics=['mae'])
        early_stopping = tf.keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=10, restore_best_weights=True)
        pull_off_callback = PullOffTimeMAE(X_train, y_train, X_test, y_test, time_index=0)
        history = model.fit(
            X_train, y_train,
            validation_data=(X_test, y_test),
            epochs=500,
            batch_size=32,
            callbacks=[early_stopping, pull_off_callback],
            verbose=1
        )

        # Save learning curve
        plt.figure(figsize=(12, 8))
        plt.subplot(2,2,1)
        plt.plot(history.history['loss'], label='Training Loss')
        plt.plot(history.history['val_loss'], label='Validation Loss')
        plt.xlabel('Epochs')
        plt.ylabel('Loss (MSE)')
        plt.title('Loss Curve')
        plt.legend()
        plt.subplot(2,2,2)
        plt.plot(pull_off_callback.train_mae, label='Pull-off Time MAE (Train)')
        plt.plot(pull_off_callback.val_mae, label='Pull-off Time MAE (Val)')
        plt.xlabel('Epochs')
        plt.ylabel(r'$\widehat{t}_{po}$ (MAE)')
        plt.title('Pull-off Time MAE')
        plt.legend()
        plt.subplot(2,2,3)
        plt.plot(pull_off_callback.train_force_mae, label='Pull-off Force MAE (Train)')
        plt.plot(pull_off_callback.val_force_mae, label='Pull-off Force MAE (Val)')
        plt.xlabel('Epochs')
        plt.ylabel(r'$\widehat{P}$ (MAE)')
        plt.title('Pull-off Force MAE')
        plt.legend()
        plt.subplot(2,2,4)
        plt.plot(pull_off_callback.train_work_mae, label='Pull-off Work MAE (Train)')
        plt.plot(pull_off_callback.val_work_mae, label='Pull-off Work MAE (Val)')
        plt.xlabel('Epochs')
        plt.ylabel('Work (MAE)')
        plt.title('Pull-off Work MAE')
        plt.legend()
        plt.tight_layout()
        os.makedirs("LearningCurves", exist_ok=True)
        plt.savefig(f"LearningCurves/learning_curve_{model_name}_{dataset_version}.png", dpi=300, bbox_inches='tight')
        plt.close()

        # Save the trained model
        model_save_dir = "SavedModels"
        os.makedirs(model_save_dir, exist_ok=True)
        model.save(os.path.join(model_save_dir, f"{model_name}_{dataset_version}.h5"))
        
        # Save learning curve values as CSV
        os.makedirs("LearningCurves", exist_ok=True)
        curve_data = pd.DataFrame({
            "loss": history.history['loss'],
            "val_loss": history.history['val_loss'],
            "pull_off_time_mae_train": pull_off_callback.train_mae,
            "pull_off_time_mae_val": pull_off_callback.val_mae,
            "pull_off_force_mae_train": pull_off_callback.train_force_mae,
            "pull_off_force_mae_val": pull_off_callback.val_force_mae,
            "pull_off_work_mae_train": pull_off_callback.train_work_mae,
            "pull_off_work_mae_val": pull_off_callback.val_work_mae
        })
        curve_data.to_csv(f"LearningCurves/curve_{model_name}_{dataset_version}.csv", index=False)

        # Store final scores for comparison
        results.append({
            "model": model_name,
            "final_val_loss": history.history['val_loss'][-1],
            "final_val_pull_off_time_mae": pull_off_callback.val_mae[-1],
            "final_val_pull_off_force_mae": pull_off_callback.val_force_mae[-1],
            "final_val_pull_off_work_mae": pull_off_callback.val_work_mae[-1]
        })

        # Save results for this run in runs_hyperparam folder
        runs_dir = "runs_hyperparam"
        os.makedirs(runs_dir, exist_ok=True)
        result_df = pd.DataFrame([results[-1]])
        result_df.to_csv(
            os.path.join(runs_dir, f"result_{model_name}_{dataset_version}.csv"),
            index=False
        )

    # Print comparison of final scores
    print(pd.DataFrame(results))
