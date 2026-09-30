import numpy as np
from scipy.stats import skew
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import cm
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset
from tensorflow.keras.callbacks import Callback
from tensorflow.keras.layers import Conv1D, LayerNormalization, Activation, Dropout, Add
from tensorflow.keras.layers import LSTM, Dense, MaxPooling1D
import tensorflow as tf

# Set global styles for font size and axis line width
# Set default font to Times New Roman globally, including math font
font_size1 = 20
font_size2 = 16
plt.rcParams.update({
    'font.family': 'Times New Roman',  # Set default font to Times New Roman
    'mathtext.fontset': 'custom',      # Use custom settings for math text
    'mathtext.rm': 'Times New Roman',  # Roman (non-italic) font
    'mathtext.it': 'Times New Roman:italic',  # Italic font
    'mathtext.bf': 'Times New Roman:bold',    # Bold font
    'axes.labelsize': font_size1,              # Font size for labels
    'xtick.labelsize': font_size2,             # Font size for x-ticks
    'ytick.labelsize': font_size2,             # Font size for y-ticks
    'axes.linewidth': 1,                      # Width of the axis lines
    'figure.figsize': (7, 4)                  # Default figure size
    , 'legend.fontsize': font_size2
})

def plot_y_vs_x_colormap(
    time_data,
    force_data,
    filename,
    xlabel=r'\widehat{t}',
    ylabel=r'\widehat{P}',
    yticks= None,
    yticklabels= None,
    xlim= (0, 200),
    ylim=None,
    colormap='viridis',
    alpha=0.3,
    linewidth=1,
    zoom= None
):
    """
    Plot time_data vs force_data with a colormap and symmetric log scales.

    Parameters:
    - time_data: array-like of shape (n_curves, n_points)
    - force_data: array-like of shape (n_curves, n_points)
    - filename: output filepath to save the figure
    - xlabel, ylabel: axis labels (LaTeX strings by default)
    - yticks: list of y-tick positions (default specialized ticks)
    - yticklabels: list of labels corresponding to yticks
    - xlim: tuple (xmin, xmax) to set x-axis limits
    - colormap: name of matplotlib colormap (default 'viridis')
    - alpha: transparency for each curve
    - linewidth: line width for each curve
    """
    # Select colors
    cmap = cm.get_cmap(colormap)
    colors = cmap(np.linspace(0, 1, force_data.shape[0]))

    plt.figure()
    for i in range(force_data.shape[0]):
        plt.plot(
            time_data[i],
            force_data[i],
            color=colors[i],
            alpha=alpha,
            linewidth=linewidth
        )

    # Axis labels
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

    # Log scales for both axes
    plt.xscale('symlog')
    # plt.yscale('symlog')

    # Y-ticks and labels
    if yticks is not None and yticklabels is not None:
        plt.yticks(yticks, yticklabels)


    # X-axis limits
    if xlim is not None:
        plt.xlim(*xlim)

    # y-axis limits
    if ylim is not None:
        plt.ylim(*ylim)

    # Add inset axes at the lower right
    ax = plt.gca()
    inset_ax = inset_axes(
        ax,
        width="60%",
        height="40%",
        loc='lower right',
        borderpad=10,
        bbox_to_anchor=(0.37, -0.64, 1, 1),  # Shift more right (x0=0.3) and more down (y0=-0.45)
        bbox_transform=ax.transAxes
    )

    # Find the time at which the maximum positive force occurs for each sample
    max_force_times = []
    for i in range(force_data.shape[0]):
        pos_indices = np.where(force_data[i] > 0)[0]
        if len(pos_indices) > 0:
            max_pos_idx = pos_indices[np.argmax(force_data[i][pos_indices])]
            max_force_times.append(time_data[i][max_pos_idx])
        else:
            max_force_times.append(np.nan)
    max_force_times = np.array(max_force_times)

    # Plot histogram in the inset
    sns.histplot(
        max_force_times[~np.isnan(max_force_times)],
        kde=True,
        bins=100,
        ax=inset_ax,
        color='tab:blue'
    )
    # Move x-label closer to x-axis and shift it to the right
    inset_ax.set_xlabel(r'$\widehat{t}_{po}$', fontsize=12, labelpad=2)
    inset_ax.xaxis.set_label_coords(0.62, -0.05)  # x=0.7 (right), y=-0.08 (closer to axis)
    inset_ax.set_ylabel('Count', fontsize=12)
    inset_ax.tick_params(axis='both', which='major', labelsize=10)
    plt.setp(inset_ax.get_xticklabels(), rotation=0)
    plt.setp(inset_ax.get_yticklabels(), rotation=0)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()


# Compute the symmetric logarithm base 10 of the neg and pos input value.
def sym_log(x, base=10):
    return np.sign(x) * np.log(1 + np.abs(x)) / np.log(base)

def recommend_log_transform_numpy(arrays, names=None, skew_threshold=1.0):
    """
    Recommends whether each 1D NumPy array should be log-transformed,
    based on skewness and the presence of non-positive values.

    Parameters:
        arrays (list of np.ndarray): List of 1D numpy arrays (features).
        names (list of str): Optional list of names for the arrays.
        skew_threshold (float): Threshold for skewness to suggest a log transform.

    Returns:
        list of dicts: Recommendation summary for each input array.
    """
    if names is None:
        names = [f"feature_{i}" for i in range(len(arrays))]
    
    recommendations = []

    for i, arr in enumerate(arrays):
        clean_arr = arr[~np.isnan(arr)]  # Remove NaNs
        feature_skew = skew(clean_arr)

        if feature_skew > skew_threshold:
            if (clean_arr <= 0).any():
                recommendation = "Consider log1p or Box-Cox (non-positive values present)"
            else:
                recommendation = "Log transform recommended"
        else:
            recommendation = "No transform needed"

        recommendations.append({
            "feature": names[i],
            "skew": round(feature_skew, 3),
            "min": np.min(clean_arr),
            "max": np.max(clean_arr),
            "recommendation": recommendation
        })

    return recommendations

def visualize_flat_distribution(original_data, transformed_data, name):
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(12, 4))

    # Flattened original
    plt.subplot(1, 2, 1)
    sns.histplot(original_data.flatten(), kde=True, bins=50)
    plt.title(f'{name} - Original (Flattened)')

    # Flattened transformed
    plt.subplot(1, 2, 2)
    sns.histplot(transformed_data.flatten(), kde=True, bins=50, color='orange')
    plt.title(f'{name} - Transformed (Flattened)')

    plt.tight_layout()
    plt.show()

class PullOffTimeMAE(Callback):
    def __init__(self, X_train, y_train, X_val, y_val, time_index=0, disp_index=1):
        super().__init__()
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.time_index = time_index      # index for time channel
        self.disp_index = disp_index      # index for displacement channel
        self.train_mae = []
        self.val_mae = []
        self.train_force_mae = []
        self.val_force_mae = []
        self.train_work_mae = []
        self.val_work_mae = []

    def on_epoch_end(self, epoch, logs=None):
        # Predict on train and val
        y_pred_train = self.model.predict(self.X_train, verbose=0)
        y_pred_val = self.model.predict(self.X_val, verbose=0)

        # Squeeze targets and predictions if they have singleton last dimensions
        y_train_squeezed = np.squeeze(self.y_train, axis=-1) if self.y_train.ndim == 3 and self.y_train.shape[-1] == 1 else self.y_train
        y_val_squeezed   = np.squeeze(self.y_val, axis=-1)   if self.y_val.ndim == 3 and self.y_val.shape[-1] == 1 else self.y_val
        y_pred_train_squeezed = np.squeeze(y_pred_train, axis=-1) if y_pred_train.ndim == 3 and y_pred_train.shape[-1] == 1 else y_pred_train
        y_pred_val_squeezed   = np.squeeze(y_pred_val, axis=-1)   if y_pred_val.ndim == 3 and y_pred_val.shape[-1] == 1 else y_pred_val

        # Use np.argmax for pull-off index (max force)
        pull_off_idx_train = np.argmax(y_train_squeezed, axis=1)
        pull_off_idx_pred_train = np.argmax(y_pred_train_squeezed, axis=1)
        pull_off_idx_val = np.argmax(y_val_squeezed, axis=1)
        pull_off_idx_pred_val = np.argmax(y_pred_val_squeezed, axis=1)

        # Get pull-off times from input time channel
        t_train = self.X_train[np.arange(self.X_train.shape[0]), pull_off_idx_train, self.time_index]
        t_pred_train = self.X_train[np.arange(self.X_train.shape[0]), pull_off_idx_pred_train, self.time_index]
        t_val = self.X_val[np.arange(self.X_val.shape[0]), pull_off_idx_val, self.time_index]
        t_pred_val = self.X_val[np.arange(self.X_val.shape[0]), pull_off_idx_pred_val, self.time_index]

        # Compute MAE for pull-off time
        train_time_mae = np.mean(np.abs(t_train - t_pred_train))
        val_time_mae = np.mean(np.abs(t_val - t_pred_val))
        self.train_mae.append(train_time_mae)
        self.val_mae.append(val_time_mae)

        # Compute pull-off force for true and predicted
        f_train = y_train_squeezed[np.arange(y_train_squeezed.shape[0]), pull_off_idx_train]
        f_pred_train = y_pred_train_squeezed[np.arange(y_pred_train_squeezed.shape[0]), pull_off_idx_pred_train]
        f_val = y_val_squeezed[np.arange(y_val_squeezed.shape[0]), pull_off_idx_val]
        f_pred_val = y_pred_val_squeezed[np.arange(y_pred_val_squeezed.shape[0]), pull_off_idx_pred_val]

        # Compute MAE for pull-off force
        train_force_mae = np.mean(np.abs(f_train - f_pred_train))
        val_force_mae = np.mean(np.abs(f_val - f_pred_val))
        self.train_force_mae.append(train_force_mae)
        self.val_force_mae.append(val_force_mae)

        # Now, compute pull-off work for each sample by integrating force over displacement
        def compute_work(force_array, disp_array, start_idx, end_idx):
            # Ensure there are enough points; otherwise return zero work.
            if end_idx - start_idx < 2:
                return 0.0
            return np.trapz(force_array[start_idx:end_idx+1], x=disp_array[start_idx:end_idx+1])

        work_train_true = []
        work_train_pred = []
        work_val_true = []
        work_val_pred = []

        # For training samples
        for i in range(self.X_train.shape[0]):
            # For ground truth: find first index where force > 0
            pos_indices = np.where(y_train_squeezed[i] > 0)[0]
            if len(pos_indices) == 0 or pos_indices[0] >= pull_off_idx_train[i]:
                work_train_true.append(0.0)
            else:
                start_idx = pos_indices[0]
                end_idx = pull_off_idx_train[i]
                # Use displacement from the provided disp channel
                disp_true = self.X_train[i, :, self.disp_index]
                force_true = y_train_squeezed[i]
                work_train_true.append(compute_work(force_true, disp_true, start_idx, end_idx))

            # For predicted work on training sample
            pos_indices_pred = np.where(y_pred_train_squeezed[i] > 0)[0]
            if len(pos_indices_pred) == 0 or pos_indices_pred[0] >= pull_off_idx_pred_train[i]:
                work_train_pred.append(0.0)
            else:
                start_idx_pred = pos_indices_pred[0]
                end_idx_pred = pull_off_idx_pred_train[i]
                disp_true = self.X_train[i, :, self.disp_index]  # use actual displacement
                force_pred = y_pred_train_squeezed[i]
                work_train_pred.append(compute_work(force_pred, disp_true, start_idx_pred, end_idx_pred))

        # For validation samples
        for i in range(self.X_val.shape[0]):
            pos_indices = np.where(y_val_squeezed[i] > 0)[0]
            if len(pos_indices) == 0 or pos_indices[0] >= pull_off_idx_val[i]:
                work_val_true.append(0.0)
            else:
                start_idx = pos_indices[0]
                end_idx = pull_off_idx_val[i]
                disp_true = self.X_val[i, :, self.disp_index]
                force_true = y_val_squeezed[i]
                work_val_true.append(compute_work(force_true, disp_true, start_idx, end_idx))

            pos_indices_pred = np.where(y_pred_val_squeezed[i] > 0)[0]
            if len(pos_indices_pred) == 0 or pos_indices_pred[0] >= pull_off_idx_pred_val[i]:
                work_val_pred.append(0.0)
            else:
                start_idx_pred = pos_indices_pred[0]
                end_idx_pred = pull_off_idx_pred_val[i]
                disp_true = self.X_val[i, :, self.disp_index]
                force_pred = y_pred_val_squeezed[i]
                work_val_pred.append(compute_work(force_pred, disp_true, start_idx_pred, end_idx_pred))

        # Compute MAE for pull-off work
        train_work_mae = np.mean(np.abs(np.array(work_train_true) - np.array(work_train_pred)))
        val_work_mae = np.mean(np.abs(np.array(work_val_true) - np.array(work_val_pred)))
        self.train_work_mae.append(train_work_mae)
        self.val_work_mae.append(val_work_mae)

        print(f"Epoch {epoch+1}: Pull-off time MAE - train: {train_time_mae:.4f}, val: {val_time_mae:.4f} | "
              f"Pull-off force MAE - train: {train_force_mae:.4f}, val: {val_force_mae:.4f} | "
              f"Pull-off work MAE - train: {train_work_mae:.4f}, val: {val_work_mae:.4f}")


class PullOffTimeMAEMultiInput(Callback):
    """Multi-input PullOffTimeMAE for sequence data with auxiliary signals."""

    def __init__(
        self,
        train_inputs,
        y_train,
        val_inputs,
        y_val,
        time_index: int = 0,
        disp_index: int = 1,
        sequence_input_index: int = 0,
    ):
        super().__init__()

        if not isinstance(train_inputs, (list, tuple)):
            raise TypeError(
                "train_inputs must be a sequence of arrays for multi-input models"
            )
        if not isinstance(val_inputs, (list, tuple)):
            raise TypeError(
                "val_inputs must be a sequence of arrays for multi-input models"
            )

        self.train_inputs = [np.asarray(arr) for arr in train_inputs]
        self.val_inputs = [np.asarray(arr) for arr in val_inputs]
        self.y_train = y_train
        self.y_val = y_val
        self.time_index = time_index
        self.disp_index = disp_index
        self.sequence_input_index = sequence_input_index

        try:
            self.train_seq = self.train_inputs[self.sequence_input_index]
            self.val_seq = self.val_inputs[self.sequence_input_index]
        except IndexError as exc:
            raise IndexError(
                "sequence_input_index is out of range for the provided inputs"
            ) from exc

        self.train_mae = []
        self.val_mae = []
        self.train_force_mae = []
        self.val_force_mae = []
        self.train_work_mae = []
        self.val_work_mae = []

    def on_epoch_end(self, epoch, logs=None):
        y_pred_train = self.model.predict(self.train_inputs, verbose=0)
        y_pred_val = self.model.predict(self.val_inputs, verbose=0)

        y_train_squeezed = (
            np.squeeze(self.y_train, axis=-1)
            if self.y_train.ndim == 3 and self.y_train.shape[-1] == 1
            else self.y_train
        )
        y_val_squeezed = (
            np.squeeze(self.y_val, axis=-1)
            if self.y_val.ndim == 3 and self.y_val.shape[-1] == 1
            else self.y_val
        )
        y_pred_train_squeezed = (
            np.squeeze(y_pred_train, axis=-1)
            if y_pred_train.ndim == 3 and y_pred_train.shape[-1] == 1
            else y_pred_train
        )
        y_pred_val_squeezed = (
            np.squeeze(y_pred_val, axis=-1)
            if y_pred_val.ndim == 3 and y_pred_val.shape[-1] == 1
            else y_pred_val
        )

        pull_off_idx_train = np.argmax(y_train_squeezed, axis=1)
        pull_off_idx_pred_train = np.argmax(y_pred_train_squeezed, axis=1)
        pull_off_idx_val = np.argmax(y_val_squeezed, axis=1)
        pull_off_idx_pred_val = np.argmax(y_pred_val_squeezed, axis=1)

        t_train = self.train_seq[
            np.arange(self.train_seq.shape[0]),
            pull_off_idx_train,
            self.time_index,
        ]
        t_pred_train = self.train_seq[
            np.arange(self.train_seq.shape[0]),
            pull_off_idx_pred_train,
            self.time_index,
        ]
        t_val = self.val_seq[
            np.arange(self.val_seq.shape[0]),
            pull_off_idx_val,
            self.time_index,
        ]
        t_pred_val = self.val_seq[
            np.arange(self.val_seq.shape[0]),
            pull_off_idx_pred_val,
            self.time_index,
        ]

        train_time_mae = np.mean(np.abs(t_train - t_pred_train))
        val_time_mae = np.mean(np.abs(t_val - t_pred_val))
        self.train_mae.append(train_time_mae)
        self.val_mae.append(val_time_mae)

        f_train = y_train_squeezed[
            np.arange(y_train_squeezed.shape[0]),
            pull_off_idx_train,
        ]
        f_pred_train = y_pred_train_squeezed[
            np.arange(y_pred_train_squeezed.shape[0]),
            pull_off_idx_pred_train,
        ]
        f_val = y_val_squeezed[
            np.arange(y_val_squeezed.shape[0]),
            pull_off_idx_val,
        ]
        f_pred_val = y_pred_val_squeezed[
            np.arange(y_pred_val_squeezed.shape[0]),
            pull_off_idx_pred_val,
        ]

        train_force_mae = np.mean(np.abs(f_train - f_pred_train))
        val_force_mae = np.mean(np.abs(f_val - f_pred_val))
        self.train_force_mae.append(train_force_mae)
        self.val_force_mae.append(val_force_mae)

        def compute_work(force_array, disp_array, start_idx, end_idx):
            if end_idx - start_idx < 2:
                return 0.0
            return np.trapz(
                force_array[start_idx:end_idx + 1],
                x=disp_array[start_idx:end_idx + 1],
            )

        work_train_true = []
        work_train_pred = []
        work_val_true = []
        work_val_pred = []

        for i in range(self.train_seq.shape[0]):
            pos_indices = np.where(y_train_squeezed[i] > 0)[0]
            if (
                len(pos_indices) == 0
                or pos_indices[0] >= pull_off_idx_train[i]
            ):
                work_train_true.append(0.0)
            else:
                start_idx = pos_indices[0]
                end_idx = pull_off_idx_train[i]
                disp_true = self.train_seq[i, :, self.disp_index]
                force_true = y_train_squeezed[i]
                work_train_true.append(
                    compute_work(force_true, disp_true, start_idx, end_idx)
                )

            pos_indices_pred = np.where(y_pred_train_squeezed[i] > 0)[0]
            if (
                len(pos_indices_pred) == 0
                or pos_indices_pred[0] >= pull_off_idx_pred_train[i]
            ):
                work_train_pred.append(0.0)
            else:
                start_idx_pred = pos_indices_pred[0]
                end_idx_pred = pull_off_idx_pred_train[i]
                disp_true = self.train_seq[i, :, self.disp_index]
                force_pred = y_pred_train_squeezed[i]
                work_train_pred.append(
                    compute_work(
                        force_pred,
                        disp_true,
                        start_idx_pred,
                        end_idx_pred,
                    )
                )

        for i in range(self.val_seq.shape[0]):
            pos_indices = np.where(y_val_squeezed[i] > 0)[0]
            if len(pos_indices) == 0 or pos_indices[0] >= pull_off_idx_val[i]:
                work_val_true.append(0.0)
            else:
                start_idx = pos_indices[0]
                end_idx = pull_off_idx_val[i]
                disp_true = self.val_seq[i, :, self.disp_index]
                force_true = y_val_squeezed[i]
                work_val_true.append(
                    compute_work(force_true, disp_true, start_idx, end_idx)
                )

            pos_indices_pred = np.where(y_pred_val_squeezed[i] > 0)[0]
            if (
                len(pos_indices_pred) == 0
                or pos_indices_pred[0] >= pull_off_idx_pred_val[i]
            ):
                work_val_pred.append(0.0)
            else:
                start_idx_pred = pos_indices_pred[0]
                end_idx_pred = pull_off_idx_pred_val[i]
                disp_true = self.val_seq[i, :, self.disp_index]
                force_pred = y_pred_val_squeezed[i]
                work_val_pred.append(
                    compute_work(
                        force_pred,
                        disp_true,
                        start_idx_pred,
                        end_idx_pred,
                    )
                )

        train_work_true_arr = np.array(work_train_true)
        train_work_pred_arr = np.array(work_train_pred)
        val_work_true_arr = np.array(work_val_true)
        val_work_pred_arr = np.array(work_val_pred)

        train_work_mae = np.mean(
            np.abs(train_work_true_arr - train_work_pred_arr)
        )
        val_work_mae = np.mean(
            np.abs(val_work_true_arr - val_work_pred_arr)
        )
        self.train_work_mae.append(train_work_mae)
        self.val_work_mae.append(val_work_mae)

        print(
            "Epoch {}: Pull-off time MAE - train: {:.4f}, val: {:.4f} | "
            "Pull-off force MAE - train: {:.4f}, val: {:.4f} | "
            "Pull-off work MAE - train: {:.4f}, val: {:.4f}".format(
                epoch + 1,
                train_time_mae,
                val_time_mae,
                train_force_mae,
                val_force_mae,
                train_work_mae,
                val_work_mae,
            )
        )


def tcn_block(x, filters, kernel_size=3, dilation=1, dropout=0.1):
        y = Conv1D(filters, kernel_size, padding='causal', dilation_rate=dilation)(x)
        y = LayerNormalization()(y); y = Activation('relu')(y); y = Dropout(dropout)(y)
        y = Conv1D(filters, kernel_size, padding='causal', dilation_rate=dilation)(y)
        y = LayerNormalization()(y); y = Activation('relu')(y); y = Dropout(dropout)(y)
        # residual
        if x.shape[-1] != filters:
            x = Conv1D(filters, 1, padding='same')(x)
        return Add()([x, y])


def encoder_block(x, heads=4, dim=128, dropout=0.1, causal=False):
    # Get the input dimension
    input_dim = x.shape[-1]
    
    # Use input_dim as key_dim to ensure compatibility
    attn = tf.keras.layers.MultiHeadAttention(num_heads=heads, key_dim=input_dim, dropout=dropout)
    y = attn(x, x, attention_mask=None, use_causal_mask=causal)
    x = Add()([x, Dropout(dropout)(y)])
    x = LayerNormalization()(x)
    
    # Feed-forward network
    y = Dense(input_dim*4, activation='gelu')(x)
    y = Dense(input_dim)(y)
    x = Add()([x, Dropout(dropout)(y)])
    x = LayerNormalization()(x)
    return x