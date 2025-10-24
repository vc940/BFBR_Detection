import numpy as np
import polars as pl
from scipy.spatial.transform import Rotation as R
import torch
import torch.nn as nn
from scipy.interpolate import Rbf

def remove_gravity_from_acc(acc_data, rot_data):

    if isinstance(acc_data, pl.DataFrame):
        acc_values = acc_data.select(["acc_x", "acc_y", "acc_z"]).to_numpy()
    else:
        acc_values = acc_data

    if isinstance(rot_data, pl.DataFrame):
        quat_values = rot_data.select(["rot_x", "rot_y", "rot_z", "rot_w"]).to_numpy()
    else:
        quat_values = rot_data

    num_samples = acc_values.shape[0]
    linear_accel = np.zeros_like(acc_values)

    gravity_world = np.array([0, 0, 9.81])

    for i in range(num_samples):
        if np.all(np.isnan(quat_values[i])) or np.all(np.isclose(quat_values[i], 0)):
            linear_accel[i, :] = acc_values[i, :]
            continue

        try:
            rotation = R.from_quat(quat_values[i])
            gravity_sensor_frame = rotation.apply(gravity_world, inverse=True)
            linear_accel[i, :] = acc_values[i, :] - gravity_sensor_frame
        except ValueError:
            linear_accel[i, :] = acc_values[i, :]

    return linear_accel

def compute_angular_acceleration(df, quat_cols=['rot_x', 'rot_y', 'rot_z', 'rot_w'], delta_t=1):
    """
    Computes angular acceleration for each sequence in the DataFrame.

    Args:
        df (pl.DataFrame): The input DataFrame with sequence data.
        quat_cols (list): List of quaternion column names.
        delta_t (int): Time delta.

    Returns:
        pl.DataFrame: DataFrame with added angular acceleration columns (gx, gy, gz).
    """

    def process_group(group_df):
        """Helper function to process each group in a Polars group_by operation."""
        quats = group_df.select(quat_cols).to_numpy()

        if len(quats) < 2:
            return group_df.with_columns([
                pl.lit(0.0).alias("gx"),
                pl.lit(0.0).alias("gy"),
                pl.lit(0.0).alias("gz"),
            ])

        angular_velocities = []
        for i in range(len(quats) - 1):
            q1 = R.from_quat(quats[i])
            q2 = R.from_quat(quats[i+1])
            dq = q1.inv() * q2
            omega = dq.as_rotvec() / delta_t
            angular_velocities.append(omega)

        angular_velocities = np.array(angular_velocities)

        if len(angular_velocities) < 2:
            angular_acc = np.zeros((len(group_df), 3))
        else:
            angular_acc = np.diff(angular_velocities, axis=0) / delta_t
            # Pad to match original group length
            angular_acc = np.vstack([np.zeros((2, 3)), angular_acc])

        # Create Polars Series for the new columns
        gx_series = pl.Series("gx", angular_acc[:, 0])
        gy_series = pl.Series("gy", angular_acc[:, 1])
        gz_series = pl.Series("gz", angular_acc[:, 2])

        return group_df.with_columns([gx_series, gy_series, gz_series])

    # Apply the processing function to each sequence group
    return df.group_by("sequence_id", maintain_order=True).map_groups(process_group)

def createtofinstance(tof_data):
    ST1 = np.vstack([tof_data[1],tof_data[0]])
    
    zeros = np.zeros((8,8))
    ST2 = np.hstack([tof_data[4],zeros,tof_data[3]])
    zeros1 = np.zeros((8,8))
    zeros2 = np.zeros((8,8))
    zeros3 = np.zeros((16,8))
    zeros4 = np.zeros((16,8))
    ST1 = np.hstack([zeros3,ST1,zeros4])
    ST3 = np.hstack([zeros1,tof_data[2],zeros2])
    return np.vstack([ST1,ST2,ST3])

def batch_createtofinstance(batch_tensor):
    # Input shape: [B, T, 5, 8, 8]
    B, T, _, _, _ = batch_tensor.shape
    output = torch.zeros((B, T, 32, 24))
    
    for b in range(B):
        for t in range(T):
            tof_np = batch_tensor[b, t].numpy()
            out_np = createtofinstance(tof_np)
            # output[b, t] = torch.tensor(out_np.copy())
            output[b, t] = torch.tensor(out_np)
    
    return output

def gettofdata(data, handedness):
    """
    Extracts and reshapes Time-of-Flight (ToF) sensor data for a sequence.

    Args:
        data (pl.DataFrame): Polars DataFrame for a single sequence.
        handedness (int): The handedness of the subject.

    Returns:
        np.ndarray: The processed ToF data.
    """
    tof_cols = [[f"tof_{i}_v{j}" for j in range(64)] for i in range(1, 6)]
    
    if data.height == 0:
        return np.array([]) # Return empty array if no data

    # Extract data as a 3D array
    sequence_data = np.stack([data.select(tof).to_numpy() for tof in tof_cols], axis=1)
    sequence_data = sequence_data.reshape((sequence_data.shape[0], sequence_data.shape[1], 8, 8))

    # Flip sensor data based on handedness
    if handedness == 0:
        reversalx = [0, 2, 3]
        reversaly = [1, 4]
        for i in reversalx:
            sequence_data[i] = np.fliplr(sequence_data[i])
        for j in reversaly:
            sequence_data[j] = np.flipud(sequence_data[j]) # Corrected from i to j

    # Pad or truncate to a fixed sequence length (100)
    if sequence_data.shape[0] < 100:
        pad_len = 100 - sequence_data.shape[0]
        padding = np.full((pad_len, sequence_data.shape[1], 8, 8), -1.0)
        sequence_data = np.concatenate((padding, sequence_data), axis=0)
    elif sequence_data.shape[0] > 100:
        sequence_data = sequence_data[-100:]

    return sequence_data

def gettempdist(data):

    sensor_positions = np.array([
        [0.65, 0.7],
        [0.65, 0.9],
        [0.9, 0.5],
        [0.65, 0.1],
        [0.1, 0.5]
    ])
    temp_cols = ["thm_1", "thm_2", "thm_3", "thm_4", "thm_5"]
    
    # Extract temperature data to a NumPy array
    temperatures_arr = data.select(temp_cols).to_numpy().astype(float)

    stacked = []
    # Iterate over the numpy array, which is much faster than iterrows
    for temperatures in temperatures_arr:
        mean_val = np.nanmean(temperatures)
        temperatures = np.where(np.isnan(temperatures), mean_val, temperatures)
        
        x = sensor_positions[:, 0]
        y = sensor_positions[:, 1]
        rbf = Rbf(x, y, temperatures, function='multiquadric', epsilon=0.5)
        grid_x, grid_y = np.meshgrid(np.linspace(0, 1, 28), np.linspace(0, 1, 28))
        grid_z = rbf(grid_x, grid_y)
        stacked.append(grid_z)
        
    stacked = np.array(stacked)
    
    # Pad or truncate to a fixed sequence length (100)
    if stacked.shape[0] < 100:
        pad_len = 100 - stacked.shape[0]
        padding = np.full((pad_len, 28, 28), 0)
        stacked = np.concatenate((padding, stacked), axis=0)
    elif stacked.shape[0] > 100:
        stacked = stacked[-100:]
        
    return stacked
