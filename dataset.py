from torch.utils.data import Dataset
from models import batch_createtofinstance
from utils import gettofdata
import torch
import numpy as np
from sklearn.preprocessing import StandardScaler
from tqdm.auto import tqdm   # auto handles notebooks & terminals


class FastGestureDataset(Dataset):

    def __init__(self, data, le, seq_len, train=True, scaler=None, show_progress=True):
        self.seq_len = seq_len
        self.X_data = []
        self.Y_data = []
        self.tof_data = []
        self.tempdist = []
        self.demo_data = []
        self.scaler = scaler
        self.is_train = train

        real_feats = [
            "accx", "accy", "accz", 
            "gx", "gy", "gz", "rot_x", "rot_y", "rot_z","rot_w", 
            "roll", "pitch", "yaw",
            "thm_1", "thm_2", "thm_3", "thm_4", "thm_5",
        ]
        
        binary_feats = ["handedness", "adult_child", "sex"]
        cont_feats   = ["age", "elbow_to_wrist_cm", "shoulder_to_wrist_cm", "height_cm"]
        demo_feats   = binary_feats + cont_feats

        
        print("--- Creating FastGestureDataset ---")
        grouped = data.group_by("sequence_id", maintain_order=True)
        num_groups = data["sequence_id"].n_unique()

        iterator = grouped
        if show_progress:
            iterator = tqdm(grouped, total=num_groups, desc="Building dataset", leave=False)

        for seq_id, temp in iterator:
            handedness = temp["handedness"][0]
            gesture = temp["gesture"][0]

            tofs = torch.tensor(gettofdata(temp, handedness))
            tofs[torch.isnan(tofs)] = 0
            tofs = (tofs + 1) / 256.0

            x_seq = temp.select(real_feats).to_numpy()[-seq_len:]

            # Padding if shorter than required
            if len(x_seq) < seq_len:
                pad_width = seq_len - len(x_seq)
                x_seq = np.pad(x_seq, ((pad_width, 0), (0, 0)), mode="constant")

            demo_vals = temp.select(demo_feats).to_numpy()[0]
            self.demo_data.append(demo_vals)
            self.tof_data.append(tofs)
            self.X_data.append(x_seq)
            self.Y_data.append(le.transform([gesture])[0])

        self.X_data = np.array(self.X_data, dtype=np.float32)
        self.Y_data = np.array(self.Y_data, dtype=np.int64)
        self.tof_data = batch_createtofinstance(
            torch.tensor(np.array(self.tof_data, dtype=np.float32))
        )
        self.demo_data = np.array(self.demo_data, dtype=np.float32)

        if self.is_train:
            # fit only on continuous features
            self.scaler = StandardScaler().fit(self.demo_data[:, len(binary_feats):])
            scaled_cont = self.scaler.transform(self.demo_data[:, len(binary_feats):])
            self.demo_data = np.concatenate([self.demo_data[:, :len(binary_feats)], scaled_cont], axis=1)
        else:
            if self.scaler is not None:
                scaled_cont = self.scaler.transform(self.demo_data[:, len(binary_feats):])
                self.demo_data = np.concatenate([self.demo_data[:, :len(binary_feats)], scaled_cont], axis=1)
        # scale demographics
        
        print("--- Dataset created successfully ---")

    def __len__(self):
        return len(self.X_data)

    def __getitem__(self, idx):
        return self.tof_data[idx], self.X_data[idx], self.Y_data[idx], self.demo_data[idx]
