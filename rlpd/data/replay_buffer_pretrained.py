# import numpy as np
# from typing import Optional
# from flax.core import frozen_dict
# import copy

# class FeatureReplayBufferSample:
#     def __init__(
#         self,
#         observation_sample: dict,
#         action_sample: np.ndarray,
#         capacity: int,
#         next_observation_sample: Optional[dict] = None,
#         seed: int = 0,
#     ):
#         if next_observation_sample is None:
#             next_observation_sample = observation_sample

#         self.capacity = capacity
#         self.insert_index = 0
#         self.size = 0
#         self.np_random = np.random.default_rng(seed)

#         # --- Speicher für das Dataset im demos_to_feature_dataset-Format ---
#         self.dataset = dict(
#             observations=[None] * capacity,        # list of dicts: {"state":..., "pixels":...}
#             next_observations=[None] * capacity,   # same structure
#             actions=np.zeros((capacity, *action_sample.shape), dtype=action_sample.dtype),
#             rewards=np.zeros((capacity,), dtype=np.float32),
#             dones=np.zeros((capacity,), dtype=np.float32),
#             masks=np.zeros((capacity,), dtype=np.float32),
#         )

#     def insert(self, data_dict: dict):
#         idx = self.insert_index

#         # direkte Speicherung der dicts
#         self.dataset["observations"][idx] = copy.deepcopy(data_dict["observations"])
#         self.dataset["next_observations"][idx] = copy.deepcopy(data_dict["next_observations"])
#         self.dataset["actions"][idx] = data_dict["actions"]
#         self.dataset["rewards"][idx] = data_dict["rewards"]
#         self.dataset["dones"][idx] = data_dict["dones"]
#         self.dataset["masks"][idx] = data_dict["masks"]

#         self.insert_index = (self.insert_index + 1) % self.capacity
#         self.size = min(self.size + 1, self.capacity)

#     def sample(self, batch_size: int):
#         idx = self.np_random.integers(self.size, size=batch_size)

#         # ---------- OBS ----------
#         obs_states = np.stack(
#             [self.dataset["observations"][i]["state"] for i in idx],
#             axis=0,
#         )

#         obs_pixels = np.stack(
#             [self.dataset["observations"][i]["pixels"] for i in idx],
#             axis=0,
#         )

#         # ---------- NEXT OBS ----------
#         next_obs_states = np.stack(
#             [self.dataset["next_observations"][i]["state"] for i in idx],
#             axis=0,
#         )

#         next_obs_pixels = np.stack(
#             [self.dataset["next_observations"][i]["pixels"] for i in idx],
#             axis=0,
#         )

#         batch = dict(
#             observations=dict(
#                 state=obs_states,
#                 pixels=obs_pixels,
#             ),
#             next_observations=dict(
#                 state=next_obs_states,
#                 pixels=next_obs_pixels,
#             ),
#             actions=self.dataset["actions"][idx],
#             rewards=self.dataset["rewards"][idx],
#             dones=self.dataset["dones"][idx],
#             masks=self.dataset["masks"][idx],
#         )

#         return frozen_dict.freeze(batch)



import numpy as np
from typing import Optional
from flax.core import frozen_dict
import copy

class FeatureReplayBufferSample:
    def __init__(
        self,
        observation_sample: dict,
        action_sample: np.ndarray,
        capacity: int,
        next_observation_sample: Optional[dict] = None,
        seed: int = 0,
        encode_batch_size: int = 256,
    ):
        """
        :param encode_batch_size: Anzahl an Samples, die gecacht werden, bevor der Encoder sie verarbeitet
        """
        if next_observation_sample is None:
            next_observation_sample = observation_sample

        self.capacity = capacity
        self.insert_index = 0
        self.size = 0
        self.np_random = np.random.default_rng(seed)
        self.encode_batch_size = encode_batch_size

        # --- Speicher für das Dataset ---
        self.dataset = dict(
            observations=[None] * capacity,        # Feature-Dicts {"state":..., "pixels":...}
            next_observations=[None] * capacity,
            actions=np.zeros((capacity, *action_sample.shape), dtype=action_sample.dtype),
            rewards=np.zeros((capacity,), dtype=np.float32),
            dones=np.zeros((capacity,), dtype=np.float32),
            masks=np.zeros((capacity,), dtype=np.float32),
        )

        # --- temporärer Cache für unkodierte Beobachtungen ---
        self.pending_obs = []
        self.pending_next_obs = []
        self.pending_actions = []
        self.pending_rewards = []
        self.pending_dones = []
        self.pending_masks = []

    def insert(self, data_dict: dict):
        """Speichert neue Roh-Obs vorübergehend im Pending-Cache."""
        self.pending_obs.append(copy.deepcopy(data_dict["observations"]))
        self.pending_next_obs.append(copy.deepcopy(data_dict["next_observations"]))
        self.pending_actions.append(data_dict["actions"])
        self.pending_rewards.append(data_dict["rewards"])
        self.pending_dones.append(data_dict["dones"])
        self.pending_masks.append(data_dict["masks"])

        # Wenn Cache voll, automatisch encoden
        if len(self.pending_obs) >= self.encode_batch_size:
            self.encode_pending(self.encoder)  # Encoder muss vorher gesetzt werden

    def set_encoder(self, encoder):
        """Setzt den Encoder für spätere Batch-Verarbeitung."""
        self.encoder = encoder

    def encode_pending(self, encoder=None):
        """Konvertiert alle gecachten Roh-Obs zu Feature-Vektoren und speichert sie im Replay Buffer."""
        if encoder is None:
            encoder = self.encoder

        if len(self.pending_obs) == 0:
            return  # nichts zu tun

        batch_size = len(self.pending_obs)

        # --- Batchweise Encoder-Forward ---
        obs_features = [self._convert_obs_feature(o, encoder) for o in self.pending_obs]
        next_obs_features = [self._convert_obs_feature(o, encoder) for o in self.pending_next_obs]

        # --- Insert in Replay Buffer ---
        for i in range(batch_size):
            idx = self.insert_index
            self.dataset["observations"][idx] = obs_features[i]
            self.dataset["next_observations"][idx] = next_obs_features[i]
            self.dataset["actions"][idx] = self.pending_actions[i]
            self.dataset["rewards"][idx] = self.pending_rewards[i]
            self.dataset["dones"][idx] = self.pending_dones[i]
            self.dataset["masks"][idx] = self.pending_masks[i]

            self.insert_index = (self.insert_index + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

        # --- Cache leeren ---
        self.pending_obs.clear()
        self.pending_next_obs.clear()
        self.pending_actions.clear()
        self.pending_rewards.clear()
        self.pending_dones.clear()
        self.pending_masks.clear()

    @staticmethod
    def _convert_obs_feature(obs, encoder):
        """
        Erwartet obs im Pending-Format:
        {
            "state": np.array(...),
            "pixels": np.array(H,W,3)
        }
        Führt Encoder auf pixels aus und gibt Feature-Dict zurück.
        """
        state = obs["state"].astype(np.float32)
        pixels = obs["pixels"].astype(np.float32)  # sicherstellen dtype

        # Encoder nur auf Pixel-Bild
        feature_pixels = encoder.forward(pixels)  # -> Feature-Vektor

        return {"state": state, "pixels": feature_pixels[0]}

    def sample(self, batch_size: int):
        """Zufälliges Sampling von Feature-Daten aus dem Replay Buffer."""
        idx = self.np_random.integers(self.size, size=batch_size)

        obs_states = np.stack([self.dataset["observations"][i]["state"] for i in idx], axis=0)
        obs_pixels = np.stack([self.dataset["observations"][i]["pixels"] for i in idx], axis=0)

        next_obs_states = np.stack([self.dataset["next_observations"][i]["state"] for i in idx], axis=0)
        next_obs_pixels = np.stack([self.dataset["next_observations"][i]["pixels"] for i in idx], axis=0)

        batch = dict(
            observations=dict(state=obs_states, pixels=obs_pixels),
            next_observations=dict(state=next_obs_states, pixels=next_obs_pixels),
            actions=self.dataset["actions"][idx],
            rewards=self.dataset["rewards"][idx],
            dones=self.dataset["dones"][idx],
            masks=self.dataset["masks"][idx],
        )
        return frozen_dict.freeze(batch)