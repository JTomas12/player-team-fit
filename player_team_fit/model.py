"""Embedding MLP and event vocabulary based on the Mendes-Neves et al. LEM."""

import torch
from torch import nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EVENT_VARS = ["h", "e", "x", "y", "t", "a"]
CONTEXT = "p m s hg ag hr ar hy ay".split()
FEATURES = (
    EVENT_VARS
    + CONTEXT
    + [f"{side}_emb_{i}" for side in ("team", "opp", "player") for i in range(20)]
    + [f"c{lag}_{key}" for lag in (1, 2, 3) for key in EVENT_VARS]
)


class LEMTokenizer:
    def __init__(self):
        # Initialize a vocabulary dictionary where keys and values are the same for numbers 0 to 100
        self.vocab = {i: i for i in range(0, 101)}
        # Add an unknown token '<UNK>' to handle out-of-vocabulary terms
        self.vocab["<UNK>"] = -1

        # List of predefined event types for encoding and decoding event actions
        self.event_types_list = [
            "pass",
            "long_pass",
            "cross",
            "touch",
            "aerial_duel",
            "clearance",
            "interception",
            "loose_ball_duel",
            "defensive_duel",
            "offensive_duel",
            "dribble",
            "carry",
            "game_interruption",
            "own_goal",
            "throw_in",
            "free_kick",
            "goal_kick",
            "infraction",
            "corner",
            "acceleration",
            "offside",
            "right_foot_shot",
            "left_foot_shot",
            "head_shot",
            "goalkeeper_exit",
            "save",
            "shot_against",
            "fairplay",
            "yellow_card",
            "red_card",
            "first_half_end",
            "game_end",
        ]

        # Reverse vocabulary for decoding: maps event type indexes back to event names
        self.event_types_reverse_vocab = {}

        # Populate vocab with event types, mapping each type to a unique integer ID
        for i, event_type in enumerate(self.event_types_list):
            self.vocab[event_type] = i
            self.event_types_reverse_vocab[i] = event_type

        # Reverse vocab to allow decoding IDs back to their original tokens
        self.reverse_vocab = {v: k for k, v in self.vocab.items()}

        # Define a constant for unknown token ID to handle unrecognized tokens in input
        self.UNK_TOKEN_ID = self.vocab["<UNK>"]

    def encode_event_types(self, data_to_encode):
        """
        Encodes a sequence of event types into corresponding integer IDs using the vocabulary.

        Args:
            data_to_encode (Series): Data structure (e.g., pandas Series) of event types to encode.

        Returns:
            Series: A series where each event type is replaced with its corresponding integer ID.
        """
        return data_to_encode.map(self.vocab)

    def decode_event_types(self, data_to_decode):
        """
        Decodes a sequence of integer IDs back into their respective event type names.

        Args:
            data_to_decode (Series): Data structure (e.g., pandas Series) of integer IDs to decode.

        Returns:
            Series: A series where each integer ID is replaced with its corresponding event type name.
        """
        return data_to_decode.map(self.event_types_reverse_vocab)


class MLPWithEmbeddings(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, dropout_rate=0.25):
        super().__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        layers = [
            nn.Linear(input_size, hidden_size[0]),
            nn.BatchNorm1d(hidden_size[0]),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        ]

        for i in range(len(hidden_size) - 1):
            layers.extend(
                [
                    nn.Linear(hidden_size[i], hidden_size[i + 1]),
                    nn.BatchNorm1d(hidden_size[i + 1]),
                    nn.ReLU(),
                    nn.Dropout(dropout_rate),
                ]
            )

        layers.append(nn.Linear(hidden_size[-1], output_size))

        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)

    def predict(self, x):
        with torch.no_grad():
            x = torch.tensor(x.values, dtype=torch.float32).to(DEVICE)
            return torch.argmax(self.forward(x), dim=1).cpu().numpy()

    def predict_proba(self, x):
        with torch.no_grad():
            x = torch.tensor(x.values, dtype=torch.float32).to(DEVICE)
            return torch.softmax(self.forward(x), dim=1).cpu().numpy()
