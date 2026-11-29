import torch
from torch.utils.data import Dataset


class DataProcessor(Dataset):

    def __init__(self, chunk_size=256, stride=256):
        self.chunk_size = chunk_size
        self.stride = stride
        self.all_inputs = None
        self.all_labels = None

    def create_input_label(self, encoded_text):

        all_inputs = []
        all_labels = []

        for i in range(
            0,
            len(encoded_text) - self.chunk_size,
            self.stride
        ):

            inputs = encoded_text[i:i + self.chunk_size]

            labels = encoded_text[i + 1:i + self.chunk_size + 1]

            all_inputs.append(inputs)
            all_labels.append(labels)

        return all_inputs, all_labels

    def convert(self, all_inputs, all_labels):

        self.all_inputs = torch.tensor(
            all_inputs,
            dtype=torch.long
        ).reshape(-1, self.chunk_size)

        self.all_labels = torch.tensor(
            all_labels,
            dtype=torch.long
        ).reshape(-1, self.chunk_size)

        return self.all_inputs, self.all_labels

    def __len__(self):
        if self.all_inputs is None:
            return 0

        return len(self.all_inputs)

    def __getitem__(self, index):
        return self.all_inputs[index], self.all_labels[index]