import torch
from torch.utils.data import DataLoader, Dataset

from preprocessing import Preprocessing


class BasicDataset(Dataset):
    def __init__(self, tokens, window=1, stride=1):
        super().__init__()
        self.inputs = []
        self.targets = []

        # Implementing a sliding window to define the targets
        for i in range(0, len(tokens) - window, stride):
            inputs_chunk = tokens[i : i + window]
            targets_chunk = tokens[i + 1 : i + window + 1]

            self.inputs.append(torch.tensor(inputs_chunk))
            self.targets.append(torch.tensor(targets_chunk))

    def __getitem__(self, index):
        return self.inputs[index], self.targets[index]

    def __len__(self):
        return len(self.inputs)

def create_dataloader(dataset, batch_size=4,
    num_workers=0, shuffle=False, drop_last=True):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        drop_last=drop_last
    )

if __name__ == "__main__":
    text = "I like to eat bananas with coffee"
    preprocessing = Preprocessing(text)
    token_ids = preprocessing.token_ids
    dataset = BasicDataset(token_ids, window=2, stride=1)
    dataloader = create_dataloader(dataset, batch_size=2, shuffle=False)
    inputs, targets = next(iter(dataloader))
    print(inputs, '->', targets)
