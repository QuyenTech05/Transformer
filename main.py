import torch
from torch.utils.data import DataLoader

from read import Read
from tokenizer import Tokenizer
from data_processor import DataProcessor


def main():

    # Configuration
    DATA_PATH = "rawdata/vi_wiki_all.txt"
    CHUNK_SIZE = 256
    STRIDE = 256
    BATCH_SIZE = 64

    DEVICE = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    # Khởi tạo đối tượng
    reader = Read(DATA_PATH)
    tokenizer = Tokenizer()
    processor = DataProcessor(CHUNK_SIZE, STRIDE)

    # Đọc dữ liệu
    text = reader.t_open(100000)

    # Tokenization
    encoded_text = tokenizer.encode(text)

    # Create Input and Label
    inputs, labels = processor.create_input_label(encoded_text)

    # Convert to Tensor
    processor.convert(inputs, labels)

    # Kiểm tra Dataset
    if len(processor) == 0:
        raise ValueError("Không đủ dữ liệu")

    # Create DataLoader
    text_dataloader = DataLoader(
        processor,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    # Lấy từng batch
    for inputs, labels in text_dataloader:

        inputs = inputs.to(DEVICE)
        labels = labels.to(DEVICE)

        print(
            f"Input batch shape: {inputs.shape} - "
            f"Label batch shape: {labels.shape}"
        )


if __name__ == "__main__":
    main()