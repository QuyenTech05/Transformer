import tiktoken


class Tokenizer:

    def __init__(self, encoding_name="o200k_base"):
        self.tokenizer = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self.tokenizer.n_vocab

    def encode(self, text):
        return self.tokenizer.encode(text, disallowed_special=())

    def decode(self, token_ids):
        return self.tokenizer.decode(token_ids)

    def tokenize(self, text):
        return [
            self.tokenizer.decode_single_token_bytes(token_id)
            for token_id in self.encode(text)
        ]