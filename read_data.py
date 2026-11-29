class Read:
    def __init__(self, link: str):
        self.link = link

    def t_open(self):
        with open(self.link, "r", encoding="utf-8") as file:
            content = file.read()

        return content



# text = "Tôi đang học Transformer."

# print(tokenizer.tokenize(text))
# print(tokenizer.encode(text))
# print(tokenizer.vocab_size)