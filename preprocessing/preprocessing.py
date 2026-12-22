import tiktoken


class Preprocessing:
    def __init__(self):
        self.tokenizer = tiktoken.get_encoding('gpt2')

    def from_file(self, filename):
        with open(filename, encoding='utf-8') as f:
            raw_text = f.read()
        return self.from_raw(raw_text)

    def from_raw(self, raw_text):
        return self.tokenizer.encode(raw_text)

if __name__ == "__main__":
    text = "I like to eat bananas with coffee"
    preprocessing = Preprocessing()
    token_ids = preprocessing.from_raw(text)
    print(token_ids)
