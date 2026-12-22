import tiktoken


class Preprocessing:
    def __init__(self, raw_text, tokenizer=None):
        self.tokenizer = tiktoken.get_encoding('gpt2') if tokenizer == None else tokenizer
        self.token_ids = self.tokenizer.encode(raw_text)

if __name__ == "__main__":
    text = "I like to eat bananas with coffee"
    preprocessing = Preprocessing(text)
    print(preprocessing.token_ids)
