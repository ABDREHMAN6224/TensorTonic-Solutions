class SimpleTokenizer:
    def __init__(self):
        self.word_to_id = {}
        self.id_to_word = {}
        self.vocab_size = 0
        self.pad_token = "<PAD>"
        self.unk_token = "<UNK>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"

    def build_vocab(self, texts: list[str]) -> None:
        """
        Builds the vocabulary in place.
        """
        special_tokens = [
            self.pad_token,
            self.unk_token,
            self.bos_token,
            self.eos_token
        ]
        self.word_to_id = {tok:i for i,tok in enumerate(special_tokens)}
        words = set()
        
        for text in texts:
            for word in text.split():
                words.add(word.lower())
        words = sorted(words)


        for word in words:
            self.word_to_id[word] = len(self.word_to_id)

        self.id_to_word= {
                idx:word for word,idx in self.word_to_id.items()
        }

        self.vocab_size = len(self.word_to_id)

    def encode(self, text: str) -> list[int]:
        """
        Returns token IDs for the input text.
        """
        return [self.word_to_id.get(word,self.word_to_id[self.unk_token]) for word in text.lower().split()]

    def decode(self, ids: list[int]) -> str:
        """
        Returns the decoded, space-separated text.
        """
        return " ".join([self.id_to_word.get(id,self.unk_token) for id in ids])
