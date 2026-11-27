from dataclasses import dataclass


@dataclass(frozen=True)
class Vocabulary:
    characters: str

    def __post_init__(self):
        if not self.characters or len(set(self.characters)) != len(self.characters):
            raise ValueError("Vocabulary must contain unique characters.")

    @classmethod
    def from_labels(cls, labels):
        return cls("".join(sorted(set("".join(labels)))))

    @property
    def classes(self):
        return len(self.characters) + 1

    def encode(self, label):
        encoding = {char: i for i, char in enumerate(self.characters, 1)}
        try:
            return [encoding[char] for char in label]
        except KeyError as exc:
            raise ValueError(f"Unsupported character {exc.args[0]!r}.") from exc

    def decode(self, indices):
        return "".join(self.characters[i - 1] for i in indices if 0 < i < self.classes)


def required_steps(label):
    return len(label) + sum(left == right for left, right in zip(label, label[1:]))
