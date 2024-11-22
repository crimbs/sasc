import abc
import collections
import dataclasses
import math
import pathlib
import pprint
import random
import typing

T = typing.TypeVar("T")


class Distribution(abc.ABC):
    "Abstract base class for probability distributions."

    @abc.abstractmethod
    def sample(self, rng: random.Random) -> T:
        "Generate a sample from the distribution using the provided seed."

    @abc.abstractmethod
    def log_prob(self, value: T) -> float:
        "Calculate the log probability of a given value."

    @abc.abstractmethod
    def propose(self, value: T, rng: random.Random) -> T:
        "Propose a new value based on the current value and a random seed."


def simulated_annealing(
    distribution: Distribution,
    rng: random.Random,
    initial_temp: float = 1.0,
    cooling_rate: float = 0.99,
    num_iters: int = 5_000,
):
    "Find a value that maximizes the log probability of a given distribution."
    value = distribution.sample(rng)
    log_prob = distribution.log_prob(value)
    temp = initial_temp

    for _ in range(num_iters):
        proposed_value = distribution.propose(value, rng)
        proposed_log_prob = distribution.log_prob(proposed_value)
        log_acceptance_prob = (proposed_log_prob - log_prob) / temp
        if log_acceptance_prob >= 0:
            acceptance_prob = 1
        else:
            acceptance_prob = math.exp(log_acceptance_prob)

        if proposed_log_prob > log_prob or rng.random() < acceptance_prob:
            log_prob = proposed_log_prob
            value = proposed_value

        temp = max(temp * cooling_rate, 1e-10)  # prevent divide by zero

    return value


def get_ngrams(text: str, n: int) -> list[str]:
    "Generate n-grams using a sliding window."
    if n <= 0:
        raise ValueError("n must be a positive integer")
    if len(text) < n:
        return []
    return [text[i : i + n] for i in range(len(text) - n + 1)]


def sanitise(text: str, alphabet: str) -> str:
    "Sanitise the text to include only valid characters and remove double spaces."
    valid_chars = set(alphabet)
    sanitised_text = "".join(
        char if char in valid_chars else " " for char in text.upper()
    )
    return " ".join(sanitised_text.split())


def get_ngram_freqs(text: str, ngram_weights: dict[int, float]) -> dict[str, float]:
    "Generate weighted frequency distributions of n-grams from the text."
    ngram_freqs = collections.defaultdict(float)
    for n in ngram_weights.keys():
        ngrams = get_ngrams(text, n)
        counts = collections.Counter(ngrams)
        total_count = sum(counts.values())
        for ngram, count in counts.items():
            ngram_freqs[ngram] += count / total_count
    return dict(ngram_freqs)


@dataclasses.dataclass(frozen=True)
class SubstitutionCipher(Distribution):
    alphabet: str
    ciphertext: str
    ngram_freqs: dict[str, float]
    ngram_weights: dict[int, float]

    def sample(self, rng: random.Random) -> str:
        return "".join(rng.sample(self.alphabet, len(self.alphabet)))

    def log_prob(self, value: str) -> float:
        decrypted_text = self.decrypt(value)
        text_length = len(decrypted_text)

        if text_length == 0:
            return float("-inf")

        log_p = 0.0
        for n, weight in self.ngram_weights.items():
            ngram_counts = collections.Counter(get_ngrams(decrypted_text, n))
            for ngram, count in ngram_counts.items():
                freq = self.ngram_freqs.get(ngram, 1e-10)
                log_p += weight * count * math.log(freq)

        return log_p / text_length

    def decrypt(self, value: str) -> str:
        "Decrypt the ciphertext using the given key value and alphabet."
        table = str.maketrans(value, self.alphabet)
        return self.ciphertext.translate(table)

    def propose(self, value: str, rng: random.Random) -> str:
        "Propose an adjacent key value by swapping two random characters."
        i, j = rng.sample(range(len(value)), 2)
        key_list = list(value)
        key_list[i], key_list[j] = key_list[j], key_list[i]
        return "".join(key_list)


def encrypt(plaintext: str, alphabet: str, rng: random.Random) -> str:
    "Encrypt the plaintext using a randomly shuffled version of the alphabet."
    shuffled_alphabet = "".join(rng.sample(alphabet, len(alphabet)))
    table = str.maketrans(alphabet, shuffled_alphabet)
    return plaintext.translate(table)


def print_leaderboard(
    ngram_freqs: dict[str, float], ngram_weights: dict[int, float], top_n: int = 5
):
    "Print the top N n-grams for each n in ngram_weights."
    for n, weight in ngram_weights.items():
        ngrams = {k: v for k, v in ngram_freqs.items() if len(k) == n}
        top_ngrams = sorted(ngrams.items(), key=lambda item: item[1], reverse=True)[
            :top_n
        ]
        print(f"Top {top_n} {n}-grams (weight: {weight}):")
        pprint.pp(top_ngrams)


def print_proposal(distribution: Distribution, rng):
    value = distribution.sample(rng)
    for _ in range(50):
        value = distribution.propose(value, rng)
        print(value)


def main():
    rng = random.Random(42)
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ ."
    plaintext = pathlib.Path("plaintext.txt").read_text()
    plaintext = sanitise(plaintext, alphabet)
    ciphertext = encrypt(plaintext, alphabet, rng)
    print(f"ciphertext: {ciphertext}")

    ngram_weights = {3: 0.2, 4: 0.8}
    assert sum(ngram_weights.values()) == 1
    text = pathlib.Path("books.txt").read_text()
    text = sanitise(text, alphabet)
    ngram_freqs = get_ngram_freqs(text, ngram_weights)
    print_leaderboard(ngram_freqs, ngram_weights)

    distribution = SubstitutionCipher(alphabet, ciphertext, ngram_freqs, ngram_weights)
    best_guess = simulated_annealing(distribution, rng)
    print(distribution.decrypt(best_guess))


if __name__ == "__main__":
    main()
