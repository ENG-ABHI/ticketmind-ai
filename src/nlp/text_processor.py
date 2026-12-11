vocabulary = {
    "my": 0,
    "bank": 1,
    "transfer": 2,
    "failed": 3,
    "card": 4,
    "payment": 5,
    "is": 6,
    "pending": 7
}

sentence = "my bank transfer failed"

tokens = sentence.split()

encoded = [vocabulary[word] for word in tokens]

print("Original:", sentence)
print("Tokens:", tokens)
print("Encoded:", encoded)