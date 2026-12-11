from src.nlp.data_loader import load_tickets
from src.nlp.vectorizer import create_tfidf_vectors
from src.models.intent_classifier import train_classifier


def main():
    file_path = "data/processed/sample_tickets.csv"

    X, y = load_tickets(file_path)

    vectors, vectorizer = create_tfidf_vectors(X)

    model = train_classifier(vectors, y)

    print("Model trained successfully!")
    print("Number of training tickets:", len(X))
    print("Number of intent categories:", y.nunique())
    new_ticket = ["My debit card is not working"]

    new_vectors = vectorizer.transform(new_ticket)

    prediction = model.predict(new_vectors)

    print("\nNew customer ticket:", new_ticket[0])
    print("Predicted intent:", prediction[0])


if __name__ == "__main__":
    main()