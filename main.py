from sklearn.model_selection import train_test_split
from src.nlp.data_loader import load_tickets
from src.nlp.vectorizer import create_tfidf_vectors
from src.models.intent_classifier import train_classifier
from src.models.evaluation import evaluate_model


def main():
    file_path = "data/processed/sample_tickets.csv"

    X, y = load_tickets(file_path)

    # Split the dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    # Learn vocabulary and IDF from training data only
    X_train_vectors, vectorizer = create_tfidf_vectors(X_train)

    # Transform test data using the same vectorizer
    X_test_vectors = vectorizer.transform(X_test)

    # Train model
    model = train_classifier(X_train_vectors, y_train)

    # Evaluate model
    accuracy, report, matrix = evaluate_model(
        model,
        X_test_vectors,
        y_test
    )

    print("\nAccuracy:", accuracy)
    print("\nClassification Report:\n", report)
    print("\nConfusion Matrix:\n", matrix)


if __name__ == "__main__":
    main()