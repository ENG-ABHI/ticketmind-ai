from sklearn.feature_extraction.text import TfidfVectorizer


def create_tfidf_vectors(tickets):

    vectorizer = TfidfVectorizer()

    vectors = vectorizer.fit_transform(tickets)

    return vectors, vectorizer