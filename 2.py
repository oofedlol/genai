import gensim.downloader as api
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Load pre-trained word vectors
print("Loading pre-trained word vectors...")
word_vectors = api.load("word2vec-google-news-300")

# Function to perform vector arithmetic and find similar words
def explore_word_relationships(word1, word2, word3):
    try:
        vec1 = word_vectors[word1]
        vec2 = word_vectors[word2]
        vec3 = word_vectors[word3]

        result_vector = vec1 - vec2 + vec3

        similar_words = word_vectors.similar_by_vector(result_vector, topn=5)

        print(f"\nWord Relationship: {word1} - {word2} + {word3}")
        print("Most similar words:")

        for word, similarity in similar_words:
            print(f"{word}: {similarity:.4f}")

    except KeyError as e:
        print(f"Error: {e} not found in the vocabulary.")

# Example word relationships
explore_word_relationships("king", "man", "woman")



# Function to find most similar words
def find_most_similar(word):
    try:
        similar_words = word_vectors.most_similar(word, topn=5)

        print(f"\nMost similar words to '{word}':")

        for similar_word, similarity in similar_words:
            print(f"{similar_word}: {similarity:.4f}")

    except KeyError as e:
        print(f"Error: {e} not found in the vocabulary.")

# Example usage
find_most_similar("king")
find_most_similar("computer")

# Function to visualize word embeddings
def visualize(words, title, method):

    vectors = np.array([word_vectors[word] for word in words])

    if method == "pca":
        model = PCA(n_components=2)
    else:
        model = TSNE(n_components=2, random_state=42, perplexity=5)

    points = model.fit_transform(vectors)

    plt.figure(figsize=(8,6))

    for i, word in enumerate(words):
        plt.scatter(points[i,0], points[i,1])
        plt.text(points[i,0], points[i,1], word)

    plt.title(title + " - " + method.upper())
    plt.grid()
    plt.show()

# Royal domain visualization
royal_words = [
    "king", "queen", "prince", "princess",
    "kingdom", "throne", "palace",
    "crown", "royal", "empire"
]

visualize(royal_words, "Royal Domain", "pca")
visualize(royal_words, "Royal Domain", "tsne")

# Technology domain visualization
tech_words = [
    "computer", "software", "hardware",
    "algorithm", "data", "network",
    "programming", "machine",
    "learning", "artificial"
]

visualize(tech_words, "Technology Domain", "pca")
visualize(tech_words, "Technology Domain", "tsne")