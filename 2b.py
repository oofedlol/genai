# pip install gensim scikit-learn matplotlib

import gensim.downloader as api
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

print("Loading model...")
model = api.load("word2vec-google-news-300")

# Domain-specific words (tech)
tech_words = ["computer", "software", "hardware", "algorithm",
              "data", "network", "programming", "machine",
              "learning", "artificial"]

# Get vectors
vectors = np.array([model[w] for w in tech_words])

# PCA Visualization
pca = PCA(n_components=2)
result = pca.fit_transform(vectors)

plt.figure(figsize=(7, 5))
for i, word in enumerate(tech_words):
    plt.scatter(result[i, 0], result[i, 1])
    plt.text(result[i, 0], result[i, 1], word)

plt.title("Domain-Specific Embeddings Visualization")
plt.show()

# Generate similar words
for word in ["computer", "algorithm", "data"]:
    print(f"\nSimilar words for '{word}':")
    print(model.most_similar(word, topn=5))