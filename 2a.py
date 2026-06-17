# pip install gensim scikit-learn matplotlib

import gensim.downloader as api
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

# Load model
model = api.load("word2vec-google-news-300")

# Words
words = ["king", "queen", "man", "woman", "prince",
         "princess", "royal", "throne"]

# Get vectors
vectors = np.array([model[w] for w in words])

# PCA Visualization
pca = PCA(n_components=2)
pca_result = pca.fit_transform(vectors)

plt.figure(figsize=(7, 5))
for i, word in enumerate(words):
    plt.scatter(pca_result[i, 0], pca_result[i, 1])
    plt.text(pca_result[i, 0], pca_result[i, 1], word)

plt.title("PCA Visualization")
plt.show()

# t-SNE Visualization
tsne = TSNE(n_components=2, perplexity=3, random_state=42)
tsne_result = tsne.fit_transform(vectors)

plt.figure(figsize=(7, 5))
for i, word in enumerate(words):
    plt.scatter(tsne_result[i, 0], tsne_result[i, 1])
    plt.text(tsne_result[i, 0], tsne_result[i, 1], word)

plt.title("t-SNE Visualization")
plt.show()