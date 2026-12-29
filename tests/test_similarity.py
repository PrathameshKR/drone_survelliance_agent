import numpy as np

def cosine_scores(image_embedding, text_embeddings):
    image_embedding = image_embedding / np.linalg.norm(image_embedding)
    text_embeddings = text_embeddings / np.linalg.norm(text_embeddings, axis=1, keepdims=True)
    return text_embeddings @ image_embedding

def test_cosine_similarity_prefers_matching_text():
    image = np.array([1.0, 0.0])
    texts = np.array([[0.9, 0.1], [0.0, 1.0]])
    scores = cosine_scores(image, texts)
    assert int(np.argmax(scores)) == 0
