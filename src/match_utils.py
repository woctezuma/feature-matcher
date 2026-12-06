import numpy as np
import faiss


def build_faiss_index(embeddings):
    """Build a FAISS index for exact inner-product (cosine similarity) search.

    Args:
        embeddings: A 2D NumPy array of shape (n_samples, n_features) containing
            the feature vectors to index.

    Returns:
        A faiss.IndexFlatIP index with the normalized embeddings added.
    """
    xb = embeddings.astype('float32')

    # Cosine similarity is a dot product on normalized vectors.
    # Embeddings are normalized because faiss uses METRIC_INNER_PRODUCT. See:
    # https://github.com/facebookresearch/faiss/wiki/MetricType-and-distances
    faiss.normalize_L2(xb)

    # Exact Search for Inner Product. See:
    # https://github.com/facebookresearch/faiss/wiki/Faiss-indexes
    index = faiss.IndexFlatIP(xb.shape[1])
    index.add(xb)

    return index


def search_faiss_index(
    index,
    query_vectors,
    num_neighbors=10,
):
    """Search a FAISS index for the nearest neighbors of each query vector.

    Args:
        index: A FAISS index built with build_faiss_index().
        query_vectors: A 1D or 2D NumPy array of query vectors.
        num_neighbors: Number of nearest neighbors to retrieve per query.

    Returns:
        A tuple (scores, indices) where scores has shape (n_queries, num_neighbors)
        and indices has the same shape, containing the matched database indices.
    """
    # If there is only one query vector, then add the batch dimension.
    if len(query_vectors.shape) == 1:
        query_vectors = query_vectors[None, :]

    xq = query_vectors.astype('float32')

    # Cosine similarity is a dot product on normalized vectors.
    faiss.normalize_L2(xq)

    return index.search(xq, num_neighbors)


def match_all(embeddings, num_neighbors=10, exclude_self=False, threshold=None):
    """Match each embedding against all embeddings using cosine similarity.

    Args:
        embeddings: A 2D NumPy array of shape (n_samples, n_features).
        num_neighbors: Number of nearest neighbors to retrieve per sample.
        exclude_self: If True, remove the self-match (each vector's match with
            itself) from the results by shifting neighbors by one position.
        threshold: If set, only keep matches with a similarity score >= threshold.
            Scores below the threshold are replaced with -inf and indices with -1.

    Returns:
        A tuple (scores, indices), each of shape (n_samples, num_neighbors).
    """
    if exclude_self:
        num_neighbors += 1

    index = build_faiss_index(embeddings)
    scores, indices = search_faiss_index(index, embeddings, num_neighbors)

    if exclude_self:
        scores = scores[:, 1:]
        indices = indices[:, 1:]

    if threshold is not None:
        mask = scores < threshold
        scores = np.where(mask, -np.inf, scores).astype(np.float32)
        indices = np.where(mask, -1, indices).astype(np.int64)

    return scores, indices
