import numpy as np

try:
    import faiss
except ImportError:
    faiss = None


def validate_embeddings(embeddings):
    """Validate the embeddings array before matching.

    Args:
        embeddings: Array to validate.

    Returns:
        The embeddings as a 2D NumPy array of shape (n_samples, n_features).

    Raises:
        ValueError: If the embeddings are not a non-empty 2D array.
    """
    embeddings = np.asarray(embeddings)
    if embeddings.ndim != 2:
        raise ValueError(
            f"Expected a 2D array of shape (n_samples, n_features), "
            f"got shape {embeddings.shape}."
        )
    if embeddings.shape[0] == 0 or embeddings.shape[1] == 0:
        raise ValueError(
            f"Expected a non-empty 2D array, got shape {embeddings.shape}."
        )
    return embeddings


def _require_faiss():
    if faiss is None:
        raise ImportError(
            "faiss is required for this function. "
            "Install faiss-cpu, or use match_all() which falls back to NumPy."
        )


def build_faiss_index(embeddings):
    """Build a FAISS index for exact inner-product (cosine similarity) search.

    Args:
        embeddings: A 2D NumPy array of shape (n_samples, n_features) containing
            the feature vectors to index.

    Returns:
        A faiss.IndexFlatIP index with the normalized embeddings added.
    """
    _require_faiss()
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
    _require_faiss()
    # If there is only one query vector, then add the batch dimension.
    if len(query_vectors.shape) == 1:
        query_vectors = query_vectors[None, :]

    xq = query_vectors.astype('float32')

    # Cosine similarity is a dot product on normalized vectors.
    faiss.normalize_L2(xq)

    return index.search(xq, num_neighbors)


def match_all_numpy(embeddings, num_neighbors=10):
    """Match embeddings with a NumPy fallback instead of FAISS.

    Cosine similarities are computed as a dot product on L2-normalized
    vectors, mirroring build_faiss_index() and search_faiss_index().
    Zero vectors are left unnormalized, giving them zero similarity to
    every vector. When num_neighbors exceeds the number of samples, the
    results are padded with -inf scores and -1 indices, as FAISS does.

    Args:
        embeddings: A 2D NumPy array of shape (n_samples, n_features).
        num_neighbors: Number of nearest neighbors to retrieve per sample.

    Returns:
        A tuple (scores, indices), each of shape (n_samples, num_neighbors).
    """
    x = embeddings.astype('float32')
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x = x / np.where(norms == 0, 1, norms)
    similarities = x @ x.T

    n_samples = similarities.shape[0]
    k = min(num_neighbors, n_samples)
    indices = np.argsort(-similarities, axis=1, kind='stable')[:, :k]
    scores = np.take_along_axis(similarities, indices, axis=1)

    if num_neighbors > n_samples:
        pad_width = num_neighbors - n_samples
        scores = np.concatenate(
            [scores, np.full((n_samples, pad_width), -np.inf, dtype=scores.dtype)],
            axis=1,
        )
        indices = np.concatenate(
            [indices, np.full((n_samples, pad_width), -1, dtype=indices.dtype)],
            axis=1,
        )

    return scores, indices


def match_all(embeddings, num_neighbors=10, exclude_self=False, threshold=None):
    """Match each embedding against all embeddings using cosine similarity.

    Uses FAISS when available, otherwise falls back to a NumPy implementation.

    Args:
        embeddings: A 2D NumPy array of shape (n_samples, n_features).
        num_neighbors: Number of nearest neighbors to retrieve per sample.
        exclude_self: If True, remove the self-match (each vector's match with
            itself) from the results by shifting neighbors by one position.
        threshold: If set, only keep matches with a similarity score >= threshold.
            Scores below the threshold are replaced with -inf and indices with -1.

    Returns:
        A tuple (scores, indices), each of shape (n_samples, num_neighbors).

    Raises:
        ValueError: If the embeddings are invalid or num_neighbors < 1.
    """
    embeddings = validate_embeddings(embeddings)
    if num_neighbors < 1:
        raise ValueError(f"num_neighbors must be >= 1, got {num_neighbors}.")

    if exclude_self:
        num_neighbors += 1

    if faiss is not None:
        index = build_faiss_index(embeddings)
        scores, indices = search_faiss_index(index, embeddings, num_neighbors)
    else:
        scores, indices = match_all_numpy(embeddings, num_neighbors)

    if exclude_self:
        scores = scores[:, 1:]
        indices = indices[:, 1:]

    if threshold is not None:
        mask = scores < threshold
        scores = np.where(mask, -np.inf, scores).astype(np.float32)
        indices = np.where(mask, -1, indices).astype(np.int64)

    return scores, indices
