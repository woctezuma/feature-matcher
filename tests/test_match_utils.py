import numpy as np
import pytest

from src.match_utils import build_faiss_index, search_faiss_index, match_all


@pytest.fixture
def sample_embeddings():
    rng = np.random.default_rng(42)
    return rng.standard_normal((10, 128)).astype(np.float32)


def test_build_faiss_index_returns_index_with_correct_size(sample_embeddings):
    index = build_faiss_index(sample_embeddings)
    assert index.ntotal == sample_embeddings.shape[0]


def test_search_faiss_index_returns_shapes(sample_embeddings):
    index = build_faiss_index(sample_embeddings)
    scores, indices = search_faiss_index(index, sample_embeddings, num_neighbors=5)
    assert scores.shape == (10, 5)
    assert indices.shape == (10, 5)


def test_search_faiss_index_single_query(sample_embeddings):
    index = build_faiss_index(sample_embeddings)
    query = sample_embeddings[0]
    scores, indices = search_faiss_index(index, query, num_neighbors=3)
    assert scores.shape == (1, 3)
    assert indices.shape == (1, 3)


def test_match_all_self_is_top_match(sample_embeddings):
    scores, indices = match_all(sample_embeddings, num_neighbors=3)
    for i in range(sample_embeddings.shape[0]):
        assert indices[i, 0] == i
        assert scores[i, 0] == pytest.approx(1.0, abs=1e-5)


def test_match_all_exclude_self(sample_embeddings):
    scores, indices = match_all(sample_embeddings, num_neighbors=3, exclude_self=True)
    for i in range(sample_embeddings.shape[0]):
        assert indices[i, 0] != i
    assert scores.shape == (10, 3)
    assert indices.shape == (10, 3)


def test_match_all_threshold(sample_embeddings):
    scores, indices = match_all(sample_embeddings, num_neighbors=5, threshold=0.99)
    mask = scores < 0.99
    assert np.all(scores[mask] == -np.inf)
    assert np.all(indices[mask] == -1)


def test_match_all_exclude_self_and_threshold(sample_embeddings):
    scores, indices = match_all(
        sample_embeddings, num_neighbors=4, exclude_self=True, threshold=0.5
    )
    for i in range(sample_embeddings.shape[0]):
        assert indices[i, 0] != i
    mask = scores < 0.5
    assert np.all(indices[mask] == -1)


def test_match_all_identical_vectors():
    embeddings = np.ones((5, 64), dtype=np.float32)
    scores, indices = match_all(embeddings, num_neighbors=2, exclude_self=True)
    assert np.allclose(scores, 1.0, atol=1e-5)
