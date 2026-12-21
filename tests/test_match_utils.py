import importlib.util

import numpy as np
import pytest

from src import match_utils
from src.match_utils import (
    build_faiss_index,
    match_all,
    match_all_numpy,
    search_faiss_index,
    validate_embeddings,
)

FAISS_AVAILABLE = importlib.util.find_spec("faiss") is not None
requires_faiss = pytest.mark.skipif(
    not FAISS_AVAILABLE, reason="faiss is not installed"
)


@pytest.fixture
def sample_embeddings():
    rng = np.random.default_rng(42)
    return rng.standard_normal((10, 128)).astype(np.float32)


@requires_faiss
def test_build_faiss_index_returns_index_with_correct_size(sample_embeddings):
    index = build_faiss_index(sample_embeddings)
    assert index.ntotal == sample_embeddings.shape[0]


@requires_faiss
def test_search_faiss_index_returns_shapes(sample_embeddings):
    index = build_faiss_index(sample_embeddings)
    scores, indices = search_faiss_index(index, sample_embeddings, num_neighbors=5)
    assert scores.shape == (10, 5)
    assert indices.shape == (10, 5)


@requires_faiss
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


def test_validate_embeddings_accepts_2d(sample_embeddings):
    validated = validate_embeddings(sample_embeddings)
    assert validated.shape == sample_embeddings.shape


def test_validate_embeddings_rejects_1d():
    with pytest.raises(ValueError, match="2D"):
        validate_embeddings(np.zeros(10, dtype=np.float32))


def test_validate_embeddings_rejects_empty():
    with pytest.raises(ValueError, match="non-empty"):
        validate_embeddings(np.zeros((0, 128), dtype=np.float32))
    with pytest.raises(ValueError, match="non-empty"):
        validate_embeddings(np.zeros((10, 0), dtype=np.float32))


def test_match_all_rejects_invalid_num_neighbors(sample_embeddings):
    with pytest.raises(ValueError, match="num_neighbors"):
        match_all(sample_embeddings, num_neighbors=0)


def test_match_all_numpy_returns_shapes(sample_embeddings):
    scores, indices = match_all_numpy(sample_embeddings, num_neighbors=5)
    assert scores.shape == (10, 5)
    assert indices.shape == (10, 5)


def test_match_all_numpy_self_is_top_match(sample_embeddings):
    scores, indices = match_all_numpy(sample_embeddings, num_neighbors=3)
    for i in range(sample_embeddings.shape[0]):
        assert indices[i, 0] == i
        assert scores[i, 0] == pytest.approx(1.0, abs=1e-5)


def test_match_all_numpy_pads_when_num_neighbors_exceeds_samples():
    rng = np.random.default_rng(0)
    embeddings = rng.standard_normal((3, 8)).astype(np.float32)
    scores, indices = match_all_numpy(embeddings, num_neighbors=5)
    assert scores.shape == (3, 5)
    assert indices.shape == (3, 5)
    assert np.all(np.isinf(scores[:, 3:]))
    assert np.all(indices[:, 3:] == -1)


def test_match_all_numpy_zero_vectors():
    embeddings = np.zeros((4, 8), dtype=np.float32)
    scores, indices = match_all_numpy(embeddings, num_neighbors=2)
    assert np.all(scores == 0.0)


def test_match_all_falls_back_to_numpy(sample_embeddings, monkeypatch):
    monkeypatch.setattr(match_utils, "faiss", None)
    scores, indices = match_all(sample_embeddings, num_neighbors=4)
    expected_scores, expected_indices = match_all_numpy(sample_embeddings, 4)
    assert np.allclose(scores, expected_scores, atol=1e-5)
    assert np.array_equal(indices, expected_indices)


@requires_faiss
def test_numpy_fallback_matches_faiss(sample_embeddings):
    faiss_scores, faiss_indices = match_all(sample_embeddings, num_neighbors=4)
    numpy_scores, numpy_indices = match_all_numpy(sample_embeddings, 4)
    assert np.allclose(faiss_scores, numpy_scores, atol=1e-5)
    assert np.array_equal(faiss_indices, numpy_indices)
