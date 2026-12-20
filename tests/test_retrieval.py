"""
Unit tests for law_retrieval: Article lookup, reciprocal rank fusion, hybrid search
and the BM25 fallback. These run offline: a small hashing embedder stands in for the
real embedding model, so they test the plumbing, not search quality (run_evals.py
measures quality).

    pytest tests/
"""

import hashlib
import re

import numpy as np
import pytest
from chromadb import EmbeddingFunction

import law_retrieval as L


class HashingEmbedder(EmbeddingFunction):
    """Bag-of-words vectors via hashing. Deterministic, no download."""

    def __init__(self):
        pass

    def __call__(self, input):
        out = []
        for text in input:
            v = np.zeros(256, dtype=np.float32)
            for w in re.findall(r"[a-z]+", text.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
            norm = np.linalg.norm(v)
            out.append(v / norm if norm else v)
        return out

    @staticmethod
    def name():
        return "test-hashing"

    def get_config(self):
        return {}

    @staticmethod
    def build_from_config(config):
        return HashingEmbedder()


@pytest.fixture(scope="module")
def chunks():
    return L.load_chunks()[0]


@pytest.fixture
def fake_embeddings():
    L.set_embedding_function(HashingEmbedder())
    L._semantic_failed = None
    yield
    L.set_embedding_function(None)
    L._semantic_failed = None


def test_rrf_rewards_items_in_both_lists():
    fused = L.reciprocal_rank_fusion([[1, 2, 3], [3, 4, 1]])
    assert fused[:2] == [1, 3]          # in both lists
    assert set(fused) == {1, 2, 3, 4}


def test_rrf_single_list_keeps_order():
    assert L.reciprocal_rank_fusion([[5, 2, 9]]) == [5, 2, 9]


def test_article_lookup_ignores_cross_references(chunks):
    result = L.get_article_by_number("51", chunks)[0]
    assert re.match(r"\s*Article\s*\(51\)", result)


@pytest.mark.parametrize("mode", ["semantic", "hybrid", "bm25"])
def test_each_mode_returns_n_relevant_sections(chunks, fake_embeddings, mode):
    results = L.search_by_topic("end of service gratuity", chunks, n=5, mode=mode)
    assert len(results) == 5
    assert any("gratuity" in r.lower() for r in results)


def test_default_mode_is_semantic(fake_embeddings):
    assert L.SEARCH_MODE == "semantic"
    assert L.search_mode() == "semantic"


def test_falls_back_to_bm25_when_embeddings_fail(chunks, monkeypatch):
    L._semantic_failed = None

    def broken(*args, **kwargs):
        raise RuntimeError("model download blocked")

    monkeypatch.setattr(L, "semantic_search", broken)
    results = L.search_by_topic("end of service gratuity", chunks, n=3)  # default: semantic
    assert results == [chunks[i] for i in L.bm25_search("end of service gratuity", chunks, 3)]
    assert L.search_mode() == "bm25"
    L._semantic_failed = None
