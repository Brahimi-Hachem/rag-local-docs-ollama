import hashlib
import re

import numpy as np
import pytest

from rag_local_docs.chunking import chunk_corpus
from rag_local_docs.corpus import Doc


class FakeOllama:
    """Offline stand-in: bag-of-words embeddings, canned chat replies. No network."""

    def __init__(self, sizes=None, judge_reply='{"unsupported_claims": [], "grounded": true}'):
        self.sizes = sizes or {"gen": 8.0, "judge": 20.0}
        self.judge_reply = judge_reply
        self.chat_calls: list[tuple[str, str]] = []

    def embed(self, model, texts, batch=16):
        out = []
        for t in texts:
            v = np.zeros(128)
            for w in re.findall(r"[a-z]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 128] += 1
            out.append(v.tolist())
        return out

    def chat(self, model, messages, **kw):
        self.chat_calls.append((model, messages[-1]["content"]))
        if model == "judge":
            return self.judge_reply
        ctx = messages[-1]["content"]
        if "Calico" in ctx.split("Question:")[1]:
            return "I cannot answer this from the provided documents."
        first_id = re.search(r"\[([a-z-]+#\d{3})\]", ctx)
        return f"Pods are the smallest unit. [{first_id.group(1)}]"

    def param_billions(self, model):
        return self.sizes.get(model)


DOCS = [
    Doc(
        "pods",
        "workloads/pods/_index",
        "Pods",
        "## Overview\n\nPods are the smallest deployable units of computing in Kubernetes. "
        "A Pod holds one or more containers sharing storage and network.\n\n"
        "## Lifecycle\n\nA Pod is ephemeral. When a node fails, its Pods are deleted after a "
        "timeout.\n",
    ),
    Doc(
        "service",
        "services-networking/service",
        "Service",
        "## Types\n\nA Service exposes a set of Pods as a network service. ClusterIP is the "
        "default type.\n\n```yaml\nkind: Service\n```\n",
    ),
    Doc(
        "secret",
        "configuration/secret",
        "Secrets",
        "## Secrets\n\nA Secret holds a small amount of sensitive data such as a password.\n",
    ),
]


@pytest.fixture
def docs():
    return DOCS


@pytest.fixture
def chunks(docs):
    return chunk_corpus(docs, max_chars=200, min_chars=50)


@pytest.fixture
def fake():
    return FakeOllama()
