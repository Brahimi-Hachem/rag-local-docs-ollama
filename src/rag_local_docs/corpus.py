"""Corpus definition (pinned) and markdown cleaning.

Source: Kubernetes documentation (kubernetes/website), CC BY 4.0, pinned to one commit so the
corpus and the chunk ids in the golden set are reproducible.
"""

import re
from dataclasses import dataclass
from pathlib import Path

REPO = "kubernetes/website"
COMMIT = "77717ad9f9e1d4913b428169abb3d8accf725e30"
BASE = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/content/en/docs/concepts/"

# Paths relative to content/en/docs/concepts/, without ".md".
DOC_PATHS = [
    "workloads/pods/_index",
    "workloads/pods/pod-lifecycle",
    "workloads/pods/init-containers",
    "workloads/pods/disruptions",
    "workloads/pods/ephemeral-containers",
    "workloads/controllers/replicaset",
    "workloads/controllers/statefulset",
    "workloads/controllers/daemonset",
    "workloads/controllers/cron-jobs",
    "workloads/controllers/ttlafterfinished",
    "workloads/autoscaling/horizontal-pod-autoscale",
    "services-networking/service",
    "services-networking/ingress",
    "services-networking/network-policies",
    "services-networking/dns-pod-service",
    "services-networking/endpoint-slices",
    "storage/persistent-volumes",
    "storage/storage-classes",
    "storage/volume-snapshots",
    "storage/ephemeral-volumes",
    "configuration/configmap",
    "configuration/secret",
    "scheduling-eviction/taint-and-toleration",
    "scheduling-eviction/pod-priority-preemption",
    "security/service-accounts",
    "security/secrets-good-practices",
    "overview/working-with-objects/labels",
    "overview/working-with-objects/namespaces",
    "overview/working-with-objects/finalizers",
    "overview/working-with-objects/owners-dependents",
    "containers/container-lifecycle-hooks",
    "policy/limit-range",
    "architecture/nodes",
    "architecture/controller",
]


def slug_for(path: str) -> str:
    """Short unique id for a doc: last path part, or the parent for _index pages."""
    parts = path.split("/")
    return parts[-2] if parts[-1] == "_index" else parts[-1]


def url_for(path: str) -> str:
    return f"{BASE}{path}.md"


def page_url(path: str) -> str:
    """Human-facing page on kubernetes.io."""
    clean = path.removesuffix("/_index")
    return f"https://kubernetes.io/docs/concepts/{clean}/"


@dataclass(frozen=True)
class Doc:
    slug: str
    path: str
    title: str
    text: str


_FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)
_TITLE = re.compile(r"^title:\s*(.+)$", re.MULTILINE)
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_GLOSSARY = re.compile(r"\{\{[<%]\s*glossary_tooltip(.*?)[>%]\}\}", re.DOTALL)
_ATTR = re.compile(r'(text|term_id)="([^"]+)"')
_FEATURE = re.compile(
    r'\{\{[<%]\s*feature-state[^>%]*?for_k8s_version="([^"]+)"[^>%]*?state="([^"]+)"[^>%]*[>%]\}\}'
)
_SHORTCODE = re.compile(r"\{\{[<%].*?[>%]\}\}", re.DOTALL)
_LINK = re.compile(r"(?<!!)\[([^\]]+)\]\([^)]*\)")
_BLANKS = re.compile(r"\n{3,}")


def _glossary_term(m: re.Match) -> str:
    attrs = dict(_ATTR.findall(m.group(1)))
    return attrs.get("text") or attrs.get("term_id", "").replace("-", " ")


def clean_markdown(raw: str) -> tuple[str, str]:
    """Return (title, body) with front matter, Hugo shortcodes and HTML comments removed."""
    title = ""
    m = _FRONT.match(raw)
    if m:
        t = _TITLE.search(m.group(1))
        title = t.group(1).strip().strip("\"'") if t else ""
        raw = raw[m.end() :]
    text = _COMMENT.sub("", raw)
    text = _GLOSSARY.sub(_glossary_term, text)
    text = _FEATURE.sub(r"[Feature state: \2, since Kubernetes \1]", text)
    text = _SHORTCODE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _BLANKS.sub("\n\n", text).strip() + "\n"
    return title, text


def load_docs(raw_dir: Path) -> list[Doc]:
    docs = []
    for path in DOC_PATHS:
        f = raw_dir / f"{slug_for(path)}.md"
        if not f.exists():
            raise FileNotFoundError(f"{f} missing; run scripts/download_corpus.py")
        title, body = clean_markdown(f.read_text(encoding="utf-8"))
        docs.append(Doc(slug_for(path), path, title or slug_for(path), body))
    return docs
