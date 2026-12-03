from rag_local_docs.chunking import chunk_corpus, chunk_doc
from rag_local_docs.corpus import DOC_PATHS, Doc, clean_markdown, slug_for


def test_clean_markdown_strips_front_matter_shortcodes_comments():
    raw = (
        "---\ntitle: Pods\nweight: 1\n---\n\n<!-- overview -->\n"
        "{{< note >}}\nKeep this.\n{{< /note >}}\n"
        'Runs on a {{< glossary_tooltip text="node" term_id="node" >}} or a '
        '{{< glossary_tooltip term_id="cluster-ip" >}}. See [the docs](/docs/x/).\n'
        '{{< feature-state for_k8s_version="v1.21" state="stable" >}}\n'
    )
    title, body = clean_markdown(raw)
    assert title == "Pods"
    assert "{{" not in body and "<!--" not in body and "---" not in body
    assert "Keep this." in body
    assert "on a node or a cluster ip." in body
    assert "the docs" in body and "(/docs/x/)" not in body
    assert "Feature state: stable, since Kubernetes v1.21" in body


def test_corpus_size_and_unique_slugs():
    slugs = [slug_for(p) for p in DOC_PATHS]
    assert 20 <= len(slugs) <= 50
    assert len(set(slugs)) == len(slugs)
    assert slug_for("workloads/pods/_index") == "pods"


def test_chunk_ids_unique_and_stable(docs):
    a = [c.id for c in chunk_corpus(docs, 200, 50)]
    b = [c.id for c in chunk_corpus(docs, 200, 50)]
    assert a == b and len(set(a)) == len(a)
    assert a[0] == "pods#001"


def test_chunks_respect_max_size_and_keep_headings():
    text = "## A\n\n" + "\n\n".join(f"Paragraph {i} " + "word " * 30 for i in range(10))
    cs = chunk_doc(Doc("d", "d", "D", text), max_chars=400, min_chars=100)
    assert len(cs) > 3
    assert all(len(c.text) <= 400 for c in cs)
    assert all(c.heading == "A" for c in cs)
    assert "D > A" in cs[0].context_text


def test_code_fence_not_split_across_headings():
    text = "## A\n\nintro text\n\n```\n# not a heading\nx = 1\n```\n"
    cs = chunk_doc(Doc("d", "d", "D", text), max_chars=500, min_chars=10)
    assert len(cs) == 1 and "# not a heading" in cs[0].text


def test_long_code_block_is_split():
    code = "```\n" + "\n".join(f"line {i}" for i in range(200)) + "\n```"
    cs = chunk_doc(Doc("d", "d", "D", "## A\n\n" + code), max_chars=300, min_chars=10)
    assert len(cs) > 3 and all(len(c.text) <= 300 + 20 for c in cs)
