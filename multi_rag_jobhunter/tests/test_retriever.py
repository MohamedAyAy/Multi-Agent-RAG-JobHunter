from jobhunter.config import RAGCfg
from jobhunter.rag.embeddings import HashingEmbedder
from jobhunter.rag.retriever import Retriever, chunk_markdown_sections, chunk_text
from jobhunter.rag.store import KnowledgeBase


def make(tmp_path):
    kb = KnowledgeBase(tmp_path / "kb.db")
    return kb, Retriever(kb, HashingEmbedder(), RAGCfg(chunk_words=60, chunk_overlap=10))


def test_chunking():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(6))
    chunks = chunk_text(text, words=100, overlap=10)
    assert 2 <= len(chunks) <= 4
    md = "# Me\n## Projects\n### Darija NLP\nFine-tuned BERT.\n### Vision\nYOLO model."
    secs = chunk_markdown_sections(md)
    assert secs[0].startswith("[Me > Projects > Darija NLP]") and "YOLO" in secs[1]


def test_hybrid_search_and_filters(tmp_path):
    kb, r = make(tmp_path)
    r.index_document("u1", "nlp", "We fine-tuned a Darija BERT sentiment analysis model on customer reviews.",
                     kind="profile")
    r.index_document("u2", "cv", "A YOLOv8 computer vision model detects defects on circuit boards images.",
                     kind="profile")
    r.index_document("u3", "web", "Atlas Data Solutions hires PFE interns in sentiment analysis.", kind="web",
                     company_key="atlas")
    hits = r.search("sentiment analysis BERT", k=2, kinds=["profile"])
    assert hits[0].url == "u1" and all(h.kind == "profile" for h in hits)
    hits = r.search("interns", kinds=["web"], company_key="atlas")
    assert [h.url for h in hits] == ["u3"]


def test_reindex_is_idempotent_and_dedup(tmp_path):
    kb, r = make(tmp_path)
    r.index_document("u1", "t", "same content about python and sql " * 3)
    r.index_document("u1", "t", "same content about python and sql " * 3)  # unchanged: no new chunks
    assert kb.stats()["chunks"] == 1
    r.index_document("u1", "t", "different content about docker " * 3)
    assert kb.stats()["chunks"] == 1 and "docker" in kb.query("SELECT text FROM chunks")[0]["text"]


def test_html_extraction_and_blocked_pages():
    from jobhunter.config import FetchCfg
    from jobhunter.search.fetch import Fetcher

    html = ("<html><head><title>Stage PFE Data</title></head><body><nav>Menu Home Login</nav>"
            "<article><h1>Stage PFE Data Scientist</h1>" + "<p>Nous recherchons un stagiaire PFE en data science "
            "pour construire des modèles NLP en Python. Envoyez votre CV à rh@example.ma.</p>" * 5 +
            "</article><footer>© 2026</footer></body></html>")
    text, title = Fetcher.html_to_text(html)
    assert title == "Stage PFE Data" and "stagiaire PFE" in text
    f = Fetcher(FetchCfg(), page_store={"mock://a": "hello"})
    assert f.fetch("mock://a").text == "hello"
    assert f.fetch("https://example.com/file.pdf").status == "skipped"
