"""Command-line interface:  ``jobhunter --help``"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Optional

import typer
from rich.table import Table

from .config import TEMPLATES, Settings, load_settings
from .utils import console

app = typer.Typer(add_completion=False, help="MultiRAG Job Hunter - a multi-agent RAG system for job hunting.")
kb_app = typer.Typer(help="Inspect, share and query the knowledge base.")
app.add_typer(kb_app, name="kb")

ConfigOpt = typer.Option(None, "--config", "-c", help="settings.yaml (default: ./config/settings.yaml)")


def _settings(config: Optional[Path], mock: bool = False, **hyper) -> Settings:
    s = load_settings(config)
    for k, v in hyper.items():
        if v is not None:
            if k == "search_provider":
                s.search.provider = v
            else:
                setattr(s.hyper, k, v)
    return s.use_mock() if mock else s


def _kb_bundle(s: Settings):
    from .llm.client import LLMRouter
    from .rag.embeddings import make_embedder
    from .rag.retriever import Retriever
    from .rag.store import KnowledgeBase

    kb = KnowledgeBase(s.data_dir / "jobhunter.db")
    retriever = Retriever(kb, make_embedder(s.rag), s.rag)
    return kb, retriever, LLMRouter(s, kb, "kb")


# ----------------------------------------------------------------------------- init
@app.command()
def init(force: bool = typer.Option(False, help="overwrite existing files")):
    """Create config/settings.yaml, .env and my_profile/ (templates to edit) in the current folder."""
    targets = {
        TEMPLATES / "settings.yaml": Path("config/settings.yaml"),
        TEMPLATES / "env.example": Path(".env"),
        TEMPLATES / "master_profile.md": Path("my_profile/master_profile.md"),
        TEMPLATES / "conditions.yaml": Path("my_profile/conditions.yaml"),
    }
    for src, dst in targets.items():
        if dst.exists() and not force:
            console.print(f"[yellow]exists, kept:[/] {dst}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst)
        console.print(f"[green]created:[/] {dst}")
    console.print("\nNext: put your API keys in [bold].env[/], describe yourself in "
                  "[bold]my_profile/master_profile.md[/], then run [bold]jobhunter doctor[/].")


# ----------------------------------------------------------------------------- run
@app.command()
def run(
    profile: Path = typer.Option(Path("my_profile/master_profile.md"), "--profile", "-p"),
    conditions: Path = typer.Option(Path("my_profile/conditions.yaml"), "--conditions"),
    config: Optional[Path] = ConfigOpt,
    resume: Optional[str] = typer.Option(None, help="run id to resume (see `jobhunter runs`)"),
    search_depth: Optional[int] = typer.Option(None, help="searcher<->analyser loops"),
    supervision_depth: Optional[int] = typer.Option(None, help="orchestrator review cycles"),
    adversarial_depth: Optional[int] = typer.Option(None, help="adapter<->evaluator rounds"),
    investigation_depth: Optional[int] = typer.Option(None),
    queries_per_round: Optional[int] = typer.Option(None),
    max_companies: Optional[int] = typer.Option(None),
    max_applications: Optional[int] = typer.Option(None),
    search_provider: Optional[str] = typer.Option(None, help="duckduckgo|gemini|tavily|brave|serper|searxng|mock"),
    mock: bool = typer.Option(False, help="offline: fake LLM + fake web"),
    skip: list[str] = typer.Option([], "--skip", help="stage to skip: discovery | investigation | applications "
                                                     "(repeatable; on --resume it cuts that phase short)"),
    only_offers: bool = typer.Option(False, help="find and rank offers only (= --skip investigation --skip "
                                                 "applications)"),
    offer_url: list[str] = typer.Option([], "--offer-url", help="FOCUS MODE: an offer link (repeatable)"),
    offer_file: list[Path] = typer.Option([], "--offer-file", help="FOCUS MODE: a text file with one pasted offer"),
    company: list[str] = typer.Option([], "--company", help="FOCUS MODE: a company to investigate (repeatable)"),
    offer_key: list[str] = typer.Option([], "--offer-key", help="FOCUS MODE: an offer already in the knowledge "
                                                               "base (see `jobhunter kb offers`)"),
):
    """Run the full pipeline (or resume an interrupted run).

    Focus mode: give --offer-url / --offer-file / --company / --offer-key to work ONLY on those
    instead of exploring the web for new offers."""
    from .models import FocusTargets
    from .pipeline.runner import Pipeline

    stages = set(skip) | ({"investigation", "applications"} if only_offers else set())
    targets = FocusTargets(offer_urls=offer_url, companies=company, offer_keys=offer_key,
                           offer_texts=[f.read_text(encoding="utf-8") for f in offer_file])

    s = _settings(config, mock, search_depth=search_depth, supervision_depth=supervision_depth,
                  adversarial_depth=adversarial_depth, investigation_depth=investigation_depth,
                  queries_per_round=queries_per_round, max_companies=max_companies,
                  max_applications=max_applications, search_provider=search_provider)
    if resume:
        from .rag.store import KnowledgeBase

        kb = KnowledgeBase(s.data_dir / "jobhunter.db")
        row = kb.query("SELECT profile_path, conditions_path FROM runs WHERE id=?", (resume,))
        if not row:
            raise typer.BadParameter(f"unknown run {resume}")
        profile, conditions = Path(row[0]["profile_path"]), Path(row[0]["conditions_path"])
    for f in (profile, conditions):
        if not f.exists():
            raise typer.BadParameter(f"{f} not found (run `jobhunter init` first)")
    out = Pipeline(s, profile, conditions, run_id=resume, skip=stages,
                   targets=None if targets.empty else targets).run()
    console.print(f"\n[bold green]Report:[/] {out / 'SUMMARY.md'}")


@app.command()
def demo(keep: bool = typer.Option(False, help="keep the demo database (in ./demo_data)")):
    """Run everything OFFLINE with a fake LLM and a fake web, to check your installation."""
    from .pipeline.runner import Pipeline

    s = load_settings().use_mock()
    s.paths.data_dir, s.paths.output_dir = "demo_data", "demo_output"
    if not keep and Path("demo_data").exists():
        shutil.rmtree("demo_data")
    out = Pipeline(s, TEMPLATES / "master_profile.md", TEMPLATES / "conditions.yaml").run()
    console.print(f"\n[bold green]Demo report:[/] {out / 'SUMMARY.md'}")


@app.command()
def runs(config: Optional[Path] = ConfigOpt):
    """List previous runs."""
    from .rag.store import KnowledgeBase

    s = load_settings(config)
    kb = KnowledgeBase(s.data_dir / "jobhunter.db")
    t = Table("run id", "started", "status", "steps done")
    for r in kb.query("SELECT id, created_at, status FROM runs ORDER BY created_at DESC LIMIT 30"):
        n = kb.query("SELECT COUNT(*) AS n FROM checkpoints WHERE run_id=? AND status='done'", (r["id"],))[0]["n"]
        t.add_row(r["id"], time.strftime("%Y-%m-%d %H:%M", time.localtime(r["created_at"])), r["status"], str(n))
    console.print(t)


# ----------------------------------------------------------------------------- doctor
@app.command()
def doctor(config: Optional[Path] = ConfigOpt, ping: bool = typer.Option(False, help="send a tiny request to each role's first model")):
    """Check configuration, API keys, search, embeddings and Ollama."""
    import httpx

    s = load_settings(config)
    t = Table("role", "fallback chain", "usable now")
    for role, chain in s.llm.roles.items():
        usable = [c for c in chain if (p := s.llm.providers.get(c.split(":")[0])) and p.resolved_keys()]
        t.add_row(role, "\n".join(chain), "\n".join(usable) or "[red]none: add a key in .env[/]")
    console.print(t)
    try:
        r = httpx.get(s.llm.providers["ollama"].base_url.removesuffix("/v1") + "/api/tags", timeout=3)
        models = [m["name"] for m in r.json().get("models", [])]
        console.print(f"[green]Ollama reachable[/], models: {', '.join(models) or 'none pulled'}")
    except Exception:
        console.print("[dim]Ollama not running (optional)[/]")
    try:
        from .rag.embeddings import make_embedder

        e = make_embedder(s.rag)
        console.print(f"[green]Embedder OK[/]: {s.rag.embedder} (dim {e.dim})")
    except Exception as ex:
        console.print(f"[red]Embedder failed[/]: {ex}. Tip: set rag.embedder: hashing to test without it.")
    try:
        from .search.providers import make_search

        res = make_search(s.search).provider.search("stage PFE data science Casablanca", 3)
        console.print(f"[green]Search OK[/] ({s.search.provider}): {len(res)} results")
    except Exception as ex:
        console.print(f"[red]Search failed[/] ({s.search.provider}): {ex}")
    if ping:
        from .llm.client import LLMRouter

        llm = LLMRouter(s)
        for role in s.llm.roles:
            try:
                t0 = time.time()
                ans = llm.chat(role, [{"role": "user", "content": "Reply with the word OK."}], max_tokens=20,
                               use_cache=False)
                console.print(f"[green]{role}[/]: {ans.strip()[:40]!r} in {time.time() - t0:.1f}s")
            except Exception as ex:
                console.print(f"[red]{role}[/]: {ex}")


# ----------------------------------------------------------------------------- chat
@app.command()
def chat(config: Optional[Path] = ConfigOpt, mock: bool = False,
         focus: list[str] = typer.Option([], "--focus", help="company or offer to focus on (repeatable)")):
    """Talk with the ASSISTANT agent about everything already found (offers, companies, applications)."""
    from .agents import AgentContext, Assistant
    from .utils import Tracer

    s = _settings(config, mock)
    kb, retriever, llm = _kb_bundle(s)
    bot = Assistant(AgentContext(s, llm, kb, retriever, Tracer(None)))
    convo = None
    console.print("[bold]Assistant[/] — ask about your offers, companies, applications. Empty line to quit.")
    while True:
        try:
            msg = console.input("[bold cyan]you>[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not msg:
            break
        r = bot.chat(msg, convo, focus)
        convo = r["conversation"]
        console.print(r["answer"])
        for src in r["sources"][:6]:
            console.print(f"  [dim]- {src}[/]")
        if r["suggestions"]:
            console.print("[dim]Try: " + " | ".join(r["suggestions"]) + "[/]")


# ----------------------------------------------------------------------------- gui
@app.command()
def gui(
    workdir: Path = typer.Option(Path("."), "--workdir", "-w", help="folder with .env, config/, my_profile/"),
    host: str = typer.Option("127.0.0.1", help="0.0.0.0 to open it from another device on your network"),
    port: int = typer.Option(8080),
    no_browser: bool = typer.Option(False, "--no-browser", help="do not open a browser tab"),
    native: bool = typer.Option(False, help="open in a desktop window (needs: pip install pywebview)"),
):
    """Open the graphical interface (settings, live dashboard, results) in your browser."""
    try:
        from .gui.app import main
    except ImportError as e:
        raise typer.BadParameter(f"GUI dependencies missing ({e}). Run: pip install -e .") from e
    main(str(workdir), host=host, port=port, show=not no_browser, native=native)


# ----------------------------------------------------------------------------- bench
@app.command("bench-local")
def bench_local(model: str = typer.Option("qwen3:4b", help="an Ollama model you pulled"),
                prompt_tokens: int = typer.Option(1500, help="approximate prompt size")):
    """Measure how fast a local Ollama model runs on THIS laptop and extrapolate a full run."""
    import httpx

    text = ("The candidate built a sentiment analysis model for Moroccan reviews using transformers. " *
            (prompt_tokens // 14))
    console.print(f"Benchmarking {model} with ~{prompt_tokens} prompt tokens (first call also loads the model)...")
    r = httpx.post("http://localhost:11434/api/generate", timeout=1800, json={
        "model": model, "prompt": text + "\nSummarise the text above in 5 bullet points.", "stream": False,
        "options": {"num_predict": 200, "temperature": 0}})
    r.raise_for_status()
    d = r.json()
    pp = d.get("prompt_eval_count", 0) / max(1e-9, d.get("prompt_eval_duration", 1) / 1e9)
    tg = d.get("eval_count", 0) / max(1e-9, d.get("eval_duration", 1) / 1e9)
    console.print(f"prompt processing: [bold]{pp:.1f} tok/s[/], generation: [bold]{tg:.1f} tok/s[/]")
    # a default run makes ~90 LLM calls averaging ~3000 prompt + ~700 output tokens (see usage.json of a run)
    calls, p_tok, c_tok = 90, 3000, 700
    secs = calls * (p_tok / max(pp, 0.1) + c_tok / max(tg, 0.1))
    console.print(f"Estimated full run with default hyper-parameters on this model: [bold]{secs / 3600:.1f} h[/] "
                  f"(vs a few minutes with a cloud API).")


# ----------------------------------------------------------------------------- kb
@kb_app.command("stats")
def kb_stats(config: Optional[Path] = ConfigOpt):
    """Counts of everything stored."""
    from .rag.store import KnowledgeBase

    s = load_settings(config)
    console.print_json(json.dumps(KnowledgeBase(s.data_dir / "jobhunter.db").stats()))


@kb_app.command("companies")
def kb_companies(config: Optional[Path] = ConfigOpt):
    """List known companies and their key judgements."""
    from .rag.store import KnowledgeBase

    s = load_settings(config)
    kb = KnowledgeBase(s.data_dir / "jobhunter.db")
    t = Table("company", "status", "sector", "pressure", "PFE→hire", "scam", "ethics", "facts")
    for r in kb.query("SELECT * FROM companies ORDER BY name"):
        d = json.loads(r["dossier"] or "{}")
        n = kb.query("SELECT COUNT(*) AS n FROM facts WHERE company_key=?", (r["key"],))[0]["n"]
        t.add_row(r["name"], r["status"], (d.get("sector") or "")[:30],
                  d.get("work_pressure", {}).get("level", ""), d.get("pfe_to_hire", {}).get("level", ""),
                  d.get("scam_risk", {}).get("level", ""), d.get("ethics", {}).get("status", ""), str(n))
    console.print(t)


@kb_app.command("offers")
def kb_offers(config: Optional[Path] = ConfigOpt, limit: int = 40, search: str = ""):
    """List offers stored in the knowledge base (their keys can be used with `run --offer-key`)."""
    from .rag.store import KnowledgeBase

    s = load_settings(config)
    kb = KnowledgeBase(s.data_dir / "jobhunter.db")
    t = Table("key", "company", "title", "location", "match")
    for r in kb.query("SELECT key, data, assessment FROM offers ORDER BY last_seen DESC"):
        d = json.loads(r["data"])
        if search and search.lower() not in (d.get("title", "") + d.get("company", "")).lower():
            continue
        a = json.loads(r["assessment"] or "{}")
        t.add_row(r["key"], d.get("company", ""), d.get("title", ""), d.get("location", ""),
                  str(a.get("match_score", "")))
        if t.row_count >= limit:
            break
    console.print(t)


@kb_app.command("ask")
def kb_ask(question: str, config: Optional[Path] = ConfigOpt, mock: bool = False):
    """Ask a question to everything the agents collected (RAG Q&A)."""
    from .kb_tools import ask_kb

    s = _settings(config, mock)
    kb, retriever, llm = _kb_bundle(s)
    ans = ask_kb(kb, retriever, llm, question)
    console.print(ans.answer)
    for src in ans.sources:
        console.print(f"  [dim]- {src}[/]")


@kb_app.command("export")
def kb_export(path: Path, config: Optional[Path] = ConfigOpt):
    """Export public knowledge (companies, facts, offers, pages) to share with trusted friends."""
    from .kb_tools import export_kb
    from .rag.store import KnowledgeBase

    s = load_settings(config)
    counts = export_kb(KnowledgeBase(s.data_dir / "jobhunter.db"), path)
    console.print(f"[green]exported[/] {counts} → {path}  (your profile, CVs and runs are NOT included)")


@kb_app.command("import")
def kb_import(path: Path, config: Optional[Path] = ConfigOpt):
    """Merge a knowledge pack exported by a friend."""
    from .kb_tools import import_kb

    s = load_settings(config)
    kb, retriever, _ = _kb_bundle(s)
    console.print(f"[green]imported[/] {import_kb(kb, retriever, path)}")


@kb_app.command("reindex")
def kb_reindex(config: Optional[Path] = ConfigOpt):
    """Re-embed all chunks (run this after changing rag.embedder or rag.embed_model)."""
    s = load_settings(config)
    _, retriever, _ = _kb_bundle(s)
    console.print(f"re-embedded {retriever.reindex_all()} chunks")


if __name__ == "__main__":
    app()
