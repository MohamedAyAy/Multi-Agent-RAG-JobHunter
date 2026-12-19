"""Load ``config/settings.yaml`` + ``.env`` into typed settings objects."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

try:  # optional: .env support
    from dotenv import find_dotenv, load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = find_dotenv = None


TEMPLATES = Path(__file__).parent / "templates"


class ProviderCfg(BaseModel):
    base_url: str = ""
    api_keys_env: str | None = None
    api_keys: list[str] = Field(default_factory=list)
    rpm: int = 0
    json_mode: bool = False
    timeout: float = 120.0
    rpd: int = 0                     # optional daily request cap you know of (dashboard shows what is left)
    simulated_latency: float = 0.0   # mock provider only: fake seconds per call (makes the GUI demo watchable)

    def resolved_keys(self) -> list[str]:
        keys = list(self.api_keys)
        if self.api_keys_env:
            raw = os.environ.get(self.api_keys_env, "")
            keys += [k.strip() for k in raw.split(",") if k.strip()]
        return keys


class LLMCfg(BaseModel):
    providers: dict[str, ProviderCfg] = Field(default_factory=dict)
    roles: dict[str, list[str]] = Field(default_factory=dict)
    temperature: float = 0.3
    max_output_tokens: int = 4096
    max_retries_per_target: int = 3
    max_wait_seconds: float = 120
    cache: bool = True


class SearchCfg(BaseModel):
    provider: str = "duckduckgo"
    region: str = "wt-wt"
    searxng_url: str = "http://localhost:8888"
    results_per_query: int = 6
    pages_per_query: int = 3
    cache_days: int = 7


class FetchCfg(BaseModel):
    timeout: float = 20
    max_chars_per_page: int = 12000
    respect_robots_txt: bool = True
    delay_per_domain: float = 1.5
    use_playwright: bool = False
    user_agent: str = "Mozilla/5.0 MultiRAGJobHunter/1.0"


class RAGCfg(BaseModel):
    embedder: str = "fastembed"
    embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    ollama_embed_model: str = "nomic-embed-text"
    chunk_words: int = 220
    chunk_overlap: int = 40
    top_k: int = 6
    context_budget_tokens: int = 3500


class HyperCfg(BaseModel):
    search_depth: int = 2
    queries_per_round: int = 3
    supervision_depth: int = 2
    investigation_depth: int = 1
    adversarial_depth: int = 2
    target_score: int = 80
    max_offers_assessed: int = 25
    max_companies: int = 4
    max_applications: int = 4
    personas: list[str] = Field(default_factory=lambda: ["HR recruiter", "Tech Lead", "Hiring Manager"])
    skip_non_compliant: bool = True


class PathsCfg(BaseModel):
    data_dir: str = "data"
    output_dir: str = "output"


class Settings(BaseModel):
    llm: LLMCfg = Field(default_factory=LLMCfg)
    search: SearchCfg = Field(default_factory=SearchCfg)
    fetch: FetchCfg = Field(default_factory=FetchCfg)
    rag: RAGCfg = Field(default_factory=RAGCfg)
    hyper: HyperCfg = Field(default_factory=HyperCfg)
    paths: PathsCfg = Field(default_factory=PathsCfg)

    @property
    def data_dir(self) -> Path:
        p = Path(self.paths.data_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def output_dir(self) -> Path:
        p = Path(self.paths.output_dir)
        p.mkdir(parents=True, exist_ok=True)
        return p

    def use_mock(self) -> "Settings":
        """Return a copy wired to the offline mock LLM, mock search and hashing embedder."""
        s = self.model_copy(deep=True)
        s.llm.providers.setdefault("mock", ProviderCfg(api_keys=["mock"]))
        s.llm.roles = {r: ["mock:mock-model"] for r in
                       ("orchestrator", "searcher", "analyser", "adapter", "evaluator")}
        s.search.provider = "mock"
        s.fetch.delay_per_domain = 0
        s.rag.embedder = "hashing"
        return s


def _deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def load_settings(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> Settings:
    if load_dotenv:
        load_dotenv(find_dotenv(usecwd=True), override=False)  # the .env of the current folder
    data: dict[str, Any] = {}
    candidates = [Path(path)] if path else [Path("config/settings.yaml"), Path("settings.yaml"),
                                            TEMPLATES / "settings.yaml"]
    for c in candidates:
        if c.exists():
            data = yaml.safe_load(c.read_text(encoding="utf-8")) or {}
            break
    if overrides:
        _deep_update(data, overrides)
    return Settings.model_validate(data)
