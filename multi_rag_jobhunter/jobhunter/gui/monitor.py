"""Live state of the running pipeline, fed by the trace events (see ``utils.TRACE_HOOKS``).

The pipeline runs in a background thread and only *emits events*; this module turns them
into a snapshot that the dashboard reads every half second. It also samples CPU / RAM /
network with ``psutil`` and keeps the quota information each provider reports.
"""
from __future__ import annotations

import threading
import time
import traceback
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import psutil

from .. import utils

ROLES = ["orchestrator", "searcher", "analyser", "adapter", "evaluator"]
STAGE_OF_PHASE = {"profile": "discovery", "discovery": "discovery", "screening": "discovery",
                  "investigation": "investigation", "application": "applications"}
PHASES = [("profile", "Profile"), ("discovery", "Discovery"), ("screening", "Screening"),
          ("investigation", "Investigation"), ("application", "Applications"), ("report", "Report")]
AGENT_META = {  # icon (Material) + one line on what the agent does
    "orchestrator": ("hub", "plans, reviews every phase, scores offers, final verdicts"),
    "searcher": ("travel_explore", "writes web search queries from feedback"),
    "analyser": ("fact_check", "extracts offers & company facts from pages"),
    "adapter": ("edit_document", "writes the tailored CV and cover letter"),
    "evaluator": ("groups", "recruiter panel: HR, Tech Lead, Manager"),
    "kb": ("psychology", "answers questions on the knowledge base"),
}


@dataclass
class AgentStat:
    status: str = "idle"          # idle | thinking | calling | waiting | error | done
    task: str = ""
    model: str = ""
    since: float = 0.0
    calls: int = 0
    cache_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    invalid_json: int = 0
    errors: int = 0
    last_error: str = ""


@dataclass
class KeyStat:
    provider: str
    key: str
    state: str = "ok"             # ok | cooldown | dead
    cooldown_until: float = 0.0
    limits: dict = field(default_factory=dict)   # headers reported by the provider
    limits_at: float = 0.0
    model: str = ""


class Monitor:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.thread: threading.Thread | None = None
        self.proc = psutil.Process()
        self.proc.cpu_percent(None)
        psutil.cpu_percent(None)
        self._net = psutil.net_io_counters()
        self._net_t = time.time()
        self.system: deque = deque(maxlen=600)  # 10 min of 1 s samples
        self.reset()
        utils.TRACE_HOOKS.append(self.on_event)
        utils.LOG_HOOKS.append(self.on_log)
        threading.Thread(target=self._sample_loop, daemon=True, name="jobhunter-sysmon").start()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        with self.lock:
            self.run: dict[str, Any] = {"id": None, "status": "idle", "phase": None, "step": "", "mode": "",
                                        "started": None, "ended": None, "error": "", "output": None,
                                        "output_dir": None, "current_company": "", "current_application": ""}
            self.phase_state = {p: "pending" for p, _ in PHASES}
            self.agents: dict[str, AgentStat] = {r: AgentStat() for r in ROLES}
            self.keys: dict[str, KeyStat] = {}
            self.provider_calls: dict[str, deque] = {}   # provider -> timestamps of requests (attempts)
            self.model_usage: dict[str, dict] = {}       # "prov:model" -> calls / tokens
            self.counters = {"web_searches": 0, "pages_ok": 0, "pages_failed": 0, "offers_new": 0,
                             "offers_total": 0, "passing": 0, "companies_done": 0, "applications_done": 0,
                             "steps_done": 0, "steps_skipped": 0, "rate_waits": 0, "rate_limited": 0}
            self.token_series: list[tuple[float, int, int]] = []
            self.recent_calls: deque = deque(maxlen=200)
            self._row_id = 0
            self.steps: deque = deque(maxlen=500)
            self.logs: deque = deque(maxlen=2000)
            self.log_seq = 0
            self.companies: list[dict] = []
            self.applications: list[dict] = []
            self.search_stats: dict[str, dict] = {}     # provider -> ok / failed / empty / last_error
            self.search_resting: dict[str, tuple[float, str]] = {}
            self.model_events: dict[str, str] = {}      # target -> last quota message
            self.skipped: set[str] = set()

    @property
    def busy(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    # ------------------------------------------------------------------ hooks
    def on_log(self, text: str) -> None:
        with self.lock:
            self.log_seq += 1
            self.logs.append((self.log_seq, time.time(), text))

    def _agent(self, role: str) -> AgentStat:
        if role not in self.agents:
            self.agents[role] = AgentStat()
        return self.agents[role]

    def _key(self, provider: str, key: str) -> KeyStat:
        k = f"{provider}…{key}"
        if k not in self.keys:
            self.keys[k] = KeyStat(provider, key)
        return self.keys[k]

    def _rid(self) -> int:
        self._row_id += 1
        return self._row_id

    def on_event(self, ev: str, d: dict) -> None:  # noqa: C901 - one branch per event, kept flat on purpose
        now = time.time()
        with self.lock:
            c = self.counters
            if ev == "agent_request":
                a = self._agent(d.get("agent", "?"))
                a.status, a.task, a.since = "thinking", d.get("task", ""), now
            elif ev == "llm_start":
                a = self._agent(d.get("role", "?"))
                a.status, a.model, a.since = "calling", d.get("target", ""), now
                a.task = d.get("task") or a.task
                self.provider_calls.setdefault(d.get("provider", "?"), deque(maxlen=5000)).append(now)
            elif ev == "llm_call":
                a = self._agent(d.get("role", "?"))
                pt, ct = int(d.get("prompt_tokens") or 0), int(d.get("completion_tokens") or 0)
                a.calls += 1
                a.prompt_tokens += pt
                a.completion_tokens += ct
                a.seconds += float(d.get("seconds") or 0)
                a.status = "thinking"
                m = self.model_usage.setdefault(d.get("target", "?"), {"calls": 0, "prompt": 0, "completion": 0})
                m["calls"] += 1
                m["prompt"] += pt
                m["completion"] += ct
                last = self.token_series[-1] if self.token_series else (0, 0, 0)
                self.token_series.append((now, last[1] + pt, last[2] + ct))
                self.recent_calls.appendleft({"id": self._rid(), "time": time.strftime("%H:%M:%S", time.localtime(now)),
                                              "agent": d.get("role", ""), "task": d.get("task", ""),
                                              "model": d.get("target", ""), "in": pt, "out": ct,
                                              "sec": d.get("seconds", 0)})
            elif ev == "llm_cache_hit":
                a = self._agent(d.get("role", "?"))
                a.cache_hits += 1
                self.recent_calls.appendleft({"id": self._rid(), "time": time.strftime("%H:%M:%S", time.localtime(now)),
                                              "agent": d.get("role", ""), "task": d.get("task", ""),
                                              "model": "cache (free)", "in": 0, "out": 0, "sec": 0})
            elif ev == "agent_response":
                a = self._agent(d.get("agent", "?"))
                a.status, a.since = "done", now
            elif ev == "llm_invalid_json":
                self._agent(d.get("role", "?")).invalid_json += 1
            elif ev in ("llm_error", "llm_exhausted"):
                a = self._agent(d.get("role", "?"))
                a.errors += 1
                a.last_error = str(d.get("error") or d.get("errors"))[:300]
                if ev == "llm_exhausted":
                    a.status = "error"
            elif ev == "rate_wait":
                a = self._agent(d.get("role", "?"))
                a.status, a.since = "waiting", now
                a.task = f"waiting {d.get('seconds', 0):.0f}s for a free quota"
                c["rate_waits"] += 1
            elif ev == "key_cooldown":
                k = self._key(d["provider"], d["key"])
                k.state, k.cooldown_until = "cooldown", float(d.get("until") or now)
                if d.get("limits"):
                    k.limits, k.limits_at = d["limits"], now
                c["rate_limited"] += 1
            elif ev == "key_dead":
                self._key(d["provider"], d["key"]).state = "dead"
            elif ev == "ratelimit":
                k = self._key(d["provider"], d["key"])
                k.limits, k.limits_at, k.model = d.get("limits", {}), now, d.get("model", "")
                if k.state == "cooldown":
                    k.state = "ok"
            elif ev == "step_start":
                self.run["step"] = d.get("step", "")
                self.steps.appendleft({"id": self._rid(), "time": time.strftime("%H:%M:%S", time.localtime(now)),
                                       "step": d.get("step", ""), "status": "running"})
            elif ev in ("checkpoint_done", "checkpoint_skip"):
                done = ev == "checkpoint_done"
                c["steps_done" if done else "steps_skipped"] += 1
                for s in self.steps:
                    if s["step"] == d.get("step") and s["status"] == "running":
                        s["status"] = "done"
                        break
                else:
                    if not done:
                        self.steps.appendleft({"id": self._rid(), "time": time.strftime("%H:%M:%S", time.localtime(now)),
                                               "step": d.get("step", ""), "status": "reused (checkpoint)"})
            elif ev == "phase":
                name = d.get("name")
                for p, _ in PHASES:
                    if self.phase_state[p] == "running":
                        self.phase_state[p] = "skipped" if STAGE_OF_PHASE.get(p) in self.skipped and \
                            p in ("discovery", "investigation", "application") else "done"
                if name in self.phase_state:
                    self.phase_state[name] = "running"
                self.run["phase"] = name
                if "offers" in d:
                    c["offers_total"] = d["offers"]
            elif ev == "screened":
                c["passing"] = d.get("passing", 0)
            elif ev == "web_search":
                c["web_searches"] += 1
            elif ev == "search_call":
                st = self.search_stats.setdefault(d.get("provider", "?"), {"ok": 0, "failed": 0, "empty": 0,
                                                                          "last_error": "", "seconds": 0.0})
                if d.get("ok"):
                    st["ok"] += 1
                    if not d.get("results"):
                        st["empty"] += 1
                else:
                    st["failed"] += 1
                    st["last_error"] = d.get("error", "")
                st["seconds"] += float(d.get("seconds") or 0)
            elif ev == "search_resting":
                self.search_resting[d.get("provider", "?")] = (float(d.get("until") or 0), d.get("reason", ""))
            elif ev == "quota_learned":
                self.model_events[d.get("target", "?")] = (
                    f"429 at {time.strftime('%H:%M', time.localtime(now))}: {d.get('quota_id', 'quota')} "
                    f"limit {d.get('limit', '?')}")
            elif ev == "model_skipped":
                self.model_events[d.get("target", "?")] = f"skipped: {d.get('reason')}"
            elif ev == "phase_skipped":
                self.skipped.add(d.get("name", ""))
            elif ev == "pages_fetched":
                c["pages_ok"] += d.get("ok", 0)
                c["pages_failed"] += d.get("failed", 0)
            elif ev == "offers_found":
                c["offers_new"] += d.get("new", 0)
            elif ev == "company_start":
                self.run["current_company"] = d.get("company", "")
            elif ev == "company_done":
                c["companies_done"] += 1
                self.companies.append(d)
                self.run["current_company"] = ""
            elif ev == "application_start":
                self.run["current_application"] = f"{d.get('company')} / {d.get('title')}"
            elif ev == "application_done":
                c["applications_done"] += 1
                self.applications.append(d)
                self.run["current_application"] = ""
            elif ev == "run_start":
                self.run["id"] = d.get("run_id")
                self.run["output_dir"] = d.get("output_dir")
            elif ev == "run_end":
                st = d.get("status", "done")
                if st == "done":
                    for p in self.phase_state:
                        self.phase_state[p] = "done"
                else:
                    for p, v in self.phase_state.items():
                        if v == "running":
                            self.phase_state[p] = "failed" if st == "failed" else "stopped"
                if d.get("output"):
                    self.run["output"] = d["output"]
                for a in self.agents.values():
                    if a.status not in ("error",):
                        a.status = "idle"

    # ------------------------------------------------------------------ system metrics
    def _sample_loop(self) -> None:
        while True:
            try:
                self.sample()
            except Exception:
                pass
            time.sleep(1.0)

    def sample(self) -> None:
        now = time.time()
        vm = psutil.virtual_memory()
        try:
            procs = [self.proc] + self.proc.children(recursive=True)
            rss = sum(p.memory_info().rss for p in procs)
            pcpu = self.proc.cpu_percent(None) / max(1, psutil.cpu_count() or 1)
            threads = self.proc.num_threads()
        except Exception:
            rss, pcpu, threads = 0, 0.0, 0
        net = psutil.net_io_counters()
        dt = max(1e-3, now - self._net_t)
        down = (net.bytes_recv - self._net.bytes_recv) / dt
        up = (net.bytes_sent - self._net.bytes_sent) / dt
        self._net, self._net_t = net, now
        with self.lock:
            self.system.append({"t": now, "cpu": psutil.cpu_percent(None), "app_cpu": round(pcpu, 1),
                                "ram_pct": vm.percent, "ram_used_gb": round(vm.used / 1e9, 2),
                                "ram_total_gb": round(vm.total / 1e9, 1), "app_rss_mb": round(rss / 1e6),
                                "threads": threads, "net_down_kbs": round(down / 1024, 1),
                                "net_up_kbs": round(up / 1024, 1)})

    # ------------------------------------------------------------------ quota views
    def model_rows(self, settings, kb=None) -> list[dict]:
        """One entry per model used in the agents' chains (with a key): limits, usage, status, reset."""
        from ..quota import QuotaBook

        book = QuotaBook(settings, kb)
        seen, rows = set(), []
        for chain in settings.llm.roles.values():
            for target in chain:
                prov = target.split(":")[0]
                cfg = settings.llm.providers.get(prov)
                if target in seen or prov == "ollama" or cfg is None or not cfg.resolved_keys():
                    continue
                seen.add(target)
                v = book.model_view(target)
                v["roles"] = [r for r, ch in settings.llm.roles.items() if target in ch]
                with self.lock:
                    v["event"] = self.model_events.get(target, "")
                    hdr = {}
                    for k in self.keys.values():
                        if k.provider == prov and (k.model == v["model"] or not k.model) and k.limits:
                            hdr = k.limits
                    v["headers"] = hdr
                    calls = self.provider_calls.get(prov, deque())
                    v["provider_last_min"] = sum(1 for t in calls if time.time() - t <= 60)
                rows.append(v)
        return rows

    def search_rows(self, settings, kb=None) -> list[dict]:
        from ..quota import search_view

        rows = []
        for name in settings.search.chain:
            v = search_view(settings.search, kb, name)
            with self.lock:
                v["session"] = dict(self.search_stats.get(name, {}))
                until, why = self.search_resting.get(name, (0.0, ""))
            v["resting_until"] = until if until > time.time() else 0
            v["resting_reason"] = why
            v["needs_key"] = name in ("tavily", "brave", "serper", "gemini")
            rows.append(v)
        return rows

    # ------------------------------------------------------------------ snapshot
    def snapshot(self) -> dict:
        with self.lock:
            tot_in = sum(a.prompt_tokens for a in self.agents.values())
            tot_out = sum(a.completion_tokens for a in self.agents.values())
            return {
                "run": dict(self.run), "busy": self.busy, "phases": dict(self.phase_state),
                "agents": {r: asdict(a) for r, a in self.agents.items()},
                "counters": dict(self.counters),
                "tokens": {"in": tot_in, "out": tot_out,
                           "calls": sum(a.calls for a in self.agents.values()),
                           "cache_hits": sum(a.cache_hits for a in self.agents.values())},
                "token_series": list(self.token_series[-400:]),
                "system": list(self.system),
                "recent_calls": list(self.recent_calls)[:60],
                "steps": list(self.steps)[:80],
                "model_usage": dict(self.model_usage),
            }

    def logs_since(self, seq: int) -> list[tuple[int, float, str]]:
        with self.lock:
            return [x for x in self.logs if x[0] > seq]

    # ------------------------------------------------------------------ run control
    def start(self, target, mode: str) -> bool:
        """Run ``target()`` (which builds and runs a Pipeline) in a background thread."""
        if self.busy:
            return False
        self.reset()
        utils.CANCEL.clear()
        utils.SKIP_PHASES.clear()
        with self.lock:
            self.run.update(status="running", started=time.time(), mode=mode)

        def body():
            try:
                out = target()
                with self.lock:
                    self.run.update(status="done", output=str(out) if out else self.run["output"])
            except KeyboardInterrupt:
                with self.lock:
                    self.run.update(status="stopped")
                    self.on_log("Run stopped. It can be resumed later from the Run panel.")
            except Exception as e:  # shown in the GUI
                with self.lock:
                    self.run.update(status="failed", error=f"{type(e).__name__}: {e}")
                    self.on_log("ERROR " + "".join(traceback.format_exception_only(type(e), e)).strip())
                    self.on_log(traceback.format_exc()[-3000:])
            finally:
                with self.lock:
                    self.run["ended"] = time.time()

        self.thread = threading.Thread(target=body, daemon=True, name="jobhunter-run")
        self.thread.start()
        return True

    def stop(self) -> None:
        utils.CANCEL.set()

    def skip_current(self) -> str | None:
        """Cut the current phase short (between two steps) and continue with what was found."""
        stage = STAGE_OF_PHASE.get(self.run.get("phase") or "")
        if stage and self.busy:
            utils.SKIP_PHASES.add(stage)
            return stage
        return None


MONITOR: Monitor | None = None


def get_monitor() -> Monitor:
    global MONITOR
    if MONITOR is None:
        MONITOR = Monitor()
    return MONITOR


def output_path(p: str | None) -> Path | None:
    return Path(p) if p else None
