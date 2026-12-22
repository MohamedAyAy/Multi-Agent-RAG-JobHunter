"""'Quotas & limits' panel: one card per AI model and per web-search provider.

Each card shows what is used, what is left, the source of the limit (your settings, learned from a 429,
or reported by the provider) and when the quota resets, in your local time."""
from __future__ import annotations

import time

from nicegui import ui

from .monitor import get_monitor


def fmt_wait(sec: float) -> str:
    sec = int(max(0, sec))
    if sec >= 3600:
        return f"{sec // 3600}h {sec % 3600 // 60:02d}m"
    if sec >= 60:
        return f"{sec // 60}m {sec % 60:02d}s"
    return f"{sec}s"


def at_local(ts: float) -> str:
    return time.strftime("%H:%M", time.localtime(ts))


def _color(frac: float) -> str:
    return "positive" if frac < 0.7 else "orange-8" if frac < 0.9 else "negative"


class Meter:
    """A labelled progress bar: 'Requests today  37 / 500  (463 left)'."""

    def __init__(self, label: str):
        with ui.column().classes("w-full gap-0"):
            with ui.row().classes("w-full items-baseline no-wrap"):
                ui.label(label).classes("text-xs text-grey-7")
                ui.space()
                self.value = ui.label().classes("text-xs font-mono")
            self.bar = ui.linear_progress(value=0, show_value=False, size="8px").props("rounded track-color=grey-3")

    def set(self, used: int, limit: int, unit: str = "") -> None:
        if limit:
            frac = min(1.0, used / limit)
            self.value.text = f"{used:,} / {limit:,}{unit}  ·  {max(0, limit - used):,} left".replace(",", " ")
            self.bar.value = frac
            self.bar.props(f"color={_color(frac)}")
            self.bar.set_visibility(True)
        else:
            self.value.text = f"{used:,}{unit} used · limit unknown".replace(",", " ")
            self.bar.set_visibility(False)


class ModelCard:
    def __init__(self, v: dict):
        with ui.card().classes("p-3 w-[330px]").props("flat bordered") as self.card:
            with ui.row().classes("w-full items-center no-wrap gap-2"):
                ui.icon("smart_toy").classes("text-primary text-xl")
                ui.label(v["model"]).classes("font-semibold truncate min-w-0")
                ui.space()
                self.status = ui.badge()
            self.sub = ui.label().classes("text-xs text-grey-6 w-full -mt-2").style("overflow-wrap:anywhere")
            self.rpd = Meter("Requests today")
            self.rpm = Meter("Requests this minute")
            self.tpm = Meter("Tokens this minute")
            self.reset = ui.label().classes("text-xs text-grey-8 mt-1")
            self.source = ui.label().classes("text-[11px] text-grey-6")
            self.event = ui.label().classes("text-[11px] text-orange-9")

    def update(self, v: dict) -> None:
        self.sub.text = f"{v['provider']} · used by {', '.join(v['roles'])}"
        if v["blocked"] and v["reason"] == "daily quota used up":
            self.status.text, color = "used up", "negative"
        elif v["blocked"]:
            self.status.text, color = f"pause {fmt_wait(v['wait_s'])}", "orange-8"
        else:
            self.status.text, color = "available", "positive"
        self.status.props(f"color={color}")
        self.rpd.set(v["rpd_used"], v["rpd_limit"])
        self.rpm.set(v["rpm_used"], v["rpm_limit"])
        self.tpm.set(v["tpm_used"], v["tpm_limit"])
        wait = v["daily_reset_at"] - time.time()
        tzname = "Pacific time" if "Los_Angeles" in v["reset_tz"] else v["reset_tz"]
        self.reset.text = (f"Daily quota resets in {fmt_wait(wait)} (at {at_local(v['daily_reset_at'])} your time, "
                           f"midnight {tzname}) · per-minute limits roll every 60 s")
        h = v.get("headers") or {}
        parts = []
        for kind in ("requests", "tokens"):
            rem = h.get(f"remaining-{kind}") or h.get(f"{kind}-remaining")
            lim = h.get(f"limit-{kind}") or h.get(f"{kind}-limit")
            rst = h.get(f"reset-{kind}") or h.get(f"{kind}-reset")
            if rem is not None:
                parts.append(f"{rem}/{lim or '?'} {kind} left" + (f", resets in {rst}" if rst else ""))
        src = {"settings": "limits from your settings", "learned from 429": "limits learned from the provider's "
               "429 message", "": "limits unknown: type them in Settings → Models, or they are learned at the "
               "first 429"}[v["source"]]
        self.source.text = src + (" · provider says: " + "; ".join(parts) if parts else "") + \
            f" · {v['tokens_today']:,} tokens today".replace(",", " ")
        self.event.text = v.get("event", "")


class SearchCard:
    def __init__(self, v: dict):
        with ui.card().classes("p-3 w-[330px]").props("flat bordered"):
            with ui.row().classes("w-full items-center no-wrap gap-2"):
                ui.icon("travel_explore").classes("text-primary text-xl")
                with ui.column().classes("gap-0"):
                    ui.label(v["provider"]).classes("font-semibold")
                    self.sub = ui.label().classes("text-xs text-grey-6")
                ui.space()
                self.status = ui.badge()
            self.day = Meter("Searches today")
            self.month = Meter("Searches this month")
            self.health = ui.label().classes("text-xs text-grey-8")
            self.reset = ui.label().classes("text-xs text-grey-8")
            self.err = ui.label().classes("text-[11px] text-orange-9")

    def update(self, v: dict, position: int) -> None:
        self.sub.text = "main provider" if position == 0 else f"fallback #{position}"
        now = time.time()
        if v["resting_until"]:
            self.status.text, color = f"resting {fmt_wait(v['resting_until'] - now)}", "orange-8"
        elif v["day_cap"] and v["day_used"] >= v["day_cap"]:
            self.status.text, color = "daily cap reached", "negative"
        else:
            self.status.text, color = "available", "positive"
        self.status.props(f"color={color}")
        self.day.set(v["day_used"], v["day_cap"])
        self.month.set(v["month_used"], v["month_cap"])
        se = v.get("session") or {}
        rate = f"{round(100 * v['ok_rate'])}% of the last 30 calls answered" if v["ok_rate"] is not None else \
            "not used yet"
        self.health.text = rate + (f" · this run: {se.get('ok', 0)} ok, {se.get('failed', 0)} failed, "
                                   f"{se.get('empty', 0)} empty" if se else "")
        tzname = "Pacific time" if "Los_Angeles" in v["reset_tz"] else "UTC"
        reset = f"Daily count resets in {fmt_wait(v['daily_reset_at'] - now)} (at {at_local(v['daily_reset_at'])}, " \
                f"midnight {tzname})"
        if v["month_cap"]:
            reset += f" · monthly on {time.strftime('%d %b', time.localtime(v['monthly_reset_at']))}"
        if v["provider"] == "duckduckgo":
            reset = "No official quota (free, unofficial): it throttles when used a lot; then the fallback is used."
        self.reset.text = reset
        self.err.text = (f"last error: {v['last_error']}" if v["last_error"] else "") + \
            (f" · {v['resting_reason']}" if v["resting_until"] and v["resting_reason"] else "")


def build_quota_panel(settings_fn, kb_fn):
    """Returns a refresh() to call periodically."""
    mon = get_monitor()
    with ui.card().classes("w-full mt-3").props("flat bordered"):
        with ui.row().classes("items-center w-full"):
            ui.label("Quotas & limits").classes("text-lg font-semibold")
            ui.label("Counted from this app's own log, plus what the providers report. Gemini counts free "
                     "quotas per model and resets them at midnight Pacific time.").classes("text-xs text-grey-7")
        ui.label("AI models").classes("text-sm font-semibold text-grey-8 mt-1")
        models_row = ui.row().classes("w-full gap-3")
        models_empty = ui.label("No model with an API key yet: add your key in Settings → API keys.") \
            .classes("text-sm text-grey-7")
        ui.label("Web search").classes("text-sm font-semibold text-grey-8 mt-3")
        search_row = ui.row().classes("w-full gap-3")
    cards: dict[str, ModelCard] = {}
    scards: dict[str, SearchCard] = {}

    def refresh():
        s = settings_fn()
        if s is None:
            return
        kb = kb_fn(s)
        rows = mon.model_rows(s, kb)
        keys = [r["target"] for r in rows]
        if keys != list(cards):
            models_row.clear()
            cards.clear()
            with models_row:
                for r in rows:
                    cards[r["target"]] = ModelCard(r)
        for r in rows:
            cards[r["target"]].update(r)
        models_empty.set_visibility(not rows)
        srows = mon.search_rows(s, kb)
        if [r["provider"] for r in srows] != list(scards):
            search_row.clear()
            scards.clear()
            with search_row:
                for r in srows:
                    scards[r["provider"]] = SearchCard(r)
        for i, r in enumerate(srows):
            scards[r["provider"]].update(r, i)

    return refresh
