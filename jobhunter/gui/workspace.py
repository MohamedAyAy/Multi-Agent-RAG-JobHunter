"""Reading and writing the user's files (the same files the CLI uses) from the GUI.

* ``.env``                         API keys (values replaced in place, comments kept)
* ``config/settings.yaml``         round-trip YAML (ruamel) so your comments survive a save from the form
* ``my_profile/master_profile.md`` plain Markdown
* ``my_profile/conditions.yaml``   round-trip YAML
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from ..config import TEMPLATES, Settings, load_settings
from ..models import UserConditions

_SET_BY_GUI: set[str] = set()
_ENV_LINE = re.compile(r"^(\s*)([A-Za-z_][A-Za-z0-9_]*)\s*=[ \t]*(.*?)[ \t]*(#.*)?$")


def _yaml() -> YAML:
    y = YAML()
    y.preserve_quotes = True
    y.width = 4096  # never re-wrap long lines (ethical rules are often long sentences)
    y.indent(mapping=2, sequence=4, offset=2)
    return y


@dataclass
class EnvVar:
    name: str
    value: str
    comment: str


class Workspace:
    """The folder you run ``jobhunter`` from (current directory by default)."""

    def __init__(self, root: str | Path = "."):
        self.root = Path(root).resolve()
        self.env = self.root / ".env"
        self.settings_file = self.root / "config" / "settings.yaml"
        self.profile = self.root / "my_profile" / "master_profile.md"
        self.conditions = self.root / "my_profile" / "conditions.yaml"

    # ------------------------------------------------------------------ init
    def missing(self) -> list[Path]:
        return [p for p in (self.env, self.settings_file, self.profile, self.conditions) if not p.exists()]

    def ensure(self) -> list[Path]:
        """Create the missing files from the templates (same as ``jobhunter init``)."""
        created = []
        pairs = {self.settings_file: TEMPLATES / "settings.yaml", self.env: TEMPLATES / "env.example",
                 self.profile: TEMPLATES / "master_profile.md", self.conditions: TEMPLATES / "conditions.yaml"}
        for dst, src in pairs.items():
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src, dst)
                created.append(dst)
        return created

    # ------------------------------------------------------------------ .env
    def read_env(self) -> list[EnvVar]:
        """Variables of .env, plus the ones of the template that are not in .env yet."""
        out: dict[str, EnvVar] = {}
        for path in (self.env, TEMPLATES / "env.example"):
            if not path.exists():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                m = _ENV_LINE.match(line)
                if m and m.group(2) not in out:
                    val = m.group(3).strip().strip('"').strip("'")
                    out[m.group(2)] = EnvVar(m.group(2), val if path == self.env else "",
                                             (m.group(4) or "").lstrip("#").strip())
        return list(out.values())

    def write_env(self, values: dict[str, str]) -> None:
        lines = self.env.read_text(encoding="utf-8").splitlines() if self.env.exists() else []
        done = set()
        for i, line in enumerate(lines):
            m = _ENV_LINE.match(line)
            if m and m.group(2) in values:
                v = values[m.group(2)].strip()
                lines[i] = f"{m.group(1)}{m.group(2)}={v}" + (f"   {m.group(4)}" if m.group(4) else "")
                done.add(m.group(2))
        lines += [f"{k}={v.strip()}" for k, v in values.items() if k not in done]
        self.env.write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.apply_env()

    def apply_env(self) -> None:
        """Load .env into the process (overriding old values) so the next run uses the new keys."""
        for var in self.read_env():
            if var.value:
                os.environ[var.name] = var.value
                _SET_BY_GUI.add(var.name)
            elif var.name in _SET_BY_GUI:  # a key you removed in the GUI (never touches your shell's vars)
                os.environ.pop(var.name, None)
                _SET_BY_GUI.discard(var.name)

    # ------------------------------------------------------------------ YAML files
    def read_text(self, path: Path) -> str:
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def load_yaml(self, path: Path) -> Any:
        return _yaml().load(self.read_text(path)) or {}

    def dump_yaml(self, data: Any) -> str:
        buf = io.StringIO()
        _yaml().dump(data, buf)
        return buf.getvalue()

    def backup(self, path: Path) -> None:
        if path.exists():
            bdir = self.root / ".backups"
            bdir.mkdir(exist_ok=True)
            shutil.copy(path, bdir / f"{path.name}.{time.strftime('%Y%m%d-%H%M%S')}")

    @staticmethod
    def validate_settings_text(text: str) -> str | None:
        """Return an error message, or None if the YAML is a valid settings file."""
        try:
            import yaml

            Settings.model_validate(yaml.safe_load(text) or {})
            return None
        except Exception as e:
            return str(e)[:1500]

    @staticmethod
    def validate_conditions_text(text: str) -> str | None:
        try:
            import yaml

            UserConditions.model_validate(yaml.safe_load(text) or {})
            return None
        except Exception as e:
            return str(e)[:1500]

    def save_text(self, path: Path, text: str) -> None:
        self.backup(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def update_yaml(self, path: Path, updates: dict[tuple, Any]) -> str:
        """Set nested values (keys = path tuples) while keeping comments and order."""
        from ruamel.yaml.comments import CommentedSeq

        data = self.load_yaml(path)
        for keys, value in updates.items():
            node = data
            for k in keys[:-1]:
                if k not in node or node[k] is None:
                    node[k] = {}
                node = node[k]
            old = node.get(keys[-1])
            if old == value:
                continue  # untouched: keep the original formatting and comments
            if isinstance(value, list) and isinstance(old, CommentedSeq):
                new = CommentedSeq(value)
                if old.fa.flow_style():
                    new.fa.set_flow_style()
                new.ca.end = old.ca.end  # comments written after the list
                if old.ca.items and len(old) and len(old) - 1 in old.ca.items and value:
                    new.ca.items[len(value) - 1] = old.ca.items[len(old) - 1]
                value = new
            node[keys[-1]] = value
        return self.dump_yaml(data)

    # ------------------------------------------------------------------ settings
    def settings(self) -> Settings:
        self.apply_env()
        return load_settings(self.settings_file if self.settings_file.exists() else None)

    # ------------------------------------------------------------------ outputs
    def output_dirs(self) -> dict[str, Path]:
        try:
            out = Path(self.settings().paths.output_dir)
        except Exception:
            out = Path("output")
        out = out if out.is_absolute() else self.root / out
        return {"output": out, "demo_output": self.root / "demo_output"}

    def runs(self) -> list[dict]:
        """Finished reports found on disk, newest first."""
        found = []
        for label, d in self.output_dirs().items():
            if not d.exists():
                continue
            for run in d.iterdir():
                if (run / "SUMMARY.md").exists():
                    meta = {}
                    if (run / "results.json").exists():
                        try:
                            meta = json.loads((run / "results.json").read_text(encoding="utf-8")).get("counts", {})
                        except Exception:
                            pass
                    found.append({"id": run.name, "path": run, "mount": label, "demo": label == "demo_output",
                                  "mtime": run.stat().st_mtime, "counts": meta})
        return sorted(found, key=lambda r: -r["mtime"])
