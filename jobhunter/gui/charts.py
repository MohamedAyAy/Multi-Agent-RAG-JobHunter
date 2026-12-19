"""ECharts option builders shared by the dashboard and the results pages."""
from __future__ import annotations

import time

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
TEXT2 = "#666666"
GRID = {"left": 52, "right": 16, "top": 34, "bottom": 28}


def _axis_common() -> dict:
    return {"axisLine": {"lineStyle": {"color": "#cccccc"}}, "axisLabel": {"color": TEXT2, "fontSize": 11},
            "splitLine": {"lineStyle": {"color": "#eeeeee"}}}


def time_lines(title: str, names: list[str], colors: list[str], unit: str = "", y_max: float | None = None) -> dict:
    y = {"type": "value", **_axis_common()}
    if unit:
        title = f"{title} · {unit}"
    if y_max is not None:
        y.update(min=0, max=y_max)
    return {
        "animation": False,
        "title": {"text": title, "textStyle": {"fontSize": 13, "fontWeight": 600}, "left": 0, "top": 0},
        "legend": {"top": 0, "right": 0, "textStyle": {"color": TEXT2}},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "line"}},
        "grid": GRID,
        "xAxis": {"type": "time", **_axis_common(), "splitLine": {"show": False}},
        "yAxis": y,
        "series": [{"name": n, "type": "line", "showSymbol": False, "smooth": False, "lineStyle": {"width": 2},
                    "itemStyle": {"color": c}, "data": []} for n, c in zip(names, colors)],
    }


def ms(t: float) -> int:
    return int(t * 1000)


def bars(title: str, categories: list[str], series: dict[str, list], colors: list[str], stacked: bool = True,
         horizontal: bool = False, unit: str = "") -> dict:
    cat_axis = {"type": "category", "data": categories, **_axis_common(), "splitLine": {"show": False}}
    val_axis = {"type": "value", **_axis_common()}
    if unit:
        title = f"{title} · {unit}"
    return {
        "animation": False,
        "title": {"text": title, "textStyle": {"fontSize": 13, "fontWeight": 600}, "left": 0, "top": 0},
        "legend": {"top": 0, "right": 0, "textStyle": {"color": TEXT2}} if len(series) > 1 else {"show": False},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "grid": {**GRID, "left": 110 if horizontal else 52},
        "xAxis": val_axis if horizontal else cat_axis,
        "yAxis": cat_axis if horizontal else val_axis,
        "series": [{"name": n, "type": "bar", "stack": "s" if stacked else None, "data": v, "barMaxWidth": 26,
                    "itemStyle": {"color": c, "borderRadius": 4, "borderColor": "#fff", "borderWidth": 1}}
                   for (n, v), c in zip(series.items(), colors)],
    }


def now_str() -> str:
    return time.strftime("%H:%M:%S")
