"""Builds the report: one HTML file with everything inside, that never goes online.

The same study always gives the same bytes. Nothing in the page depends on when or where
it was built.
"""

import datetime as dt
import json
import math
from typing import Any

import polars as pl
from jinja2 import Environment, PackageLoader, StrictUndefined
from markupsafe import Markup
from plotly.offline import get_plotlyjs  # type: ignore[import-untyped]

from evbt.config import FileData, SynthData, TsmomConfig
from evbt.eval.capacity import Capacity
from evbt.eval.costs import total_bps
from evbt.eval.dsr import DeflatedSharpe
from evbt.eval.metrics import DAY, Interval, Metrics, drawdowns
from evbt.eval.study import SavedStudy, judge
from evbt.report.verdict import decide, signed

type Row = tuple[str, ...]
type Chart = dict[str, Any]

_FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def render(study: SavedStudy) -> str:
    """The whole page."""
    metrics, deflated = judge(study)
    cost = _cost_text(study)
    env = Environment(
        loader=PackageLoader("evbt.report"),
        autoescape=True,
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
    )
    return env.get_template("report.html.j2").render(
        verdict=decide(
            metrics,
            deflated,
            cost=cost,
            earlier_trials=study.config.earlier_trials,
            earlier_known=bool(study.config.earlier_sharpes),
        ),
        made_up=_made_up(study.config.run.data),
        hypothesis=study.config.hypothesis,
        weaknesses=study.config.weaknesses,
        assets=", ".join(study.config.run.data.symbols),
        period=_period(study),
        cost=cost,
        tiles=_tiles(metrics, deflated),
        metric_rows=_metric_rows(metrics, deflated),
        window_rows=_window_rows(study.windows),
        cost_rows=_cost_rows(study.costs),
        trial_rows=_trial_rows(study),
        month_rows=_month_rows(study.equity),
        capacity=study.capacity,
        capacity_size=_dollars(study.capacity.account if study.capacity else None),
        capacity_order=_times(study.capacity.largest_order if study.capacity else None),
        capacity_half=_dollars(_at_impact(study.capacity, 0.5)),
        capacity_double=_dollars(_at_impact(study.capacity, 2)),
        capacity_rows=_capacity_rows(study.capacity),
        fact_rows=_fact_rows(study, cost),
        study_sha256=study.manifest.study_sha256,
        plotly_js=Markup(get_plotlyjs()),
        charts=Markup(_script_json(_charts(study))),
    )


CREDITS = {
    "coinmetrics": "Coin Metrics community data (coinmetrics.io), CC BY-NC 4.0, "
    "creativecommons.org/licenses/by-nc/4.0. The results on this page were worked out from it"
}
"""What a source's licence asks to be said wherever its prices were used."""


def _made_up(data: SynthData | FileData) -> bool:
    return isinstance(data, SynthData) or data.source == "synth"


# Text


def percent(value: float | None, digits: int = 1) -> str:
    return "\u2013" if value is None else signed(value * 100, digits) + " %"


def number(value: float | None, digits: int = 2) -> str:
    return "\u2013" if value is None else signed(value, digits)


def _range(interval: Interval | None) -> str:
    return "\u2013" if interval is None else f"{signed(interval[0])} to {signed(interval[1])}"


def _dollars(value: float | None) -> str:
    """Rounded to two digits: the estimate is rough, and more would look exact."""
    if value is None:
        return "\u2013"
    rounded = float(f"{value:.2g}")
    for size, name in ((1e9, " billion"), (1e6, " million")):
        if rounded >= size:
            return f"${rounded / size:,.4g}{name}"
    return f"${rounded:,.0f}" if rounded >= 1 else f"${rounded:g}"


def _times(share: float | None) -> str:
    """A share of something, as a percentage below one and as a multiple above."""
    if share is None:
        return "\u2013"
    return f"{share:.1f} times" if share > 1 else f"{share * 100:.2g} % of"


def _cost_text(study: SavedStudy) -> str:
    return f"{total_bps(study.config.run.costs):g} bps per side"


def _when(ts: int, *, daily: bool = True) -> str:
    """The day a bar closed on. A daily bar closes at midnight, which is still that day."""
    if daily:
        return dt.datetime.fromtimestamp((ts - 1) // 1_000_000, tz=dt.UTC).date().isoformat()
    return dt.datetime.fromtimestamp(ts // 1_000_000, tz=dt.UTC).strftime("%Y-%m-%d %H:%M")


def _date(ts: int) -> str:
    return dt.datetime.fromtimestamp(ts // 1_000_000, tz=dt.UTC).date().isoformat()


def _period(study: SavedStudy) -> str:
    return f"{_date(study.windows['test_start'][0])} to {_when(study.windows['test_end'][-1])}"


# Tables


def _tiles(metrics: Metrics, deflated: DeflatedSharpe | None) -> list[Row]:
    return [
        ("Sharpe ratio, a year", number(metrics.sharpe), f"95 %: {_range(metrics.sharpe_lo)}"),
        (
            "Deflated Sharpe ratio",
            number(deflated.probability if deflated else None),
            "needs more than 0.95",
        ),
        ("Growth a year", percent(metrics.cagr), f"{percent(metrics.total_return)} in total"),
        ("Largest drawdown", percent(metrics.max_drawdown), "from an earlier high"),
    ]


def _metric_rows(m: Metrics, d: DeflatedSharpe | None) -> list[Row]:
    return [
        ("Sharpe ratio, a year", number(m.sharpe)),
        ("95 % interval, Lo\u2019s formula", _range(m.sharpe_lo)),
        ("95 % interval, block bootstrap", _range(m.sharpe_bootstrap)),
        ("Deflated Sharpe ratio", number(d.probability if d else None, 4)),
        ("Settings counted as trials", str(d.n_trials) if d else "\u2013"),
        ("Sharpe ratio per bar", number(m.sharpe_per_bar, 4)),
        ("Best per-bar Sharpe luck would give", number(d.threshold if d else None, 4)),
        ("Skewness of returns", number(d.skew if d else None)),
        ("Kurtosis of returns (3 is normal)", number(d.kurtosis if d else None)),
        ("Growth a year", percent(m.cagr)),
        ("Total return", percent(m.total_return)),
        ("Volatility a year", percent(m.volatility)),
        ("Largest drawdown", percent(m.max_drawdown)),
        ("Turnover a year, times equity", number(m.turnover, 1)),
        ("Average exposure, long plus short", percent(m.gross_exposure)),
        ("Average exposure, long minus short", percent(m.net_exposure)),
        ("Positions opened and closed", f"{m.round_trips:,}"),
        ("Share of those that made money", percent(m.hit_rate)),
        ("Average time held, days", number(m.holding_days, 1)),
        ("Out-of-sample returns", f"{m.n_returns:,}"),
    ]


def _window_rows(windows: pl.DataFrame) -> list[Row]:
    return [
        (
            str(row["window"]),
            f"{_date(row['train_start'])} to {_when(row['test_start'])}",
            f"{_date(row['test_start'])} to {_when(row['test_end'])}",
            setting_words(row["setting"]),
            number(row["train_sharpe"]),
            number(row["test_sharpe"]),
            percent(row["test_return"]),
            percent(row["test_max_drawdown"]),
        )
        for row in windows.iter_rows(named=True)
    ]


def _cost_rows(costs: pl.DataFrame) -> list[Row]:
    return [
        (
            f"{row['bps']:g} bps" + (" (this study)" if row["headline"] else ""),
            number(row["sharpe"]),
            _range(None if row["sharpe_low"] is None else (row["sharpe_low"], row["sharpe_high"])),
            percent(row["cagr"]),
            percent(row["max_drawdown"]),
        )
        for row in costs.iter_rows(named=True)
    ]


def _at_impact(capacity: Capacity | None, times: float) -> float | None:
    """The capacity if orders moved the price this many times as much.

    The cost goes with the strength times the root of the account, so twice the strength
    leaves a quarter of the account.
    """
    if capacity is None or capacity.account is None:
        return None
    return capacity.account / times**2


def _capacity_rows(capacity: Capacity | None) -> list[Row]:
    """Every third point of the curve. The capacity itself is one of them."""
    return [
        (
            _dollars(point.account)
            + (" (the capacity)" if capacity and point.account == capacity.account else ""),
            number(point.sharpe),
        )
        for point in (capacity.curve[::3] if capacity else ())
    ]


def _trial_rows(study: SavedStudy) -> list[Row]:
    yearly = math.sqrt(study.config.run.bars_per_year)
    chosen = study.windows["setting"].to_list()
    return [
        (setting_words(setting), str(chosen.count(setting)), number(sharpe * yearly))
        for setting, sharpe in study.trials.iter_rows()
    ]


def _month_rows(equity: pl.DataFrame) -> list[Row]:
    """The table behind the first two charts: the last value of each month."""
    if not equity.height:
        return []
    start = float(equity["equity"][0])
    months: dict[str, Row] = {}
    values = equity["equity"].cast(pl.Float64).to_list()
    for ts, value, down in zip(equity["ts"], values, drawdowns(equity), strict=True):
        month = _when(ts)[:7]
        months[month] = (month, number(value / start, 3), percent(-float(down)))
    return list(months.values())


def _fact_rows(study: SavedStudy, cost: str) -> list[Row]:
    config, manifest = study.config, study.manifest
    data, costs, windows = config.run.data, config.run.costs, config.windows
    if isinstance(data, SynthData):
        source = f"made up from seed {config.run.seed}"
    else:
        name = "made up, from files" if _made_up(data) else CREDITS.get(data.source, data.source)
        source = f"{name}; {data.granularity} bars"
    rows: list[Row] = [
        ("Prices", source),
        ("Assets", ", ".join(data.symbols)),
        (
            "Windows",
            f"{windows.train_years} years to choose on, {windows.test_years} to test, "
            f"then on by {windows.step_years}",
        ),
        ("Costs", cost),
        ("Delay of orders", f"{costs.delay_bars} bars after the next one"),
        ("Settings tried", str(len(config.grid.settings()))),
        ("Settings from earlier studies", str(config.earlier_trials)),
    ]
    if config.capacity is not None:
        rows += [
            ("Strength of an order\u2019s effect on the price", f"{config.capacity.impact:g}"),
            ("Volume and volatility for it", f"over {config.capacity.window_days} days"),
        ]
    if isinstance(config.run.strategy, TsmomConfig):
        s = config.run.strategy
        rows += [
            ("Yearly volatility aimed for", percent(s.target_vol, 0)),
            ("Most exposure, long plus short", percent(s.max_gross, 0)),
            ("Trades every", f"{s.rebalance_every} bars"),
            ("Sells short", "yes" if s.allow_short else "no"),
        ]
    return [
        *rows,
        ("Study file, SHA-256", manifest.study_sha256),
        ("Settings, hash", manifest.config_hash),
        ("Price files, hash", manifest.data_manifest_hash or "none, no files were read"),
        *(
            [("Volume files, hash", manifest.volume_manifest_hash)]
            if manifest.volume_manifest_hash
            else []
        ),
        ("Code, commit", manifest.git_commit or "not known"),
    ]


def setting_words(text: str) -> str:
    return ", ".join(f"{name} {value}" for name, value in json.loads(text).items())


# Charts, as plain Plotly traces and layouts. A colour that starts with "--" is a CSS
# variable. The page fills it in, so that dark mode has colours of its own.


def _charts(study: SavedStudy) -> dict[str, Chart]:
    charts = {"costs": _cost_chart(study.costs)}
    if study.capacity is not None and study.capacity.curve:
        charts["capacity"] = _capacity_chart(study.capacity)
    return charts | _curves(study.equity) if study.equity.height else charts


def _curves(equity: pl.DataFrame) -> dict[str, Chart]:
    daily = bool((equity["ts"] % DAY == 0).all())
    days = [_when(ts, daily=daily) for ts in equity["ts"]]
    values = equity["equity"].cast(pl.Float64)
    line = {"color": "--series", "width": 2}
    growth = {
        "type": "scatter",
        "mode": "lines",
        "x": days,
        "y": [round(v, 5) for v in (values / values[0]).to_list()],
        "line": line,
        "hovertemplate": "%{y:.3f}<extra></extra>",
    }
    down = {
        "type": "scatter",
        "mode": "lines",
        "x": days,
        "y": [round(-float(v), 5) for v in drawdowns(equity)],
        "line": line,
        "fill": "tozeroy",
        "fillcolor": "--wash",
        "hovertemplate": "%{y:.1%}<extra></extra>",
    }
    start = {
        "type": "line",
        "xref": "paper",
        "x0": 0,
        "x1": 1,
        "y0": 1,
        "y1": 1,
        "layer": "below",
        "line": {"color": "--ink-2", "width": 1.5, "dash": "6px,4px"},
    }
    start_name = {
        "xref": "paper",
        "x": 1,
        "xanchor": "right",
        "y": 1,
        "yanchor": "top",
        "text": "start, 1.00",
        "showarrow": False,
        "font": {"color": "--ink-2", "size": 12},
    }
    return {
        "equity": {
            "data": [growth],
            "layout": _layout(y={"tickformat": ".2~f"}, hovermode="x unified")
            | {"shapes": [start], "annotations": [start_name]},
        },
        "drawdown": {
            "data": [down],
            "layout": _layout(y={"tickformat": ".0%"}, hovermode="x unified"),
        },
    }


def _cost_chart(costs: pl.DataFrame) -> Chart:
    known = costs.filter(pl.col("sharpe").is_not_null())
    sharpe = known["sharpe"].to_list()
    # Without an interval, the point stands alone.
    low = known["sharpe_low"].fill_null(known["sharpe"]).to_list()
    high = known["sharpe_high"].fill_null(known["sharpe"]).to_list()
    points = {
        "type": "scatter",
        "mode": "markers",
        "x": [f"{bps:g} bps" for bps in known["bps"]],
        "y": [round(v, 4) for v in sharpe],
        "marker": {
            "color": "--series",
            "size": 11,
            "opacity": 1,
            "line": {"color": "--surface", "width": 2},
        },
        "error_y": {
            "type": "data",
            "symmetric": False,
            "array": [round(h - s, 4) for h, s in zip(high, sharpe, strict=True)],
            "arrayminus": [round(s - v, 4) for v, s in zip(low, sharpe, strict=True)],
            "color": "--series",
            "thickness": 2,
            "width": 0,
        },
        "customdata": [_range(pair) for pair in zip(low, high, strict=True)],
        "hovertemplate": "<b>%{y:.2f}</b> at %{x}<br>95 %: %{customdata}<extra></extra>",
    }
    layout = _layout(y={"tickformat": ".1f"}, hovermode="closest")
    layout["xaxis"] |= {"type": "category", "showspikes": False}
    layout["yaxis"] |= {"zeroline": True, "zerolinecolor": "--axis", "zerolinewidth": 1}
    return {"data": [points], "layout": layout}


def _capacity_chart(capacity: Capacity) -> Chart:
    assert capacity.account is not None
    assert capacity.gross_sharpe is not None
    half = capacity.gross_sharpe / 2
    hover = "<b>%{y:.2f}</b> at %{customdata}<extra></extra>"
    # Plotly would write a billion as G.
    tens = range(
        math.ceil(math.log10(capacity.curve[0].account)),
        math.floor(math.log10(capacity.curve[-1].account)) + 1,
    )
    curve = {
        "type": "scatter",
        "mode": "lines",
        "x": [float(f"{point.account:.4g}") for point in capacity.curve],
        "y": [round(point.sharpe, 4) for point in capacity.curve],
        "line": {"color": "--series", "width": 2},
        "customdata": [_dollars(point.account) for point in capacity.curve],
        "hovertemplate": hover,
    }
    found = {
        "type": "scatter",
        "mode": "markers+text",
        "x": [float(f"{capacity.account:.4g}")],
        "y": [round(half, 4)],
        "text": [f"{_dollars(capacity.account)} "],
        "customdata": [_dollars(capacity.account)],
        "textposition": "bottom left",
        "textfont": {"color": "--ink", "size": 13},
        "marker": {
            "color": "--series",
            "size": 11,
            "opacity": 1,
            "line": {"color": "--surface", "width": 2},
        },
        "hovertemplate": hover,
    }
    layout = _layout(y={"tickformat": ".2~f"}, hovermode="closest")
    layout["xaxis"] |= {
        "type": "log",
        "tickvals": [10.0**n for n in tens],
        "ticktext": [_dollars(10.0**n) for n in tens],
    }
    layout["shapes"] = [
        {
            "type": "line",
            "xref": "paper",
            "x0": 0,
            "x1": 1,
            "y0": half,
            "y1": half,
            "layer": "below",
            "line": {"color": "--ink-2", "width": 1.5, "dash": "6px,4px"},
        }
    ]
    layout["annotations"] = [
        {
            "xref": "paper",
            "x": 1,
            "xanchor": "right",
            "y": half,
            "yanchor": "bottom",
            "text": f"half of the {number(capacity.gross_sharpe)} before costs",
            "showarrow": False,
            "font": {"color": "--ink-2", "size": 12},
        }
    ]
    return {"data": [curve, found], "layout": layout}


def _layout(*, y: dict[str, Any], hovermode: str) -> Chart:
    ticks = {"color": "--ink-2", "size": 12}
    return {
        "height": 280,
        "margin": {"l": 48, "r": 12, "t": 12, "b": 32},
        "paper_bgcolor": "--surface",
        "plot_bgcolor": "--surface",
        "font": {"family": _FONT, "color": "--ink"},
        "showlegend": False,
        "hovermode": hovermode,
        "dragmode": False,
        "hoverlabel": {
            "bgcolor": "--surface",
            "bordercolor": "--axis",
            "font": {"family": _FONT, "color": "--ink", "size": 13},
        },
        "xaxis": {
            "showgrid": False,
            "linecolor": "--axis",
            "tickfont": ticks,
            "fixedrange": True,
            "showspikes": True,
            "spikemode": "across",
            "spikethickness": 1,
            "spikedash": "solid",
            "spikecolor": "--axis",
        },
        "yaxis": {
            "gridcolor": "--grid",
            "zeroline": False,
            "tickfont": ticks,
            "fixedrange": True,
            "nticks": 6,
            **y,
        },
    }


def _script_json(value: object) -> str:
    """JSON that can't end the script element it is put in."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return text.replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
