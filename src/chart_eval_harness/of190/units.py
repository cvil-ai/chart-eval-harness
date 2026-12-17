"""Finite unit interpretations derived solely from declared chart axis metadata."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import itertools
import math
import re


@dataclass(frozen=True)
class UnitConversion:
    input_unit: str
    axis_unit: str
    scale: float = 1.0
    offset: float = 0.0
    kind: str = "linear"

    def apply(self, value: float) -> float:
        if self.kind == "year_to_unix":
            year = math.floor(value)
            start, end = year_bounds(year)
            return start + (end - start) * (value - year)
        if self.kind == "unix_to_year":
            year = datetime.fromtimestamp(value, timezone.utc).year
            start, end = year_bounds(year)
            return year + (value - start) / (end - start)
        return value * self.scale + self.offset


def year_bounds(year: int) -> tuple[float, float]:
    return (
        datetime(year, 1, 1, tzinfo=timezone.utc).timestamp(),
        datetime(year + 1, 1, 1, tzinfo=timezone.utc).timestamp(),
    )


JULIAN_YEAR_SECONDS = 365.25 * 86400
SCALES = {
    "%": (("fraction", 100),),
    "percentage points": (("fractional difference", 100),),
    "% day^-1": (("fraction/day", 100), ("fraction/s", 100 * 86400)),
    "h": (("s", 1 / 3600),),
    "days": (("s", 1 / 86400),),
    "weeks": (("s", 1 / 604800),),
    "years": (("s (Julian year)", 1 / JULIAN_YEAR_SECONDS),),
    "degrees": (("rad", 180 / math.pi),),
    "degrees north": (("rad", 180 / math.pi),),
    "cm^-1": (("m^-1", 0.01),),
    "km^-1": (("m^-1", 1000),),
    "mmol/L": (("mol/L", 1000),),
    "mol/L": (("mol/m³", 0.001),),
    "mg/L": (("g/L", 1000), ("kg/m³", 1000)),
    "mg L^-1": (("kg/m³", 1000),),
    "mmol/g": (("mol/g", 1000),),
    "mm h^-1": (("m/s", 3.6e6),),
    "kJ mol^-1": (("J/mol", 0.001),),
    "mol/kJ": (("mol/J", 1000),),
    "mol kJ^-1": (("mol/J", 1000),),
    "t CO₂e": (("kg CO₂e", 0.001),),
    "GtC yr^-1": (("kg C/yr", 1e-12), ("kg C/s", JULIAN_YEAR_SECONDS * 1e-12)),
    "thousand currency units": (("currency units", 0.001),),
}
PREFIXES = {
    "p": 1e-12,
    "n": 1e-9,
    "µ": 1e-6,
    "m": 1e-3,
    "c": 1e-2,
    "k": 1e3,
    "M": 1e6,
    "G": 1e9,
    "T": 1e12,
}
SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")
POWER = r"(?:[×x]\s*)?10\s*\^\s*([+-]?\d+)"


def unit_text(text: str) -> str:
    text = " ".join(text.split()).replace("$", "").replace("{", "").replace("}", "")
    text = text.replace(r"\times", "×").replace(r"\mu", "µ").replace("μ", "µ").replace("−", "-")
    return re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m: "^" + m[0].translate(SUPERSCRIPTS), text)


def _common_tick_power(ticks: list[dict]) -> int | None:
    powers = set()
    if len(ticks) < 2:
        return None
    for tick in ticks:
        text = unit_text(tick["label"])
        match = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*[×x]\s*10\^([+-]?\d+)", text)
        if not match:
            return None
        power = int(match[2])
        if not math.isclose(float(match[1]) * 10.0**power, tick["value"], rel_tol=1e-10):
            return None
        powers.add(power)
    return powers.pop() if len(powers) == 1 else None


def axis_conversions(scene: dict, name: str) -> list[UnitConversion]:
    axis = scene["axes"][name]
    label = unit_text(axis.get("label", "")).partition(" · ")[0]
    ticks = [t for t in axis.get("ticks", []) if t.get("label") and "value" in t]
    if axis.get("tick_domain") == "calendar":
        if len(ticks) >= 2 and all(
            re.fullmatch(r"\d{4}", t["label"]) and t["value"] == year_bounds(int(t["label"]))[0]
            for t in ticks
        ):
            return [UnitConversion("calendar year", "Unix seconds", kind="year_to_unix")]
        if scene.get("presentation", {}).get("x_time_format") == "fractional_seconds":
            origin = re.search(r"UTC; origin (\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)", label)
            if origin and ticks:
                epoch = datetime.fromisoformat(origin[1]).replace(tzinfo=timezone.utc).timestamp()
                if all(
                    re.fullmatch(r"\d+\.\d+", t["label"])
                    and math.isclose(float(t["label"]), t["value"] - epoch, abs_tol=0.00051, rel_tol=0)
                    for t in ticks
                ):
                    return [UnitConversion("seconds from printed UTC origin", "Unix seconds", offset=epoch)]
        return []
    if label == "Year (synthetic timeline)" and axis.get("tick_domain") == "integer":
        return [UnitConversion("Unix seconds", "calendar year", kind="unix_to_year")]

    match = re.search(r"[\(\[]([^()\[\]]+)[\)\]]$", label)
    inline = re.search(r"(?:^|\s)([×x]\s*10\^[+-]?\d+)$", label)
    unit_match = match or inline
    unit = unit_match[1].strip() if unit_match else ""
    printed = unit or "axis units"
    choices: list[UnitConversion] = []
    power = re.fullmatch(POWER + r"(?:\s+(.+))?", unit)
    exponent_factor = 1.0
    if power:
        exponent_factor = 10.0 ** -int(power[1])
        unit = power[2] or ""
        choices.append(UnitConversion(unit or "physical value", printed, exponent_factor))
    prefix = re.fullmatch(r"([pnµmckMGT])(m|s|A|V|W|Pa|Hz|J|mol|g|L)", unit)
    if prefix:
        choices.append(UnitConversion(prefix[2], printed, exponent_factor / PREFIXES[prefix[1]]))
    for source, factor in SCALES.get(unit, ()):
        choices.append(UnitConversion(source, printed, factor * exponent_factor))
    if unit == "°C" and not re.search(r"anomaly|difference|change", label, re.I):
        choices.append(UnitConversion("K", printed, exponent_factor, -273.15 * exponent_factor))
    if ticks and all(t["label"].endswith("%") for t in ticks):
        displayed = [(float(t["label"][:-1].replace(",", ".")), t["value"]) for t in ticks]
        if any(v for _, v in displayed) and all(math.isclose(d * 0.01, v) for d, v in displayed):
            choices = [UnitConversion("percent on ticks", "fraction", 0.01)]
        elif unit != "%" and all(math.isclose(d, v) for d, v in displayed):
            choices.append(UnitConversion("fraction", "percent", 100))
    tick_power = _common_tick_power(ticks)
    if tick_power:
        choices.append(UnitConversion("printed tick coefficient", printed, 10.0**tick_power))
    if len(ticks) >= 2 and all(
        re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", unit_text(t["label"]))
        for t in ticks
    ):
        anchors = [(float(unit_text(t["label"])), t["value"]) for t in ticks]
        physical = None
        if len({v for _, v in anchors}) >= 2:
            physical = next(
                (
                    u
                    for u in choices
                    if all(math.isclose(u.apply(stored), displayed, rel_tol=1e-10) for displayed, stored in anchors)
                ),
                None,
            )
        if physical:
            readings = [UnitConversion(printed, printed), *choices]
            choices = [
                UnitConversion(
                    u.input_unit,
                    physical.input_unit,
                    u.scale / physical.scale,
                    (u.offset - physical.offset) / physical.scale,
                )
                for u in readings
            ]
    unique: dict[tuple[float, float], UnitConversion] = {}
    for choice in choices:
        if choice.scale != 1 or choice.offset != 0:
            unique.setdefault((choice.scale, choice.offset), choice)
    return list(unique.values())


def unit_interpretations(scene: dict, active_axes: set[str]) -> list[dict[str, UnitConversion]]:
    axes = [name for name in scene["axes"] if name in active_axes]
    options = [[None, *axis_conversions(scene, name)] for name in axes]
    combinations = [
        {name: unit for name, unit in zip(axes, units) if unit is not None}
        for units in itertools.product(*options)
    ]
    return sorted(combinations, key=len)
