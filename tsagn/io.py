"""Versioned, pickle-free NumPy archives readable with the standard library."""

import json
from math import isfinite
from os import replace
from pathlib import Path
import re
from struct import pack, unpack
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZIP_DEFLATED, ZipFile, ZipInfo

from ._portable import STATE_FIELDS
from .core import _vector


MAGIC = b"\x93NUMPY\x01\x00"
SCHEMA = 1


def _plain(value):
    return value.tolist() if hasattr(value, "tolist") else value


def save(model, path):
    metadata = {
        name: getattr(model, name)
        for name in ("sites", "probes", "seed", "phase", "mitosis", "backend", "sources", "forecast_ports", "threshold_scale")
    }
    data = {
        "schema": SCHEMA, "config": metadata, "tick": model._tick, "last_x": model._last_x,
        "state": {name: _plain(getattr(model._engine, name)) for name in STATE_FIELDS},
    }
    payload = json.dumps(data, separators=(",", ":"), allow_nan=False).encode("utf-8")
    header = f"{{'descr': '|u1', 'fortran_order': False, 'shape': ({len(payload)},), }}".encode("ascii")
    padding = (-len(MAGIC) - 2 - len(header) - 1) % 64
    header += b" " * padding + b"\n"
    destination = Path(path)
    with NamedTemporaryFile(dir=destination.parent, prefix=f".{destination.name}.", delete=False) as file:
        temporary = Path(file.name)
    try:
        entry = ZipInfo("state.npy")
        with ZipFile(temporary, "w") as archive:
            archive.writestr(entry, MAGIC + pack("<H", len(header)) + header + payload,
                             compress_type=ZIP_DEFLATED)
        replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)


def _read(path):
    try:
        with ZipFile(path) as archive:
            if archive.namelist() != ["state.npy"]:
                raise ValueError("unexpected checkpoint contents")
            raw = archive.read("state.npy")
        if len(raw) < 10 or raw[:8] != MAGIC:
            raise ValueError("expected NPY version 1")
        size = unpack("<H", raw[8:10])[0]
        header, payload = raw[10:10 + size], raw[10 + size:]
        match = re.fullmatch(rb"\{'descr': '\|u1', 'fortran_order': False, 'shape': \((\d+),\), \} *\n", header)
        if not match or int(match[1]) != len(payload):
            raise ValueError("invalid checkpoint byte array")
        return json.loads(payload.decode("utf-8"))
    except (BadZipFile, UnicodeError, ValueError, RuntimeError, NotImplementedError) as exc:
        raise ValueError(f"invalid TSAGN checkpoint: {exc}") from exc


def _valid_shape(value, reference):
    if isinstance(reference, list):
        return isinstance(value, list) and len(value) == len(reference) and all(
            _valid_shape(item, expected) for item, expected in zip(value, reference)
        )
    if isinstance(reference, float):
        return type(value) in (int, float) and isfinite(value)
    return type(value) is type(reference)


def _verify_topology(state, sites, ports):
    active, bonds = state["active"], state["bond"]
    trials, pair = state["trial_left"], state["pair"]
    if (not all(active[:sites]) or any(not 0 <= t <= 24 for t in trials)
            or any(alive != (remaining > 0) for alive, remaining in zip(active[sites:], trials))):
        raise ValueError("invalid active nodes or trial state")
    for alive, weights, (first, second), anchor in zip(active, bonds, pair, state["anchor"]):
        if (any(not 0 <= w <= 1 for w in weights) or sum(w > 0 for w in weights) > min(2, ports)
                or (not alive and any(weights)) or not -1 <= anchor < ports):
            raise ValueError("invalid graph conductance or anchor")
        if (first, second) != (-1, -1):
            if (not 0 <= first < ports or not 0 <= second < ports or first == second
                    or not weights[first] or not weights[second]):
                raise ValueError("invalid product pair")
    if (any(abs(value) > 2 for row in state["theta"] for value in row)
            or any(abs(value) > 1 for value in state["published"])):
        raise ValueError("invalid coefficient or published prediction")


def load(model_type, path, backend):
    data = _read(path)
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("unsupported TSAGN checkpoint schema")
    try:
        config = data["config"].copy()
        chosen = config["backend"] if backend is None else backend
        config["backend"] = chosen
        try:
            model = model_type(**config)
        except ModuleNotFoundError as exc:
            if backend is not None or chosen != "numpy" or exc.name != "numpy":
                raise
            model = model_type(**dict(config, backend="python"))
        tick, previous, state = data["tick"], data["last_x"], data["state"]
        if type(tick) is not int or tick < 0 or (previous is None) != (tick == 0):
            raise ValueError("invalid checkpoint clock or pending frame")
        if not isinstance(state, dict) or state.keys() != set(STATE_FIELDS):
            raise ValueError("invalid checkpoint state fields")
        for name, value in state.items():
            current = getattr(model._engine, name)
            if not _valid_shape(value, _plain(current)):
                raise ValueError(f"invalid checkpoint array {name}")
            if hasattr(current, "dtype"):
                current[:] = value
            else:
                setattr(model._engine, name, value)
        _verify_topology(state, model.sites, model.probes)
        model._tick = tick
        if previous is not None:
            model._last_x = _vector(previous, model.sites, "checkpoint frame")
            model._pending = model._engine.forecast(model._last_x)
        return model
    except (AttributeError, KeyError, TypeError, OverflowError) as exc:
        raise ValueError(f"invalid TSAGN checkpoint: {exc}") from exc
