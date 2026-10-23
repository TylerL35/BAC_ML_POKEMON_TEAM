"""Adapter registry. Adding a source = one import and one dict entry."""

from __future__ import annotations

from .base import Adapter, Field, Record
from .fake import FakeAdapter
from .soldcomps import SoldCompsAdapter
from .tcgdex import TcgdexAdapter

REGISTRY: dict[str, type[Adapter]] = {
    FakeAdapter.name: FakeAdapter,
    TcgdexAdapter.name: TcgdexAdapter,
    SoldCompsAdapter.name: SoldCompsAdapter,
}


def get(name: str) -> type[Adapter]:
    try:
        return REGISTRY[name]
    except KeyError:
        raise SystemExit(f"unknown adapter {name!r}; known: {', '.join(sorted(REGISTRY))}") from None


def describe() -> list[dict]:
    out = []
    for name, cls in REGISTRY.items():
        inst = cls(store=None)
        out.append(
            {
                "adapter": name,
                "capabilities": sorted(cls.capabilities),
                "auth_keys": list(cls.auth_keys),
                "limit": str(inst.budget.limit),
                "config": [
                    {"name": f.name, "type": f.type, "default": f.default, "required": f.required}
                    for f in cls.config_schema
                ],
            }
        )
    return out


__all__ = ["Adapter", "Field", "Record", "REGISTRY", "get", "describe"]
