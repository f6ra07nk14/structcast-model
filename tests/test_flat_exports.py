"""Unit tests for the flat symbol exports of the lazy package routers."""

from __future__ import annotations

import ast
from importlib import import_module
from inspect import getsource
from types import ModuleType

import pytest

import structcast_model
import structcast_model.flax
import structcast_model.keras
import structcast_model.loggers
import structcast_model.torch


@pytest.mark.parametrize(
    "package",
    [
        structcast_model,
        structcast_model.flax,
        structcast_model.keras,
        structcast_model.loggers,
        structcast_model.torch,
    ],
    ids=["structcast_model", "flax", "keras", "loggers", "torch"],
)
def test_flat_attributes_resolve_to_their_routed_module(package: ModuleType) -> None:
    """The runtime router must resolve every symbol to the object declared for type checkers."""
    declared = set()
    for node in ast.walk(ast.parse(getsource(package))):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("structcast_model"):
            module = import_module(node.module)
            for entry in node.names:
                symbol = entry.asname or entry.name
                declared.add(symbol)
                assert getattr(package, symbol) is getattr(module, entry.name)
    assert declared == set(package.__all__)
