"""AutomaticMolCraft runner for MI — Representation Combination."""
from tools._mi_shared.framework import run_combination


def run_tool(dataset, params):
    return run_combination(dataset, params)
