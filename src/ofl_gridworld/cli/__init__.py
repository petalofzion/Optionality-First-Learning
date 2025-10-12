"""Typer-based entry points for training and evaluation."""

from .train import main as train_main
from .eval import main as eval_main
from .smoke import main as smoke_main

__all__ = ["train_main", "eval_main", "smoke_main"]
