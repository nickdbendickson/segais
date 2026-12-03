"""Loaders for Segais decks."""
from .par import load_par
from .toml import load_toml

__all__ = ["load_par", "load_toml"]
