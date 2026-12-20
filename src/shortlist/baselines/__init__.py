"""Simple recommenders that every learned model has to beat."""

from shortlist.baselines.cooccurrence import ItemCooccurrence
from shortlist.baselines.popular import MostPopular

__all__ = ["ItemCooccurrence", "MostPopular"]
