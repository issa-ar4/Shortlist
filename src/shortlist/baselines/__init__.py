"""Simple recommenders that every learned model has to beat."""

from shortlist.baselines.als import ALS
from shortlist.baselines.cooccurrence import ItemCooccurrence
from shortlist.baselines.popular import MostPopular

__all__ = ["ALS", "ItemCooccurrence", "MostPopular"]
