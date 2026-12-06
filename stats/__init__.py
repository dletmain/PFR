"""Paired statistics used for every comparison in the paper."""
from .stats import decide, family_counts, holm, paired_summary

__all__ = ["paired_summary", "holm", "decide", "family_counts"]
