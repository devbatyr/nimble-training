"""Training-data pipeline: validate -> passport -> time split -> dedup -> examples (Phase 2).

Single-threaded on purpose (voyager shares its CPU with trading-bot). See docs/data/README.md.
"""
