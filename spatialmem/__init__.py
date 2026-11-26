"""SpatialMem: metric-aligned long-horizon video memory.

Shared library used by the construction pipeline and the benchmark scripts:

    paths            central, environment-driven path configuration
    spatial_memory   scene-memory loader and deterministic metric geometry
    semantics        open-vocabulary label matching (synonyms, head nouns)
    llm_client       cached OpenAI-compatible chat client (OpenRouter by default)
"""

__version__ = "1.0.0"
