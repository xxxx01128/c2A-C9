"""MetaQ: a metacognition benchmark that measures whether a model knows what it does not know.

Package layout
--------------
generator.py  procedural item generation, 2x2 quadrant design
prompts.py    prompt templates for the three test phases
adapters.py   model adapters (OpenAI-compatible / Ollama / synthetic respondents)
metrics.py    calibration and quadrant metrics (pure stdlib)
runner.py     phase runner, writes raw predictions + metrics
report.py     markdown report builder
"""

__version__ = "1.0.0"
