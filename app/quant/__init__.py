"""Research-to-live quant core: one implementation of every signal and rule.

* ``signals``   -- pure functions on wide (date x symbol) price tables.
* ``policies``  -- turn signals into target weights (ranking, slots, vol scaling).
* ``simulator`` -- daily next-open simulator with costs, used only by research.

Live strategies (``app/strategies``) and the research lab
(``app/research/strategy_lab.py``) import the same signal and policy code, so
what is traded is what was tested.
"""
