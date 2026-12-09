"""The stand-in trial: it decides nothing.

It is what the frame loads when no trial is configured (setting ``trial_outcome_steps.plugin`` unset). Every pellet stays as today's steps left it; the result
files gain only the record that the trial ran and decided nothing. It reads no frame and no model file.
"""
from __future__ import annotations

from .interface import PelletDecision, TrialContext


class NothingDecided:
    name = "standin_nothing_decided"
    version = "0.0.0"
    model = None

    def decide(self, context: TrialContext):
        return [PelletDecision.send_to_a_person(n, "stand-in: decides nothing") for n in sorted(context.open_pellets)]


def make() -> NothingDecided:
    return NothingDecided()
