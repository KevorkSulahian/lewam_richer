"""Keep grasp-loss handback; alignment may use the full 60-action budget."""
from .placement_safeguards import GuardConfig, GuardedPlacementOracle


class GraspLossOnlyOracle(GuardedPlacementOracle):
    def __init__(self, task, *, safeguards=True):
        super().__init__(task, config=GuardConfig(maximum_alignment_actions=60),
                         safeguards=safeguards)
