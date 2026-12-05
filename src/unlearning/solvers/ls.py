"""Linear scalarization solver.

Adapted from the original Pareto HyperNetworks implementation
(https://github.com/AvivNavon/pareto-hypernetworks, MIT license).
"""

from unlearning.solvers.base import Solver


class LinearScalarizationSolver(Solver):
    """For LS we use the preference ray to weigh the losses"""

    def __init__(self, n_tasks):
        super().__init__(n_tasks)

    def get_weighted_loss(self, losses, ray, parameters=None, **kwargs):
        return (losses * ray).sum()
