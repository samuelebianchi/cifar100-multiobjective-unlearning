"""Base class of the solvers.

Adapted from the original Pareto HyperNetworks implementation
(https://github.com/AvivNavon/pareto-hypernetworks, MIT license).
"""

from abc import abstractmethod


class Solver:
    def __init__(self, n_tasks):
        super().__init__()
        self.n_tasks = n_tasks

    @abstractmethod
    def get_weighted_loss(self, losses, ray, parameters=None, **kwargs):
        pass

    def __call__(self, losses, ray, parameters, **kwargs):
        return self.get_weighted_loss(losses, ray, parameters, **kwargs)
