"""Embodied agents built from reservoirs (exploratory; outside the Stage 1 notebook)."""
from .chemotaxis import (World, Body, Triplet, RandomWalk, Braitenberg, make_controller,
                         run_lifetime, run_trial)

__all__ = ["World", "Body", "Triplet", "RandomWalk", "Braitenberg", "make_controller",
           "run_lifetime", "run_trial"]
from .multifood import MultiWorld, joint_radius, set_joint_radius, run_multifood  # noqa: E402

__all__ += ["MultiWorld", "joint_radius", "set_joint_radius", "run_multifood"]
