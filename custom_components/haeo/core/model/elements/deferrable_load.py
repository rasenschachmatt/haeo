"""Deferrable load entity for electrical system modeling.

A deferrable load must consume a fixed amount of *energy* over the
optimization horizon (e.g. by a daily deadline) but does not require
contiguous operation and does not care exactly when, within its rated
power envelope, that energy is delivered. Dishwashers, pool pumps, and
EV chargers running in energy-based mode are typical examples.

The decision variable for each period is, implicitly, the fraction of
that period the load runs: consumption is bounded above by
``max_power * periods`` per step, so the LP is free to choose any
power level between 0 and the rated power (fractional run-time).
"""

from typing import Any, Final, Literal, NotRequired, TypedDict

from highspy import Highs
from highspy.highs import HighspyArray, highs_linear_expression
import numpy as np
from numpy.typing import NDArray

from custom_components.haeo.core.model.const import OutputType
from custom_components.haeo.core.model.element import ELEMENT_POWER_BALANCE, NetworkElement
from custom_components.haeo.core.model.output_data import OutputData
from custom_components.haeo.core.model.reactive import TrackedParam, constraint, cost, output
from custom_components.haeo.core.model.util import broadcast_to_sequence

# Model element type for deferrable loads
ELEMENT_TYPE: Final = "deferrable_load"
type DeferrableLoadElementTypeName = Literal["deferrable_load"]

# Default penalty applied to the slack variables, in $/kWh of deviation from
# the target. Large relative to typical energy prices so the solver only
# uses slack when the target is genuinely infeasible (e.g. a stale/behind
# schedule after a Home Assistant restart), never to shave a cheaper path.
DEFAULT_SLACK_PENALTY: Final = 1000.0

# Type for deferrable load constraint names (shadow prices exposed as outputs)
type DeferrableLoadConstraintName = Literal[
    "element_power_balance",
    "deferrable_load_energy_flow",
    "deferrable_load_power_limit",
    "deferrable_load_target",
]

# Type for all deferrable load output names (union of base outputs and constraints)
type DeferrableLoadOutputName = (
    Literal[
        "deferrable_load_power",
        "deferrable_load_energy_consumed",
        "deferrable_load_target_shortfall",
        "deferrable_load_target_excess",
    ]
    | DeferrableLoadConstraintName
)

# All deferrable load output names (includes constraint shadow prices)
DEFERRABLE_LOAD_OUTPUT_NAMES: Final[frozenset[DeferrableLoadOutputName]] = frozenset(
    (
        # Base outputs
        DEFERRABLE_LOAD_POWER := "deferrable_load_power",
        DEFERRABLE_LOAD_ENERGY_CONSUMED := "deferrable_load_energy_consumed",
        DEFERRABLE_LOAD_TARGET_SHORTFALL := "deferrable_load_target_shortfall",
        DEFERRABLE_LOAD_TARGET_EXCESS := "deferrable_load_target_excess",
        # Constraint shadow prices
        DEFERRABLE_LOAD_POWER_BALANCE := ELEMENT_POWER_BALANCE,
        DEFERRABLE_LOAD_ENERGY_FLOW := "deferrable_load_energy_flow",
        DEFERRABLE_LOAD_POWER_LIMIT := "deferrable_load_power_limit",
        DEFERRABLE_LOAD_TARGET := "deferrable_load_target",
    )
)

# Deferrable load power constraints (subset of outputs that relate to power balance)
DEFERRABLE_LOAD_POWER_CONSTRAINTS: Final[frozenset[DeferrableLoadConstraintName]] = frozenset(
    (DEFERRABLE_LOAD_POWER_BALANCE,)
)


class DeferrableLoadElementConfig(TypedDict):
    """Configuration for DeferrableLoad model elements."""

    element_type: DeferrableLoadElementTypeName
    name: str
    max_power: NDArray[np.floating[Any]] | float
    initial_energy: float
    target_energy: float
    deadline_period_index: int
    slack_penalty: NotRequired[float]
    outbound_tags: NotRequired[set[int] | None]
    inbound_tags: NotRequired[set[int] | None]


class DeferrableLoad(NetworkElement[DeferrableLoadOutputName]):
    """Deferrable load entity for electrical system modeling.

    Tracks cumulative energy consumption (like Battery's cumulative energy
    tracking) but only ever consumes (never produces), and instead of a
    capacity bound enforces a target *total* energy delivered by a
    configured deadline period. A pair of non-negative slack variables,
    heavily penalized in the objective, absorb any shortfall or excess so
    the LP always has a feasible solution even when the target cannot be
    hit exactly (for example a Home Assistant restart losing track of
    energy already delivered today).
    """

    # Parameters
    max_power: TrackedParam[NDArray[np.float64]] = TrackedParam()
    initial_energy: TrackedParam[float] = TrackedParam()
    target_energy: TrackedParam[float] = TrackedParam()
    deadline_period_index: TrackedParam[int] = TrackedParam()
    slack_penalty: TrackedParam[float] = TrackedParam()

    def __init__(
        self,
        name: str,
        periods: NDArray[np.floating[Any]],
        *,
        solver: Highs,
        max_power: NDArray[np.floating[Any]] | float,
        initial_energy: float,
        target_energy: float,
        deadline_period_index: int,
        slack_penalty: float = DEFAULT_SLACK_PENALTY,
        outbound_tags: set[int] | None = None,
        inbound_tags: set[int] | None = None,
    ) -> None:
        """Initialize a deferrable load entity.

        Args:
            name: Name of the entity.
            periods: Array of time period durations in hours.
            solver: The HiGHS solver instance for creating variables and constraints.
            max_power: Rated power ceiling per period (kW). Scalar or per-period array.
            initial_energy: Energy already consumed towards the target so far (kWh).
                Mirrors a "total daily energy" sensor; reset to 0 by the caller at
                the start of each optimization day.
            target_energy: Total energy that must be delivered by ``deadline_period_index`` (kWh).
            deadline_period_index: Index (0..n_periods) into the cumulative energy
                series at which the target is enforced. Consumption is locked at
                its deadline value for any period after the deadline.
            slack_penalty: Cost, in $/kWh, applied to shortfall/excess slack. Large
                by default so slack is only used when the target is infeasible.
            outbound_tags: Tags that produced power can be placed on (unused; loads never produce).
            inbound_tags: Tags that consumed power can draw from (None = all tags).

        Raises:
            ValueError: If ``deadline_period_index`` is out of range for ``periods``.

        """
        super().__init__(
            name=name,
            periods=periods,
            solver=solver,
            output_names=DEFERRABLE_LOAD_OUTPUT_NAMES,
            outbound_tags=outbound_tags,
            inbound_tags=inbound_tags,
        )
        n_periods = self.n_periods

        if not 0 <= deadline_period_index <= n_periods:
            msg = (
                f"deadline_period_index ({deadline_period_index}) must be between 0 and "
                f"n_periods ({n_periods}) inclusive"
            )
            raise ValueError(msg)

        # Set tracked parameters (max_power broadcasts to n_periods)
        self.max_power = broadcast_to_sequence(max_power, n_periods)
        self.initial_energy = initial_energy
        self.target_energy = target_energy
        self.deadline_period_index = deadline_period_index
        self.slack_penalty = slack_penalty

        # Cumulative energy consumed, including the initial state at t=0 (like Battery.energy_in)
        self.energy = solver.addVariables(n_periods + 1, lb=0.0, name_prefix=f"{name}_energy_", out_array=True)

        # Slack absorbs any deviation from the target so the LP is always feasible.
        self.slack_shortfall = solver.addVariable(lb=0.0, name=f"{name}_slack_shortfall")
        self.slack_excess = solver.addVariable(lb=0.0, name=f"{name}_slack_excess")

    @property
    def power_consumption(self) -> HighspyArray:
        """Power consumed by the load, derived from the cumulative energy series.

        Computed on-demand so that accessing self.periods triggers dependency tracking
        when called from within @constraint or @cost decorated methods.
        """
        return (self.energy[1:] - self.energy[:-1]) * (1.0 / self.periods)

    @constraint
    def deferrable_load_initial_energy(self) -> highs_linear_expression:
        """Constraint: energy[0] == initial_energy (energy already delivered today)."""
        return self.energy[0] == self.initial_energy

    @constraint(output=True, unit="$/kWh")
    def deferrable_load_energy_flow(self) -> list[highs_linear_expression]:
        """Constraint: cumulative energy consumed can only increase.

        Output: shadow price indicating the marginal value of energy flow constraints.
        """
        return list(self.energy[1:] >= self.energy[:-1])

    @constraint(output=True, unit="$/kWh")
    def deferrable_load_power_limit(self) -> list[highs_linear_expression]:
        """Constraint: consumption per period cannot exceed the rated power.

        Output: shadow price indicating the marginal value of additional rated power.
        """
        return list(self.energy[1:] - self.energy[:-1] <= self.max_power * self.periods)

    @constraint
    def deferrable_load_deadline_lock(self) -> list[highs_linear_expression] | None:
        """Constraint: no further consumption after the deadline period.

        Once the target has been (approximately) met at ``deadline_period_index``,
        the load is not modeled as consuming any more energy for the remainder of
        this horizon; a fresh instance with a reset ``initial_energy`` represents
        the following day.
        """
        index = self.deadline_period_index
        if index >= self.n_periods:
            return None
        return list(self.energy[index + 1 :] == self.energy[index])

    @constraint(output=True, unit="$/kWh")
    def deferrable_load_target(self) -> list[highs_linear_expression]:
        """Constraint: cumulative energy at the deadline meets the daily target, up to slack.

        ``energy[deadline] == target_energy - slack_shortfall + slack_excess``: a
        shortfall (under-delivery, energy below target) increases
        ``slack_shortfall``; an excess (over-delivery, e.g. because the minimum
        achievable trajectory already overshoots) increases ``slack_excess``.
        Both are penalized in the objective so the solver only uses them when
        hitting the target exactly is infeasible.

        Output: shadow price indicating the marginal cost of the daily energy target.
        """
        index = self.deadline_period_index
        return [self.energy[index] == self.target_energy - self.slack_shortfall + self.slack_excess]

    def element_power_consumed(self) -> HighspyArray:
        """Return power consumed by the deferrable load."""
        return self.power_consumption

    @cost
    def deferrable_load_slack_penalty(self) -> highs_linear_expression:
        """Cost: penalty for deviating from the daily energy target."""
        return self.slack_penalty * (self.slack_shortfall + self.slack_excess)

    # Output methods

    @output
    def deferrable_load_power(self) -> OutputData:
        """Output: power being consumed by the deferrable load."""
        return OutputData(
            type=OutputType.POWER, unit="kW", values=self.extract_values(self.power_consumption), direction="-"
        )

    @output
    def deferrable_load_energy_consumed(self) -> OutputData:
        """Output: cumulative energy consumed towards the daily target."""
        return OutputData(type=OutputType.ENERGY, unit="kWh", values=self.extract_values(self.energy))

    @output
    def deferrable_load_target_shortfall(self) -> OutputData:
        """Output: energy shortfall against the daily target, if any (kWh)."""
        return OutputData(type=OutputType.ENERGY, unit="kWh", values=self.extract_values([self.slack_shortfall]))

    @output
    def deferrable_load_target_excess(self) -> OutputData:
        """Output: energy delivered in excess of the daily target, if any (kWh)."""
        return OutputData(type=OutputType.ENERGY, unit="kWh", values=self.extract_values([self.slack_excess]))
