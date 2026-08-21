"""Test data and factories for DeferrableLoad element."""

import numpy as np

from custom_components.haeo.core.model.elements.deferrable_load import DeferrableLoad

from .element_types import ElementTestCase

VALID_CASES: list[ElementTestCase] = [
    {
        "description": "Deferrable load meets target exactly within rated power",
        "factory": DeferrableLoad,
        "data": {
            "name": "dl_exact",
            "periods": np.array([1.0] * 4),
            "max_power": 2.0,
            "initial_energy": 0.0,
            "target_energy": 4.0,
            "deadline_period_index": 4,
        },
        "inputs": {
            "input_cost": np.array([1.0, 2.0, 3.0, 4.0]),
            "output_cost": 0.0,
        },
        "expected_outputs": {
            "deferrable_load_power": {"type": "power", "unit": "kW", "values": (2.0, 2.0, 0.0, 0.0)},
            "deferrable_load_energy_consumed": {
                "type": "energy",
                "unit": "kWh",
                "values": (0.0, 2.0, 4.0, 4.0, 4.0),
            },
            "deferrable_load_target_shortfall": {"type": "energy", "unit": "kWh", "values": (0.0,)},
            "deferrable_load_target_excess": {"type": "energy", "unit": "kWh", "values": (0.0,)},
            "element_power_balance": {"type": "shadow_price", "unit": "$/kWh", "values": (1.0, 2.0, 2.0, 2.0)},
            "deferrable_load_energy_flow": {"type": "shadow_price", "unit": "$/kWh", "values": (0.0, 0.0, 0.0, 0.0)},
            "deferrable_load_power_limit": {
                "type": "shadow_price",
                "unit": "$/kWh",
                "values": (1.0, 0.0, 0.0, 0.0),
            },
            "deferrable_load_target": {"type": "shadow_price", "unit": "$/kWh", "values": (2.0,)},
        },
    },
    {
        "description": "Deferrable load with partial progress and deadline mid-horizon",
        "factory": DeferrableLoad,
        "data": {
            "name": "dl_partial",
            "periods": np.array([1.0] * 4),
            "max_power": 3.0,
            "initial_energy": 1.0,
            "target_energy": 4.0,
            "deadline_period_index": 2,
        },
        "inputs": {
            "input_cost": np.array([1.0, 2.0, 3.0, 4.0]),
            "output_cost": 0.0,
        },
        "expected_outputs": {
            # Needs 3.0 kWh more by period index 2: 3.0 + 0.0 (capped at rated 3.0/period)
            "deferrable_load_power": {"type": "power", "unit": "kW", "values": (3.0, 0.0, 0.0, 0.0)},
            "deferrable_load_energy_consumed": {
                "type": "energy",
                "unit": "kWh",
                "values": (1.0, 4.0, 4.0, 4.0, 4.0),
            },
            "deferrable_load_target_shortfall": {"type": "energy", "unit": "kWh", "values": (0.0,)},
            "deferrable_load_target_excess": {"type": "energy", "unit": "kWh", "values": (0.0,)},
            "element_power_balance": {"type": "shadow_price", "unit": "$/kWh", "values": (1.0, 1.0, 3.0, 4.0)},
            "deferrable_load_energy_flow": {"type": "shadow_price", "unit": "$/kWh", "values": (0.0, 0.0, 0.0, 0.0)},
            "deferrable_load_power_limit": {
                "type": "shadow_price",
                "unit": "$/kWh",
                "values": (0.0, 0.0, 0.0, 0.0),
            },
            "deferrable_load_target": {"type": "shadow_price", "unit": "$/kWh", "values": (1.0,)},
        },
    },
    {
        "description": "Deferrable load target infeasible within rated power uses shortfall slack",
        "factory": DeferrableLoad,
        "data": {
            "name": "dl_shortfall",
            "periods": np.array([1.0] * 2),
            "max_power": 1.0,
            "initial_energy": 0.0,
            "target_energy": 5.0,
            "deadline_period_index": 2,
            "slack_penalty": 10.0,
        },
        "inputs": {
            "power": [1.0, 1.0],
            "input_cost": 0.0,
            "output_cost": 0.0,
        },
        "expected_outputs": {
            # Rated power caps delivery at 1.0 kWh/period * 2 periods = 2.0 kWh; 3.0 kWh shortfall.
            "deferrable_load_power": {"type": "power", "unit": "kW", "values": (1.0, 1.0)},
            "deferrable_load_energy_consumed": {"type": "energy", "unit": "kWh", "values": (0.0, 1.0, 2.0)},
            "deferrable_load_target_shortfall": {"type": "energy", "unit": "kWh", "values": (3.0,)},
            "deferrable_load_target_excess": {"type": "energy", "unit": "kWh", "values": (0.0,)},
            "element_power_balance": {"type": "shadow_price", "unit": "$/kWh", "values": (0.0, 10.0)},
            "deferrable_load_energy_flow": {"type": "shadow_price", "unit": "$/kWh", "values": (0.0, 0.0)},
            "deferrable_load_power_limit": {"type": "shadow_price", "unit": "$/kWh", "values": (10.0, 0.0)},
            "deferrable_load_target": {"type": "shadow_price", "unit": "$/kWh", "values": (10.0,)},
        },
    },
    {
        "description": "Deferrable load already over target uses excess slack",
        "factory": DeferrableLoad,
        "data": {
            "name": "dl_excess",
            "periods": np.array([1.0] * 2),
            "max_power": 2.0,
            "initial_energy": 3.0,
            "target_energy": 2.0,
            "deadline_period_index": 0,
        },
        "inputs": {
            "power": [0.0, 0.0],
            "input_cost": 0.0,
            "output_cost": 0.0,
        },
        "expected_outputs": {
            "deferrable_load_power": {"type": "power", "unit": "kW", "values": (0.0, 0.0)},
            "deferrable_load_energy_consumed": {"type": "energy", "unit": "kWh", "values": (3.0, 3.0, 3.0)},
            "deferrable_load_target_shortfall": {"type": "energy", "unit": "kWh", "values": (0.0,)},
            "deferrable_load_target_excess": {"type": "energy", "unit": "kWh", "values": (1.0,)},
            "element_power_balance": {"type": "shadow_price", "unit": "$/kWh", "values": (0.0, 0.0)},
            "deferrable_load_energy_flow": {"type": "shadow_price", "unit": "$/kWh", "values": (0.0, 0.0)},
            "deferrable_load_power_limit": {"type": "shadow_price", "unit": "$/kWh", "values": (0.0, 0.0)},
            "deferrable_load_target": {"type": "shadow_price", "unit": "$/kWh", "values": (1000.0,)},
        },
    },
]

INVALID_CASES: list[ElementTestCase] = [
    {
        "description": "Deferrable load deadline index beyond horizon",
        "factory": DeferrableLoad,
        "data": {
            "name": "dl_bad_deadline",
            "periods": np.array([1.0] * 3),
            "max_power": 1.0,
            "initial_energy": 0.0,
            "target_energy": 1.0,
            "deadline_period_index": 4,
        },
        "expected_error": "deadline_period_index",
    },
    {
        "description": "Deferrable load negative deadline index",
        "factory": DeferrableLoad,
        "data": {
            "name": "dl_negative_deadline",
            "periods": np.array([1.0] * 3),
            "max_power": 1.0,
            "initial_energy": 0.0,
            "target_energy": 1.0,
            "deadline_period_index": -1,
        },
        "expected_error": "deadline_period_index",
    },
]
INVALID_MODEL_PARAMS: list[ElementTestCase] = []
