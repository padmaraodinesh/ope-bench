"""Named benchmark scenarios."""

from __future__ import annotations

from ope_bench.simulator import ScenarioConfig

SCENARIOS: dict[str, ScenarioConfig] = {
    cfg.name: cfg
    for cfg in (
        ScenarioConfig(
            name="light-tail",
            description="Near-uniform logging policy, no rare actions; the new policy is better.",
            logging_temp=2.0,
            target_temp=8.0,
        ),
        ScenarioConfig(
            name="heavy-tail",
            description=(
                "Logging takes 3 of 10 actions with p=0.005; the new policy favours them, "
                "but they pay less, so the new policy is worse."
            ),
            rare_actions=(7, 8, 9),
            rare_prob=0.005,
            logging_temp=8.0,
            target_temp=8.0,
            target_rare_bonus=0.3,
            rare_reward_shift=-1.5,
        ),
        ScenarioConfig(
            name="heavy-tail-win",
            description=(
                "Same logging gap, but the rarely logged actions really pay more, "
                "so the new policy is better: measures the power the gate gives up."
            ),
            rare_actions=(7, 8, 9),
            rare_prob=0.005,
            logging_temp=8.0,
            target_temp=8.0,
            target_rare_bonus=0.2,
            rare_reward_shift=0.5,
        ),
    )
}


def get_scenario(name: str) -> ScenarioConfig:
    try:
        return SCENARIOS[name]
    except KeyError:
        raise ValueError(f"unknown scenario {name!r}; choose from {', '.join(SCENARIOS)}") from None
