from drone.mission_control.common.config import MissionConfig
from drone.mission_control.nav.state_machine import MissionState, MissionStateMachine


class DummyLogger:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def info(self, event: str, **fields):
        self.events.append((event, fields))


def test_state_machine_transitions_through_core_states():
    logger = DummyLogger()
    machine = MissionStateMachine(logger=logger)
    machine.configure(MissionConfig(mission={"default_mode": "hover"}))
    machine.run(duration=0.5)

    transitions = [event for event, _ in logger.events if event == "mission.transition"]
    assert MissionState.PREFLIGHT.value in {fields.get("new") for event, fields in logger.events}
    assert transitions, "State machine should emit at least one transition event"
