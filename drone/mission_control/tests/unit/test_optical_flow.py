import numpy as np

from drone.mission_control.perception.optical_flow import (
    OpticalFlowEstimator,
    OpticalFlowParameters,
)


class StubFlowEstimator(OpticalFlowEstimator):
    def __init__(self, params: OpticalFlowParameters | None = None) -> None:
        super().__init__(params)
        self._stub_flow = None

    def set_stub_flow(self, flow: np.ndarray) -> None:
        self._stub_flow = flow

    def _calc_flow(self, prev, curr):  # type: ignore[override]
        assert self._stub_flow is not None
        return self._stub_flow


def test_optical_flow_velocity_scaling():
    params = OpticalFlowParameters(fov_deg=160.0, mount_tilt_deg=45.0)
    estimator = StubFlowEstimator(params)

    frame = np.zeros((480, 640), dtype=np.uint8)

    # First call primes the previous frame
    estimator.estimate(frame, altitude_m=1.5, dt=0.05)

    flow = np.zeros((480, 640, 2), dtype=np.float32)
    flow[..., 0] = 2.0  # pixels/frame lateral
    flow[..., 1] = 1.0  # pixels/frame forward component
    estimator.set_stub_flow(flow)

    result = estimator.estimate(frame, altitude_m=1.5, dt=0.05)

    assert result.points_used > 0
    assert result.quality > 0.0
    assert result.mean_flow_px == (2.0, 1.0)
    # Body-right velocity should be proportional to flow in x
    assert result.vy_body > 0


def test_parameter_update_changes_tilt():
    estimator = StubFlowEstimator()
    initial_tilt = estimator._tilt_rad
    estimator.update_params(estimator.params.with_updates(mount_tilt_deg=30.0))
    assert estimator._tilt_rad != initial_tilt

