import numpy as np

from drone.mission_control.perception.optical_flow import (
    OpticalFlowEstimator,
    OpticalFlowParameters,
)


class StubFlowEstimator(OpticalFlowEstimator):
    def __init__(self, params: OpticalFlowParameters | None = None) -> None:
        super().__init__(params)
        self._stub_flow: np.ndarray | None = None
        self._stub_sparse: tuple[np.ndarray, np.ndarray, int] | None = None
        self.called_methods: list[str] = []

    def set_stub_flow(self, flow: np.ndarray) -> None:
        self._stub_flow = flow

    def set_stub_sparse_flow(
        self,
        points: np.ndarray,
        vectors: np.ndarray,
        total_candidates: int,
    ) -> None:
        self._stub_sparse = (
            points.astype(np.float32, copy=False),
            vectors.astype(np.float32, copy=False),
            int(total_candidates),
        )

    def _require_dense_flow(self) -> np.ndarray:
        if self._stub_flow is None:
            raise AssertionError("Stub dense flow not set")
        return self._stub_flow

    def _calc_farneback_flow(self, prev, curr):  # type: ignore[override]
        self.called_methods.append("farneback")
        return self._require_dense_flow()

    def _calc_dis_flow(self, prev, curr):  # type: ignore[override]
        self.called_methods.append("dis")
        return self._require_dense_flow()

    def _calc_lucas_kanade_flow(self, prev, curr, mask):  # type: ignore[override]
        self.called_methods.append("lucas_kanade")
        if self._stub_sparse is None:
            empty = np.empty((0, 2), dtype=np.float32)
            return empty, empty, 0
        return self._stub_sparse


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


def test_dis_optical_flow_branch():
    params = OpticalFlowParameters(method="dis", enable_roi=False, gradient_threshold=0.0)
    estimator = StubFlowEstimator(params)
    frame = np.zeros((120, 160), dtype=np.uint8)
    estimator.estimate(frame, altitude_m=1.0, dt=0.1)

    flow = np.zeros((120, 160, 2), dtype=np.float32)
    flow[..., 0] = 1.5
    flow[..., 1] = -0.5
    estimator.set_stub_flow(flow)

    result = estimator.estimate(frame, altitude_m=2.0, dt=0.2)

    assert estimator.called_methods[-1] == "dis"
    assert result.points_used > 0
    assert result.mean_flow_px == (1.5, -0.5)


def test_lucas_kanarde_alias_invokes_sparse_path():
    params = OpticalFlowParameters(method="lucas_kanarde", enable_roi=False, gradient_threshold=0.0)
    estimator = StubFlowEstimator(params)
    frame = np.zeros((80, 120), dtype=np.uint8)
    estimator.estimate(frame, altitude_m=1.0, dt=0.1)

    points = np.array([[40.0, 50.0]], dtype=np.float32)
    vectors = np.array([[2.0, 1.0]], dtype=np.float32)
    estimator.set_stub_sparse_flow(points, vectors, total_candidates=1)

    result = estimator.estimate(frame, altitude_m=1.0, dt=0.1)

    assert estimator.called_methods[-1] == "lucas_kanade"
    assert result.points_used == 1
    assert result.mean_flow_px == (2.0, 1.0)
