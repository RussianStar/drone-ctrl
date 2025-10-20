from drone.mission_control.nav.geofence import Geofence


def test_point_inside_square_geofence():
    fence = Geofence(vertices=[(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    assert fence.contains((0.5, 0.5)) is True
    assert fence.contains((1.5, 0.5)) is False

