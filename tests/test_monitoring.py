from sales_prediction import monitoring

from .conftest import make_artificial_markets


def test_same_distribution_is_stable():
    frame = make_artificial_markets()
    report = monitoring.drift_report(frame, monitoring.drift_reference(frame))
    assert report["status"] == "stable"


def test_shifted_input_raises_an_alert():
    frame = make_artificial_markets()
    report = monitoring.drift_report(frame.assign(TV=900.0), monitoring.drift_reference(frame))
    assert report["status"] == "alert"
    assert report["features"]["TV"]["status"] == "alert"
    assert report["features"]["Radio"]["status"] == "stable"


def test_small_sample_gives_no_verdict():
    frame = make_artificial_markets()
    report = monitoring.drift_report(frame.head(5), monitoring.drift_reference(frame))
    assert report["status"] == "insufficient_data"
