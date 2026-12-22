"""Automated interface tests with Streamlit's own test runner."""
from datetime import date, timedelta

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import config

pytestmark = pytest.mark.skipif(not (config.ARTIFACTS / "frozen_config.json").exists()
                                or not (config.ARTIFACTS / "training_reference.joblib").exists(), reason="saved artifacts not built yet")
PAGES = ["overview", "booking_assessment", "data_analysis", "model_evaluation", "experiments", "methodology"]


def open_page(name=None):
    app = AppTest.from_file(str(config.ROOT / "app.py"), default_timeout=60).run()
    return app.switch_page(f"app_pages/{name}.py").run() if name else app


def press(app, label):
    next(b for b in app.button if b.label == label).click()
    return app.run()


def text_of(app):
    return " ".join([*(h.value for h in app.get("html") if hasattr(h, "value")), *(m.value for m in app.markdown),
                     *(c.value for c in app.caption), *(s.value for s in app.subheader)] + [str(h.proto) for h in app.get("html")])


def test_no_folder_named_pages_exists():
    """Streamlit would show a second menu and open pages without app.py (no style, wrong layout)."""
    assert not (config.ROOT / "pages").exists()


def test_app_starts():
    app = open_page()
    assert not app.exception and app.title[0].value == "BookingGuard"


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_errors(page):
    app = open_page(page)
    assert not app.exception
    assert not app.error


def test_valid_booking_gives_a_complete_result():
    app = press(open_page("booking_assessment"), "Assess booking")
    assert not app.exception and not app.error
    assert [m.label for m in app.metric] == ["Model risk score", "Historical cancellation rate", "Validation bookings in this group"]
    assert "Five most similar past bookings" in text_of(app)
    assert len(app.table[0].value) == 5


def test_group_example_is_flagged_and_business_guest_is_not():
    app = press(press(open_page("booking_assessment"), "Group block, one year ahead"), "Assess booking")
    assert "Additional review recommended" in text_of(app)
    app = press(press(app, "Returning business guest"), "Assess booking")
    assert "No additional review indicated" in text_of(app)


def test_invalid_input_is_explained_and_not_scored():
    app = open_page("booking_assessment")
    app.number_input(key="in_adults").set_value(0)
    app = press(app, "Assess booking")
    assert "guest" in app.error[0].value and not app.metric


def test_departure_before_arrival_is_rejected():
    app = open_page("booking_assessment")
    app.date_input(key="in_departure").set_value(app.date_input(key="in_arrival").value - timedelta(days=1))
    app = press(app, "Assess booking")
    assert "departure" in app.error[0].value.lower()


def test_unknown_optional_details_are_accepted():
    app = open_page("booking_assessment")
    app.selectbox(key="in_meal").set_value("Not known")
    app.selectbox(key="in_distribution_channel").set_value("Not known")
    assert press(app, "Assess booking").metric


def test_extreme_values_show_a_warning():
    app = open_page("booking_assessment")
    app.number_input(key="in_adults").set_value(90)
    app = press(app, "Assess booking")
    assert any("outside the training data" in w.value for w in app.warning)


def test_changed_form_hides_the_old_result():
    app = press(open_page("booking_assessment"), "Assess booking")
    app.number_input(key="in_adults").set_value(1)
    app = app.run()
    assert not app.metric and any("changed" in w.value for w in app.warning)


def test_reset_restores_the_defaults():
    app = open_page("booking_assessment")
    before = app.number_input(key="in_adults").value
    app.number_input(key="in_adults").set_value(7)
    app = press(app.run(), "Reset")
    assert app.number_input(key="in_adults").value == before and not app.metric


def test_displayed_costs_equal_the_saved_results():
    app = open_page("model_evaluation")
    saved = pd.read_csv(config.RESULTS / "validation_comparison.csv")
    shown = app.table[0].value.set_index("Model")
    for row in saved[(saved.setting == "tuned") & (saved.threshold_rule == "cost-optimal")].itertuples():
        label = next(i for i in shown.index if i.startswith(row.model))
        assert int(shown.loc[label, "Decision cost"].replace(",", "")) == row.total_cost
        assert shown.loc[label, "ROC-AUC"] == f"{row.roc_auc:.3f}"


def test_missing_artifacts_give_instructions(monkeypatch, tmp_path):
    from src import prediction
    monkeypatch.setattr(prediction, "MODEL_FILE", tmp_path / "model.joblib")
    with pytest.raises(prediction.ArtifactError, match="missing"):
        prediction.load_bundle()
