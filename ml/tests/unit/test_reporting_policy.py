from smartsort_ml.train_data import DISPLAY_MAP, REPORTING_CLASSES
from smartsort_ml.evaluate_test import DISPLAY_MAP as TEST_DISPLAY_MAP, REPORT_LABELS


def test_battery_and_electronics_share_one_partner_facing_category():
    assert DISPLAY_MAP["battery"] == "Electronics"
    assert DISPLAY_MAP["electronics"] == "Electronics"
    assert TEST_DISPLAY_MAP["battery"] == "Electronics"
    assert TEST_DISPLAY_MAP["electronics"] == "Electronics"


def test_trash_is_the_single_display_target_for_normalized_waste_inputs():
    assert DISPLAY_MAP["trash"] == "Trash"
    assert TEST_DISPLAY_MAP["trash"] == "Trash"


def test_reports_keep_aluminum_cans_separate_and_no_carton_category():
    assert REPORT_LABELS == [
        "Cardboard", "Electronics", "Glass", "Paper", "Trash", "Plastic Container",
        "Aluminum Can",
    ]
    assert DISPLAY_MAP["aluminum_can"] == "Aluminum Can"
    assert TEST_DISPLAY_MAP["aluminum_can"] == "Aluminum Can"
    assert REPORTING_CLASSES == REPORT_LABELS + ["Other materials"]
    assert "carton" not in DISPLAY_MAP
