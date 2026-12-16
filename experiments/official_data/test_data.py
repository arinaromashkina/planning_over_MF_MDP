import numpy as np

from prepare_official import milliseconds, vk_positive
from yambda_daily import daily_window, TRAIN_END, VALID_START, VALID_END, TEST_START


def test_watch_rule_handles_uint8_overflow_missing_duration_and_dislike():
    spent = np.array([255, 8, 7, 255, 255, 10], dtype=np.uint8)
    duration = np.array([255, 10, 10, 0, -1, 10], dtype=np.int16)
    dislike = np.array([False, False, False, False, False, True])
    assert vk_positive(spent, duration, dislike).tolist() == [True, True, False, False, False, False]


def test_millisecond_precision_keeps_order_within_one_second():
    values = np.array([1593878903.438, 1593878903.009, 1593878903.999])
    assert milliseconds(values).tolist() == [1593878903438, 1593878903009, 1593878903999]
    assert np.argsort(milliseconds(values)).tolist() == [1, 0, 2]


def test_official_daily_boundaries_preserve_both_gaps():
    times = np.array([TRAIN_END - 1, TRAIN_END, VALID_START - 1, VALID_START,
                      VALID_END - 1, VALID_END, TEST_START - 1, TEST_START])
    assert daily_window(times).tolist() == [0, -1, -1, 1, 1, -1, -1, 2]
