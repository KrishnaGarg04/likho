from likho.verify import char_error_rate, exact_match


def test_exact_match_ignores_spacing():
    assert exact_match("शर्मा  जनरल स्टोर", "शर्मा जनरल स्टोर ")


def test_cer_perfect_and_wrong():
    assert char_error_rate("नमस्ते", "नमस्ते") == 0.0
    assert char_error_rate("नमस्ते", "") == 1.0


def test_cer_one_missing_halant():
    # "नमसते" drops the halant (्) of "नमस्ते": 1 edit over 6 code points.
    assert abs(char_error_rate("नमस्ते", "नमसते") - 1 / 6) < 1e-9


def test_zero_width_joiner_from_ocr_is_ignored():
    # Prompt 7 in the benchmark: OCR returned "आम का\u200d अचार" for a correct render.
    assert exact_match("आम का अचार", "आम का\u200d अचार")
    assert char_error_rate("आम का अचार", "आम का\u200d अचार") == 0.0
