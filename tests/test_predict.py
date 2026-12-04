from predict import analyze

def test_returns_three_values_in_valid_ranges():
    label, confidence, sentiment = analyze("Have a great day!")
    assert isinstance(label, str)
    assert 0.0 <= confidence <= 1.0
    assert -1.0 <= sentiment <= 1.0

def test_empty_text_does_not_crash():
    label, confidence, sentiment = analyze("")
    assert label == "not_cyberbullying"
    assert confidence == 0.0