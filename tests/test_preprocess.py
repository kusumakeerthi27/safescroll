from preprocess import clean_text

def test_removes_links_mentions_and_symbols():
    result = clean_text("RT @user: You are SO dumb!!! http://x.co #loser")
    assert result == "you are so dumb loser"

def test_lowercases():
    assert clean_text("HELLO") == "hello"

def test_empty_input():
    assert clean_text("") == ""