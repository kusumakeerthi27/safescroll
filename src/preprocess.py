import re

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)   # remove links
    text = re.sub(r"@\w+", " ", text)               # remove @mentions
    text = re.sub(r"\brt\b", " ", text)             # remove "RT"
    text = text.replace("#", " ")                   # keep hashtag word, drop #
    text = re.sub(r"[^a-z\s]", " ", text)           # remove numbers/punctuation/emojis
    text = re.sub(r"\s+", " ", text).strip()        # collapse spaces
    return text

if __name__ == "__main__":
    print(clean_text("RT @user: You are SO dumb!!! http://x.co #loser"))
    # expected: "you are so dumb loser"