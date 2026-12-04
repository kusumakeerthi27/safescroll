import pandas as pd
from pathlib import Path
from wordcloud import WordCloud, STOPWORDS
from preprocess import clean_text

out = Path("reports/wordclouds")
out.mkdir(parents=True, exist_ok=True)

df = pd.read_csv("data/cyberbullying_tweets.csv").drop_duplicates()
df["clean"] = df["tweet_text"].apply(clean_text)

for label, group in df.groupby("cyberbullying_type"):
    text = " ".join(group["clean"])
    wc = WordCloud(width=800, height=400, background_color="white",
                   stopwords=STOPWORDS, max_words=100).generate(text)
    wc.to_file(out / f"{label}.png")
    print("Saved", label)