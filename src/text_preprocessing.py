import pandas as pd

def process_sentiment_labels(df):
    df = df.copy()
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]
    df.rename(columns={
        "Feedback": "review",
        "Sentiment Label": "sentiment",
        "Ratings": "rating"}, inplace=True)
    
    df["sentiment"] = df["sentiment"].astype(int)
    sentiment_map = {
        0: "negative",
        1: "positive"}
    
    df["sentiment_label"] = df["sentiment"].map(sentiment_map)
    return df

