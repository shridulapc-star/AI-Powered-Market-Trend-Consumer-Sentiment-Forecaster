def generate_alerts(df):
    alerts = []

    # Check if too many negatives
    negative_ratio = (df["sentiment"] == "negative").mean()

    if negative_ratio > 0.4:
        alerts.append("⚠️ High negative sentiment detected!")

    # Find most problematic feature
    problem_feature = (
        df[df["sentiment"] == "negative"]["feature"]
        .value_counts()
        .head(1)
    )

    if not problem_feature.empty:
        alerts.append(f"🔎 Customers unhappy with: {problem_feature.index[0]}")

    return alerts


def generate_report(df):
    total = len(df)
    positive = (df["sentiment"] == "positive").sum()
    negative = (df["sentiment"] == "negative").sum()
    neutral = (df["sentiment"] == "neutral").sum()

    top_feature = df["feature"].value_counts().idxmax()

    report = f"""
AI MARKET SENTIMENT REPORT
---------------------------

Total Reviews: {total}

Positive: {positive}
Negative: {negative}
Neutral: {neutral}

Top Discussed Feature: {top_feature}

Insight:
Customers mostly care about '{top_feature}'.
Improving this will increase satisfaction.
"""
    return report
