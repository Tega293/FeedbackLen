"""Server-side word cloud rendering with WordCloud and Matplotlib."""

from __future__ import annotations

import base64
from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from wordcloud import WordCloud


def make_wordcloud_data_url(reviews: list[str]) -> str | None:
    text = " ".join(str(review) for review in reviews if review)[:500_000]
    if not text.strip():
        return None
    try:
        cloud = WordCloud(
            width=1000,
            height=400,
            background_color=None,
            mode="RGBA",
            colormap="cool",
            max_words=100,
            collocations=False,
            stopwords=WordCloud().stopwords | {"delivery", "product", "service", "customer"},
        ).generate(text)
    except ValueError:
        return None
    figure, axis = plt.subplots(figsize=(12, 4.8), facecolor="none")
    axis.imshow(cloud, interpolation="bilinear")
    axis.axis("off")
    output = BytesIO()
    figure.savefig(output, format="png", transparent=True, bbox_inches="tight", pad_inches=0)
    plt.close(figure)
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")
