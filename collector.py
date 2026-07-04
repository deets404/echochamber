"""
EchoChamber - Block 1: The Collector
--------------------------------------
This script fetches a news article from a URL and extracts its
title + body text using BeautifulSoup, then saves it to a .txt file
so Block 2 (The Brain) can analyze it later.
"""

import requests
from bs4 import BeautifulSoup


def scrape_article(url, save_as="article.txt"):
    """
    Downloads a news article page and extracts readable text from it.
    """

    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                      "AppleWebKit/537.36 (KHTML, like Gecko) "
                      "Chrome/122.0.0.0 Safari/537.36"
    }

    response = requests.get(url, headers=headers, timeout=10)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    title_tag = soup.find("h1")
    title = title_tag.get_text(strip=True) if title_tag else "Title not found"

    paragraphs = soup.find_all("p")
    body_text = "\n".join(p.get_text(strip=True) for p in paragraphs)

    with open(save_as, "w", encoding="utf-8") as f:
        f.write(f"TITLE: {title}\n\n")
        f.write(body_text)

    print(f"✅ Scraped: {title}")
    print(f"✅ Saved to: {save_as}")

    return title, body_text


if __name__ == "__main__":
    test_url = "https://tech-insider.org/memory-chip-shortage-2026-ai-consumer-electronics/"
    scrape_article(test_url, save_as="source1.txt")