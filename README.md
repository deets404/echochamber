# the echochamber

**media narrative divergence, tracked.**

the same story, told two ways — measured, not just noticed. echochamber compares how different news outlets frame the exact same event, using ai to quantify differences in tone, emotion, and meaning — instead of relying on gut feeling or spotting bias by eye.

## try it

🔗 [live demo](#) *(link added after deployment)*

## what it does

paste in two news article urls covering the same story, and echochamber will:
- scrape both articles' text automatically
- run sentiment analysis (positive/negative tone) on each
- run emotion classification (fear, anger, joy, sadness, surprise, disgust, neutral)
- calculate a **divergence score** using sentence embeddings + cosine similarity, measuring how differently the two articles frame the same event based on actual meaning — not just shared keywords

## architecture

**block 1 — collector** → **block 2 — brain** → **block 3 — dashboard**

- **collector:** fetches raw article html with `requests`, extracts headline and paragraph text with `beautifulsoup`
- **brain:** runs pre-trained hugging face models (`distilbert-base-uncased-finetuned-sst-2-english` for sentiment, `j-hartmann/emotion-english-distilroberta-base` for emotion) and a `sentence-transformers` embedding model (`all-MiniLM-L6-v2`) to compute divergence via cosine similarity
- **dashboard:** a streamlit web app styled like a digital newspaper front page, tying both blocks together into an interactive tool

## tech stack

python · beautifulsoup · requests · hugging face transformers · sentence-transformers · pytorch · streamlit · altair · pandas

## running it locally

```bash
git clone https://github.com/deets404/echochamber.git
cd echochamber
python -m venv venv
.\venv\Scripts\Activate      # windows
pip install -r requirements.txt
streamlit run app.py
```

## limitations & future work

- some sites (paywalled, javascript-heavy, or anti-bot protected) can't be scraped — the app surfaces a clear error message rather than crashing
- long articles are currently truncated for analysis; chunking + averaging scores across the full article is a planned improvement
- future ideas: support for 3+ sources, saved comparison history, richer visualizations

## author

[@deets404](https://github.com/deets404)

