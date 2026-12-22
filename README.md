---
title: Semantic Search Engine
emoji: 🔍
colorFrom: blue
colorTo: purple
sdk: gradio
app_file: app.py
pinned: false
---

# Semantic Search Engine

Search 50,000 Amazon reviews by meaning instead of exact words. "Something to clean carpets" finds reviews of rug cleaners and carpet steamers.

**[Try the live demo](https://huggingface.co/spaces/Soum25/semantic-search-engine)** (free hosting, so the first load can take a minute)

![The live demo: results for "something to clean carpets"](docs/demo.jpg)

## How it works

1. **Encode** the query with a bi-encoder (`all-MiniLM-L6-v2`).
2. **Retrieve** the 50 nearest reviews with FAISS.
3. **Re-rank** those 50 with a cross-encoder (`ms-marco-MiniLM-L-6-v2`) and show the best 5.

The bi-encoder is fast because every review is encoded once, ahead of time. The cross-encoder is slower but reads the query and the review together, so it only re-ranks the 50 candidates.

| | Bi-encoder only | With re-ranking |
|---|---|---|
| Time per query | about 38 ms | about 195 ms |

I measured these on an earlier index of 9,671 reviews. The live demo now has 50,000, all from the `amazon_polarity` dataset.

## Run it

You need Python 3.10+. The Gradio app downloads the ready-made index the first time it starts:

```bash
git clone https://github.com/Soum-Code/semantic-search-engine.git
cd semantic-search-engine
pip install -r requirements.txt
python app.py
```

<details>
<summary>Build the index yourself and run the REST API</summary>

```bash
pip install datasets
python data/preprocess.py       # clean the reviews
python embeddings/encoder.py    # encode them (slow on a CPU)
python search/indexer.py        # build the FAISS index
uvicorn api.main:app --reload   # http://127.0.0.1:8000, API docs at /docs
```

The API has `/search` for queries and `/recommend` for reviews similar to a given one.

</details>

## Known limits

- **It searches reviews, not a product catalogue.** Result titles are review titles, so a query can also return a bad review of the right product.
- Relevance has only been checked by eye. There is no labelled test set or recall score yet.

## Files

| Path | What it does |
|---|---|
| `app.py` | Gradio demo |
| `search/engine.py` | Retrieval and re-ranking |
| `search/indexer.py`, `embeddings/encoder.py` | Build the index |
| `recommendation/recommender.py` | Similar reviews |
| `api/main.py`, `ui/` | REST API and web page |

## License

[MIT](LICENSE)
