# Data science projects

[**Open the Python practice notebook**](practice.ipynb) · Explore NumPy broadcasting, pandas indexing and four Matplotlib charts with Azerbaijani explanations. Outputs are saved in the notebook. To rerun it, open it in Jupyter with the dependencies below.

Five runnable experiments from Baku housing to Azerbaijani document search. The first three use **synthetic data** by default. The scores below describe these examples only. No live listings, Spotify histories or transit records are included.

![Synthetic housing prices by area and two days of passenger forecasts](report.svg)

## Quick start

Use Python 3.11 or 3.12 in a fresh virtual environment. Run from this directory.

```sh
python -m pip install -r requirements.txt
python explore.py
python housing.py
python music.py
python smartflow.py
python sentiment.py "Məhsul əladır"
```

[Regenerate the charts](explore.py) · [PDF questions](#pdf-questions) · [Profile](https://github.com/Turqan522)

## Baku housing

[Run the regression](housing.py) on 600 simulated listings or use `python housing.py listings.csv` with columns `area_m2,metro_min,district,price_azn`. Metro time means walking minutes. The script reports district counts and median prices on training rows.

| Test MAE on simulated listings | AZN |
| --- | ---: |
| Training median | 53,158 |
| Ridge with district, area and walking time | 9,610 |

Area drives most of the variation by design. The generator uses a linear price formula, which favors Ridge. For real listings, group repeated properties before splitting and validate on later dates.

## Spotify-style recommendations

[Compare two pipelines](music.py) with `python music.py tracks.csv`. Provide numeric `energy,valence,danceability,acousticness` and a binary `liked` label for one listener. Row indices identify tracks. The demo needs no API key.

On the generated test split, logistic regression scored **0.941 ROC AUC** with standardized inputs and **0.934** after PCA retained 95% of variance. Both ranked ten liked tracks in the first ten positions. PCA can discard predictive information even when it preserves most of the variation. Try a chronological split for real listening histories.

## SmartFlow

[Forecast passenger counts](smartflow.py) for one simulated route. This small experiment illustrates the forecasting idea behind SmartFlow AI. The final seven days are held out. Each prediction uses the hour, weekday, previous observed hour and same hour yesterday.

The random forest missed by **7.08 passengers per hour** on average, compared with **14.95** for yesterday's count. Each hour uses freshly observed counts, so this measures one-hour forecasts. Weekday and rush-hour effects are built into the simulator.

## Azerbaijani sentiment

[Inspect the 16 handwritten examples](sentiment.py). Character n-grams let the classifier share evidence across word endings. Try contrasting “Xidmət əladır” and “Sifariş gecikdi”. The model returns *naməlum* when it recognizes no features. Negation, sarcasm and unseen expressions can fool it. These checks do not establish real-world accuracy.

## PDF questions

[Open the Q&A script](ask_pdf.py). Run `python ask_pdf.py notes.pdf`, type a question and press Enter. A blank question exits. The default mode retrieves up to three overlapping passages with page numbers using character TF-IDF. Scanned documents need OCR first.

For optional generation, run Ollama locally with a downloaded model and pass its name via `python ask_pdf.py notes.pdf --model MODEL_NAME`. This sends the question and selected text to the local server. Check answers against the printed excerpts. The retrieval path was tested with a two-page PDF. The optional model integration has not been tested with a running model.
