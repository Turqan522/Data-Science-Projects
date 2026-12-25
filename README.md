# Applied data science · five model evaluations

[**Live demo · Forecasting passenger demand ↗**](https://turqan-data-lab.vercel.app/#transit)　·　[Full screenshot](demo.jpg)

**Business problem** · A dispatcher needs to decide whether a more complex forecast justifies the cost of maintaining live inputs.

**My contribution** · I organized the SmartFlow forecasting prototype around time-ordered comparisons and peak-hour errors. The original competition project inspired this simulated evaluation. The implementation and documentation were developed with AI assistance.

**System architecture** · Seeded hourly route → lag validation → expanding training weeks → held-out forecasts → peak and overall MAE.

<details>
<summary>Demo screenshot, scope and next steps</summary>

![Forecasting passenger demand interactive demonstration](demo.jpg)

Compare the three methods below. Introduce missing sensor readings and public holidays in a separate robustness study.

</details>

**Start with [SmartFlow](#smartflow).** Switching the comparison from yesterday to last week cuts the apparent advantage of the forecasting model from 55% to 19%. The choice of baseline matters.

![Simulated Baku housing and transit experiments](report.svg)

[Evaluation code](benchmark.py) · [Result tables](results) · [Six automated checks](test_cases.py) · [PyCharm notebook](practice.ipynb) · [Handwritten digit study](https://github.com/Turqan522/MachineLearning)

Housing, music and transit use seeded simulations. Sentiment and retrieval use small handwritten examples. Results measure behavior under these assumptions. They cannot establish performance on actual Baku routes, listings or Spotify listeners.

## Real listings · Baku

[End-to-end housing study](https://github.com/Turqan522/Baku-Real-Estate-Intelligence) · [Live estimator](https://turqan-data-lab.vercel.app/#baku) · Separate from the simulations below. The real-data project covers 18,332 historical listings, six tuning runs, SHAP explanations and a FastAPI service.

## SmartFlow

**Question** · Does a random forest improve one-hour passenger forecasts over a weekly timetable?

[Model](smartflow.py) · [All four evaluation weeks](results/transit.csv)

| Prediction rule | MAE, passengers | Rush-hour MAE |
| --- | ---: | ---: |
| Same hour yesterday | 14.39 | 16.12 |
| Same hour last week | 8.08 | 11.69 |
| Random forest | **6.54** | **10.06** |

Train on the first four weeks of an eight-week route, predict the next week one hour at a time and expand the training window each week. The forest uses weekday, hour and observed counts one and 24 hours earlier. It is refit weekly. During evaluation the previous actual count is available for every prediction. This design needs timely sensor data.

The forest wins all four weeks, but peak error is still about 54% above its overall MAE. Before using this for dispatch, measure missed overloads against actual vehicle capacity and test holidays, service changes and delayed readings. The simulator builds in weekday effects and fixed peaks at 08, 09, 17 and 18.

## Baku housing

[Regression pipeline](housing.py) · [Out-of-fold errors by district](results/prices.csv)

Each of 600 synthetic listings is held out once across five shuffled folds. The median and preprocessing are fitted only on training rows. Error is measured in AZN.

| District | Listings | Median baseline MAE | Ridge MAE | Ridge 90th percentile absolute error |
| --- | ---: | ---: | ---: | ---: |
| Nəsimi | 210 | 60,264 | 10,855 | 23,575 |
| Xətai | 188 | 59,427 | 11,039 | 22,548 |
| Yasamal | 202 | 55,071 | 9,390 | 18,528 |

Xətai has the highest average error, while Nəsimi has the largest tail error. A linear price formula favors Ridge. A real evaluation needs property identifiers to keep repeat listings together and dates to hold out future sales.

## Music ranking

[Classifier](music.py) · [Paired fold scores](results/tracks.csv)

For a simulated listener, both pipelines standardize four features and fit logistic regression. One adds PCA retaining 95% of variance within each training fold. The raw features win every fold on ROC AUC, averaging **0.9118** versus **0.9076**. Both have perfect precision at ten on these generated examples. That metric cannot distinguish the two here. Keep the simpler pipeline and test with chronological listening data before personalizing recommendations.

## Azerbaijani sentiment

[Character n-gram model](sentiment.py) · [All 12 review predictions](results/reviews.csv)

The classifier trains on 16 phrases. It gets 9 of 12 diagnostic cases right, with macro F1 of 0.748. These examples deliberately share vocabulary with training phrases. They probe behavior rather than estimate population accuracy.

| Review | Expected | Predicted |
| --- | --- | --- |
| Yaxşı deyil | Negative | Positive |
| Pis deyil | Positive | Negative |
| Sifariş vaxtında gəldi | Positive | Negative |

Both negations reverse the intended meaning. The next comparison should add word bigrams and evaluate on fresh reviews grouped by author. The model abstains when it recognizes no features.

## PDF questions

[Local retrieval](ask_pdf.py) · [Queries and page labels](results/documents.csv)

TF-IDF retrieves up to three overlapping passages of 150 words with page references. On four handwritten pages it finds the right first page for 4 of 5 answerable queries. It abstains on only 1 of 2 unanswerable questions. Asking about a library parking fee retrieves the library schedule because of word overlap. Treat retrieved text as evidence to inspect.

The benchmark evaluates retrieval. A separate test generates a two-page PDF in memory to check page numbering. Scans require OCR. Optional Ollama generation is unverified and may produce unsupported claims.

## Reproduce

Use Python 3.12 in a clean virtual environment. No credentials or external datasets are required for the benchmark.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py
python explore.py
```

The benchmark writes five CSVs. The chart uses the final two-day preview from the last test week and all simulated listings. For a single split, run individual scripts. Results can differ from the cross-validation tables.

| Try your own inputs | Required fields |
| --- | --- |
| `python housing.py listings.csv` | area_m2, metro_min (walking time), district, price_azn |
| `python music.py tracks.csv` | energy, valence, danceability, acousticness, liked (0 or 1), both classes represented |
| `python sentiment.py "Xidmət əladır"` | One quoted review |
| `python ask_pdf.py notes.pdf` | Searchable PDF. Enter a blank question to exit. Add `--model MODEL_NAME` for a locally installed Ollama model. |

The [original Python practice notebook](practice.ipynb) covers broadcasting, indexing and charting with Azerbaijani notes.

