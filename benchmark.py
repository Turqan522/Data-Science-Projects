"""Rebuild the evaluation tables from seeded examples. No external services."""
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import KFold, StratifiedKFold
import housing
import smartflow
import music
from sentiment import classify
from ask_pdf import retrieve

OUT = Path(__file__).parent / 'results'


def prices():
    df = housing.simulate()
    rows = []
    for fold, (tr, va) in enumerate(KFold(5, shuffle=True, random_state=52).split(df), 1):
        train, test = df.iloc[tr], df.iloc[va]
        model = housing.fit_price(train)
        rows.append(pd.DataFrame({
            'fold': fold, 'area': test.district,
            'median': abs(test.price_azn - train.price_azn.median()),
            'ridge': abs(test.price_azn - model.predict(test))}))
    errors = pd.concat(rows)
    assert errors.index.is_unique and len(errors) == len(df)
    return errors.groupby('area').agg(n=('ridge', 'size'), median_mae=('median', 'mean'),
                                      ridge_mae=('ridge', 'mean'),
                                      ridge_p90=('ridge', lambda e: e.quantile(.9))).reset_index()


def tracks():
    df = music.simulate()
    x, y = df.drop(columns='liked'), df.liked
    rows = []
    folds = StratifiedKFold(5, shuffle=True, random_state=52)
    for fold, (tr, va) in enumerate(folds.split(x, y), 1):
        for pca in (False, True):
            pipe = music.classifier(pca).fit(x.iloc[tr], y.iloc[tr])
            p = pipe.predict_proba(x.iloc[va])[:, 1]
            top = np.argsort(-p)[:10]
            rows.append(dict(fold=fold, model='PCA' if pca else 'raw',
                             auc=roc_auc_score(y.iloc[va], p),
                             precision10=y.iloc[va].iloc[top].mean(),
                             prevalence=y.iloc[va].mean()))
    return pd.DataFrame(rows)


def transit():
    counts = smartflow.simulate()
    table = smartflow.lag_table(counts)
    rows = []
    for weeks_left in (4, 3, 2, 1):
        start = len(table) - 168 * weeks_left
        train, test = table.iloc[:start], table.iloc[start:start + 168]
        assert train.index.max() < test.index.min()
        preds = {'day': test.yesterday, 'week': counts.shift(168).loc[test.index],
                 'forest': smartflow.predict_hours(train, test)}
        for name, pred in preds.items():
            err = abs(test.passengers - pred)
            peak = test.hour.isin([8, 9, 17, 18])
            rows.append(dict(start=str(test.index[0].date()), model=name,
                             mae=err.mean(), peak_mae=err[peak].mean(),
                             p90=err.quantile(.9)))
    return pd.DataFrame(rows)


def reviews():
    cases = [
        ('Xidmət əladır', 1), ('Sifariş gecikdi', 0),
        ('Keyfiyyəti bəyəndim', 1), ('Məhsulu bəyənmədim', 0),
        ('Yaxşı deyil', 0), ('Pis deyil', 1),
        ('Çatdırılma çox sürətli idi', 1), ('Çox narazı qaldım', 0),
        ('Sifariş vaxtında gəldi', 1), ('Bir də almaram', 0),
        ('MƏHSUL YAXŞIDIR', 1), ('XİDMƏT PİSDİR', 0)]
    data = pd.DataFrame(cases, columns=['review', 'positive'])
    data['expected'] = data.pop('positive').map({1: 'müsbət', 0: 'mənfi'})
    data['prediction'] = data.review.map(classify)
    data['correct'] = data.prediction == data.expected
    print('Macro F1 including misses for abstentions',
          f1_score(data.expected, data.prediction, labels=['müsbət', 'mənfi'], average='macro'))
    return data


def documents():
    pages = ['Library books can be borrowed for fourteen days.',
             'Bicycles are available at the north entrance.',
             'The library reading room closes at six.',
             'Return borrowed laptops to the IT desk.']
    cases = [('Where are bicycles available?', 2), ('When does the reading room close?', 3),
             ('How long can I borrow books?', 1), ('How do I return a laptop?', 4),
             ('Where do I take my computer back?', 4), ('Astronomy', 0),
             ('What is the library parking fee?', 0)]
    rows = []
    for query, expected in cases:
        hits = retrieve(pages, query)
        first = hits[0][0] if hits else 0
        rows.append(dict(query=query, expected=expected, first=first,
                         correct=first == expected))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True)
    for fn in (prices, tracks, transit, reviews, documents):
        frame = fn()
        frame.to_csv(OUT / (fn.__name__ + '.csv'), index=False, float_format='%.4f')
        print(frame.to_string(index=False))
        if 'model' in frame:
            print(frame.groupby('model').mean(numeric_only=True))
