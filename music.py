"""Rank unseen tracks by estimated like probability for a single listener."""
import sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def simulate():
    rng = np.random.default_rng(12)
    x = rng.random((800, 3))
    score = x @ [4, 2, -3] + rng.normal(size=len(x))
    df = pd.DataFrame(x, columns=['energy', 'valence', 'acousticness'])
    df['danceability'] = .8 * df.energy + .2 * rng.random(len(df))
    df['liked'] = (score > 1.5).astype(int)
    return df


def classifier(pca):
    step = PCA(.95) if pca else 'passthrough'
    return make_pipeline(StandardScaler(), step, LogisticRegression())


def rank(df):
    cols = ['energy', 'valence', 'danceability', 'acousticness']
    df = df[cols + ['liked']].dropna().drop_duplicates(subset=cols)
    train, test = train_test_split(df, test_size=.25, stratify=df.liked, random_state=42)
    for name in ['Raw', 'PCA']:
        model = classifier(name == 'PCA')
        model.fit(train[cols], train.liked)
        p = model.predict_proba(test[cols])[:, 1]
        top = np.argsort(-p)[:10]
        print(name, 'AUC', round(roc_auc_score(test.liked, p), 3),
              'Precision@10', test.liked.iloc[top].mean())
    return test.assign(probability=p).nlargest(5, 'probability')


if __name__ == '__main__':
    print('Local CSV' if len(sys.argv) > 1 else 'Synthetic audio features')
    print(rank(pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else simulate()))
