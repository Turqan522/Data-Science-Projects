"""Baku housing regression with generated data or a local CSV."""
import sys
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def simulate(n=600):
    rng = np.random.default_rng(52)
    area = rng.uniform(40, 155, n)
    walk = rng.integers(1, 35, n)
    district = rng.choice(['Yasamal', 'Nəsimi', 'Xətai'], n)
    price = area * 2000 - walk * 850 + 18000 * (district == 'Nəsimi')
    return pd.DataFrame(dict(area_m2=area, metro_min=walk, district=district,
                             price_azn=price + rng.normal(0, 13000, n)))


def fit_price(train):
    features = ['area_m2', 'metro_min', 'district']
    prep = make_column_transformer(
        (StandardScaler(), features[:2]),
        (OneHotEncoder(handle_unknown='ignore'), ['district']))
    return make_pipeline(prep, Ridge()).fit(train[features], train.price_azn)


def evaluate(df):
    features = ['area_m2', 'metro_min', 'district']
    df = df[features + ['price_azn']].dropna().drop_duplicates()
    train, test = train_test_split(df, test_size=.2, random_state=42)
    print(train.groupby('district').price_azn.agg(['size', 'median']).round())
    model = fit_price(train)
    baseline = np.full(len(test), train.price_azn.median())
    for label, pred in [('Median', baseline), ('Ridge', model.predict(test[features]))]:
        print(label, 'MAE (AZN)', round(mean_absolute_error(test.price_azn, pred)))
    return model


if __name__ == '__main__':
    print('Local CSV' if len(sys.argv) > 1 else 'Synthetic listings')
    evaluate(pd.read_csv(sys.argv[1]) if len(sys.argv) > 1 else simulate())
