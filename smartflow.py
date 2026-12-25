"""One-hour-ahead passenger demand on a simulated route."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


def simulate():
    t = pd.date_range('2026-01-01', periods=24*56, freq='h')
    rush = t.hour.isin([8, 9, 17, 18])
    mean = 24 + rush * 75 + (t.dayofweek < 5) * 30
    return pd.Series(np.random.default_rng(7).poisson(mean), index=t)


def predict_hours(train, test):
    features = ['hour', 'day', 'previous', 'yesterday']
    model = RandomForestRegressor(n_estimators=80, random_state=42)
    model.fit(train[features], train.passengers)
    return model.predict(test[features])


def lag_table(counts):
    if not counts.index.is_monotonic_increasing or counts.index.has_duplicates or counts.isna().any():
        raise ValueError("Expected ordered, complete hourly readings")
    if not (counts.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all():
        raise ValueError("Missing or irregular hours")
    return pd.DataFrame(dict(hour=counts.index.hour, day=counts.index.dayofweek,
                             previous=counts.shift(1), yesterday=counts.shift(24),
                             passengers=counts)).dropna()


def forecast(counts):
    data = lag_table(counts)
    train, test = data.iloc[:-168], data.iloc[-168:]
    pred = predict_hours(train, test)
    for label, values in [('Yesterday', test.yesterday), ('Forest', pred)]:
        print(label, 'MAE', round(mean_absolute_error(test.passengers, values), 2))
    return test.assign(forecast=pred)


if __name__ == '__main__':
    print('Synthetic hourly passengers')
    print(forecast(simulate()).head())
