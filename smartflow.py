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


def forecast(counts):
    data = pd.DataFrame(dict(hour=counts.index.hour, day=counts.index.dayofweek,
                             previous=counts.shift(1), yesterday=counts.shift(24),
                             passengers=counts)).dropna()
    train, test = data.iloc[:-168], data.iloc[-168:]
    features = ['hour', 'day', 'previous', 'yesterday']
    model = RandomForestRegressor(n_estimators=80, random_state=42)
    model.fit(train[features], train.passengers)
    pred = model.predict(test[features])
    for label, values in [('Yesterday', test.yesterday), ('Forest', pred)]:
        print(label, 'MAE', round(mean_absolute_error(test.passengers, values), 2))
    return test.assign(forecast=pred)


if __name__ == '__main__':
    print('Synthetic hourly passengers')
    print(forecast(simulate()).head())
