"""Generate an SVG report from the seeded demo data."""
import matplotlib.pyplot as plt
from housing import simulate as listings
from smartflow import simulate as traffic, forecast

df = listings()
counts = traffic()
test = forecast(counts).iloc[:48]
plt.rcParams.update({'text.color': '#ecf4ff', 'axes.labelcolor': '#c3d5e6',
                     'xtick.color': '#c3d5e6', 'ytick.color': '#c3d5e6',
                     'axes.facecolor': '#09182c', 'figure.facecolor': '#09182c',
                     'axes.edgecolor': '#344863', 'svg.fonttype': 'none',
                     'svg.hashsalt': 'baku'})
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3), layout='constrained')
mint, violet, gold = '#45e3cb', '#aa97ff', '#ffc779'
for (district, group), color in zip(df.groupby('district'), [mint, violet, gold]):
    a.scatter(group.area_m2, group.price_azn/1000, s=9, alpha=.7, color=color, label=district)
a.set(xlabel='Area (m²)', ylabel='Price (thousand AZN)', title='Housing  /  600 synthetic listings')
b.plot(range(48), test.passengers, color=mint, label='Observed')
b.plot(range(48), test.forecast, color=gold, linestyle='--', label='Forecast')
b.set(xlabel='Hours from start of test week', ylabel='Passengers',
      title='Transit  /  Two simulated days')
for ax in (a, b):
    ax.legend(frameon=False)
    ax.grid(alpha=.1)
fig.savefig('report.svg', metadata={'Date': None})
