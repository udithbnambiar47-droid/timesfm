# Apple (AAPL) sample data

Daily closing prices in USD, 1 October to 29 December 2026, oldest first.

Source: [MetaCap daily price table](https://metacap.si/stocks/aapl/history/). Check against your broker or the exchange before relying on it.

## Data

```
330.32,333.69,332.89,333.63,336.67,340.42,336.64,340.97,341.27,342.96,
342.00,343.46,342.94,339.50,343.99,348.22,347.73,343.91,347.10,343.83,
348.91,344.63,338.32,331.90,349.51,344.17,342.37,350.69,348.51,355.63,
354.88,356.27,352.78,351.91,352.45,349.21,342.56,349.08,354.07,355.58,
358.54,354.00,351.19,350.95,346.85,345.87,349.46,354.05,352.27,341.43,
338.65,332.67,327.68,326.57,328.73,337.76,342.01,341.54,342.43,345.67,
343.76,343.40
```

## How to use

1. Paste the numbers into the app.
2. Set **Steps ahead** to `10`.
3. Click **Forecast**.

## Test the accuracy

1. Remove the last 10 numbers.
2. Forecast 10 steps.
3. Compare the result with the removed numbers.
4. Compare it with simply repeating the last remaining price.

> This is a demo, not trading advice. The model sees only past prices, not earnings or news.
