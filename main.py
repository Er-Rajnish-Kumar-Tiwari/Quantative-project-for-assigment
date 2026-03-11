import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

stocks = ["AAPL", "MSFT", "TSLA"]

data = {}

# -------------------------
# PART 1 DATA EXTRACTION
# -------------------------

for stock in stocks:
    df = yf.download(stock, period="3y")
    df.to_csv(f"{stock}.csv")
    data[stock] = df

# -------------------------
# PART 2 CLEANING
# -------------------------

for stock in stocks:
    df = data[stock]

    df.index = pd.to_datetime(df.index)

    df = df.drop_duplicates()

    df = df.dropna()

    data[stock] = df

# -------------------------
# PART 3 FEATURE ENGINEERING
# -------------------------

for stock in stocks:

    df = data[stock]

    df["Daily Return"] = df["Close"].pct_change()

    df["Log Return"] = np.log(df["Close"] / df["Close"].shift(1))

    df["MA20"] = df["Close"].rolling(20).mean()

    df["MA50"] = df["Close"].rolling(50).mean()

    df["Volatility"] = df["Daily Return"].rolling(30).std()

    data[stock] = df

# -------------------------
# PART 4 ANALYTICS
# -------------------------

returns = pd.DataFrame()

for stock in stocks:

    df = data[stock]

    mean_return = df["Daily Return"].mean()

    std_return = df["Daily Return"].std()

    annual_vol = std_return * np.sqrt(252)

    print(f"\n{stock} Statistics")
    print("Mean Daily Return:", mean_return)
    print("Std Dev:", std_return)
    print("Annual Volatility:", annual_vol)

    returns[stock] = df["Daily Return"]

# Correlation Matrix
corr = returns.corr()

print("\nCorrelation Matrix")
print(corr)

# -------------------------
# PART 5 VISUALIZATION
# -------------------------

# Price History

for stock in stocks:
    plt.figure()
    data[stock]["Close"].plot(title=f"{stock} Price History")
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.show()

# Moving Average Plot

stock = "AAPL"

plt.figure()

data[stock]["Close"].plot(label="Close")
data[stock]["MA20"].plot(label="MA20")
data[stock]["MA50"].plot(label="MA50")

plt.legend()
plt.title("Moving Averages")
plt.show()

# Correlation Heatmap

plt.figure()

sns.heatmap(corr, annot=True)

plt.title("Correlation Heatmap")

plt.show()

# -------------------------
# PART 6 STRATEGY
# -------------------------

df = data["AAPL"]

df["Signal"] = 0

df.loc[df["MA20"] > df["MA50"], "Signal"] = 1

df["Strategy Return"] = df["Signal"].shift(1) * df["Daily Return"]

strategy = (1 + df["Strategy Return"]).cumprod()

buy_hold = (1 + df["Daily Return"]).cumprod()

plt.figure()

strategy.plot(label="Strategy")
buy_hold.plot(label="Buy & Hold")

plt.legend()

plt.title("Strategy vs Buy Hold")

plt.show()