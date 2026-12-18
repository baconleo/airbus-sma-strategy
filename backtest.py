import pandas as pd

import numpy as np

def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    df=df.copy()
    df["asset_return"]=df["close"].pct_change().fillna(0.0)
    df["strategy_return"]=df["asset_return"]*df["position"]
    return df


def add_equity_curve(df: pd.DataFrame, initial_capital: float = 1.0) -> pd.DataFrame:
    df=df.copy()
    df["strategy_equity"]=(1+df["strategy_return"]).cumprod()*initial_capital
    df["buy_and_hold_equity"]=(1+df["asset_return"]).cumprod()*initial_capital
    return df


def summarize_performance(df: pd.DataFrame) -> dict[str, np.float64] :
    return{"strategy_total_return": round(((df["strategy_equity"].iloc[-1]/df["strategy_equity"].iloc[0])-1),4),
         "buy_and_hold_total_return": round(((df["buy_and_hold_equity"].iloc[-1]/df["buy_and_hold_equity"].iloc[0]-1)),4),
         "time_in_market": round(df["position"].mean(),4),
         "max_drawdown": round(((df["strategy_equity"])/df["strategy_equity"].cummax()-1).min(),4),
         "annualized_volatility": round(df["strategy_return"].std()*np.sqrt(252),4),
         "sharpe_ratio": round((df["strategy_return"].mean()*252)/(df["strategy_return"].std()*np.sqrt(252)),4) if (df["strategy_return"].std()*np.sqrt(252))>0 else np.nan,
         "position_changes": df["position"].diff().abs().fillna(0).sum()
    }
if __name__=="__main__":
    from data import clean_prices,fetch_prices
    from signals import add_moving_averages,add_positions
    dico = summarize_performance(add_equity_curve(add_returns(add_positions(add_moving_averages(clean_prices(fetch_prices("AIR.PA",start="2020-01-01",end="2026-12-01"))))),100))
    print(dico)



