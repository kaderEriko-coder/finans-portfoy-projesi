"""Akilli Portfoy Optimizasyonu - egitim ve analiz amacli prototip.

Bu uygulama yatirim tavsiyesi degildir. Sonuclar, Yahoo Finance verilerinin
kullanilabilirligine ve aciklanan backtest varsayimlarina baglidir.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
import streamlit as st
import yfinance as yf
from pypfopt import EfficientFrontier, HRPOpt, expected_returns, risk_models

# Gecici uyumluluk katmani: PyPortfolioOpt/SciPy surumleri arasindaki farklilik
# bazi ortamlarda bu dahili sabiti bekleyebiliyor. Uzun vadede kutuphane
# surumleri sabitlenerek bu yamaya duyulan ihtiyac ortadan kaldirilmalidir.
if not hasattr(sch, "_LINKAGE_METHODS"):
    sch._LINKAGE_METHODS = {
        "single": 0,
        "complete": 1,
        "average": 2,
        "weighted": 3,
        "centroid": 4,
        "median": 5,
        "ward": 6,
    }

st.set_page_config(page_title="Akilli Portfoy Analizi", page_icon="📊", layout="wide")
st.title("Akilli Portfoy Optimizasyonu ve Risk Analizi")
st.caption("Altin, gumus ve Bitcoin | Markowitz, HRP ve esit agirlikli kiyaslama")
st.info(
    "Bu uygulama egitim ve analiz amacli bir prototiptir; yatirim tavsiyesi vermez. "
    "Gecmis performans gelecekteki performansi garanti etmez."
)

TICKERS = ["GC=F", "SI=F", "BTC-USD"]
TICKER_NAMES = {"GC=F": "Altin", "SI=F": "Gumus", "BTC-USD": "Bitcoin"}
DATA_START = "2023-11-01"
TRAIN_FRACTION = 2 / 3
REBALANCE_EVERY = 21

st.sidebar.header("Analiz ayarlari")
budget = st.sidebar.number_input(
    "Baslangic sermayesi (USD)", min_value=100.0, value=10000.0, step=500.0
)
commission_pct = st.sidebar.slider(
    "Islem komisyonu (%)", min_value=0.0, max_value=1.0, value=0.2, step=0.05
)
commission_rate = commission_pct / 100.0


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_prices():
    """Indirilen fiyat serilerini ortak tarihlerde hizalar ve eksikleri temizler."""
    raw = yf.download(
        TICKERS,
        start=DATA_START,
        progress=False,
        auto_adjust=False,
        group_by="column",
        threads=True,
    )
    if raw is None or raw.empty:
        raise ValueError("Veri saglayicidan fiyat verisi alinamadi.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"].copy()
        elif "Close" in raw.columns.get_level_values(1):
            prices = raw.xs("Close", axis=1, level=1).copy()
        else:
            raise ValueError("Indirilen veride kapanis fiyatlari bulunamadi.")
    else:
        if "Close" not in raw.columns:
            raise ValueError("Indirilen veride Close sutunu bulunamadi.")
        prices = raw[["Close"]].copy()
        if len(TICKERS) == 1:
            prices.columns = TICKERS

    missing = [ticker for ticker in TICKERS if ticker not in prices.columns]
    if missing:
        raise ValueError("Eksik varlik verisi: " + ", ".join(missing))

    prices = prices[TICKERS].rename(columns=TICKER_NAMES)
    prices = prices.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(prices) < 250:
        raise ValueError(
            f"Analiz icin yeterli ortak fiyat gozlemi yok: {len(prices)} satir bulundu."
        )
    return prices


try:
    prices = fetch_prices()
except Exception as exc:
    st.error(f"Fiyat verisi alinamadi veya dogrulanamadi: {exc}")
    st.stop()

# Tum getirileri once hesaplayip tarih sinirinda ayirmak, ilk test gununun
# bir onceki egitim gunu kapanisina gore getirisinin kaybolmasini engeller.
all_returns = prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
split_pos = int(len(prices) * TRAIN_FRACTION)
if split_pos < 2 or split_pos >= len(prices):
    st.error("Egitim/test ayrimi icin yeterli veri bulunmuyor.")
    st.stop()

test_start_date = prices.index[split_pos]
previous_date = prices.index[split_pos - 1]
train_prices = prices.iloc[:split_pos]
train_returns = all_returns.loc[all_returns.index < test_start_date]
test_returns = all_returns.loc[all_returns.index >= test_start_date]

if train_returns.empty or test_returns.empty:
    st.error("Egitim veya test doneminde getiri gozlemi bulunamadi.")
    st.stop()

# 1. Markowitz: once maksimum Sharpe; cozum basarisizsa minimum varyans.
try:
    mu = expected_returns.mean_historical_return(train_prices, frequency=252)
    cov = risk_models.sample_cov(train_prices, frequency=252)
except Exception as exc:
    st.error(f"Markowitz icin beklenen getiri veya kovaryans matrisi hesaplanamadi: {exc}")
    st.stop()

markowitz_method = "Maksimum Sharpe"
try:
    ef = EfficientFrontier(mu, cov, weight_bounds=(0, 1))
    ef.max_sharpe(risk_free_rate=0.0)
    markowitz_weights = ef.clean_weights()
except Exception as first_error:
    warnings.warn(
        f"Maksimum Sharpe optimizasyonu basarisiz; minimum varyans deneniyor: {first_error}"
    )
    markowitz_method = "Minimum varyans (yedek cozum)"
    try:
        ef = EfficientFrontier(mu, cov, weight_bounds=(0, 1))
        ef.min_volatility()
        markowitz_weights = ef.clean_weights()
    except Exception as second_error:
        st.error(f"Markowitz optimizasyonu basarisiz: {second_error}")
        st.stop()

# 2. Hiyerarsik Risk Paritesi (HRP).
try:
    hrp_model = HRPOpt(train_returns)
    hrp_model.optimize()
    hrp_weights = hrp_model.clean_weights()
except Exception as exc:
    st.error(f"HRP optimizasyonu basarisiz; sonuc uydurulmadan analiz durduruldu: {exc}")
    st.stop()

# 3. Esit agirlikli 1/N kiyaslama portfoyu.
equal_weights = {name: 1.0 / len(prices.columns) for name in prices.columns}


def simulate_portfolio(returns, weights, fee_rate, initial_capital, initial_date):
    """Hedef agirliklari, 21 getiri gozleminde bir rebalansla test eder.

    Komisyon, ilk alimda ve yeniden dengelemede toplam mutlak agirlik degisimi
    (alis + satis devir hacmi yaklasimi) uzerinden uygulanir.
    """
    target = np.array([float(weights.get(col, 0.0)) for col in returns.columns], dtype=float)
    if not np.isfinite(target).all() or target.sum() <= 0:
        raise ValueError("Portfoy agirliklari gecerli degil.")
    target = target / target.sum()

    value = float(initial_capital) * (1.0 - fee_rate)
    total_fees = float(initial_capital) * fee_rate
    current_weights = target.copy()
    values = [value]  # ilk alim komisyonundan sonraki baslangic degeri

    for i, (_, row) in enumerate(returns.iterrows()):
        daily_returns = row.to_numpy(dtype=float)
        if not np.isfinite(daily_returns).all():
            raise ValueError("Test getirilerinde sayisal olmayan veya sonsuz deger bulundu.")

        portfolio_return = float(np.dot(current_weights, daily_returns))
        value *= 1.0 + portfolio_return

        # Getiri sonrasi varlik agirliklarinin dogal olarak nasil kaydigini hesapla.
        drifted_values = current_weights * (1.0 + daily_returns)
        drifted_total = float(drifted_values.sum())
        if not np.isfinite(drifted_total) or drifted_total <= 0:
            raise ValueError("Portfoy degeri gecerli olmayan bir duruma geldi.")
        current_weights = drifted_values / drifted_total

        if (i + 1) % REBALANCE_EVERY == 0:
            turnover = float(np.abs(current_weights - target).sum())
            transaction_cost = value * turnover * fee_rate
            value -= transaction_cost
            total_fees += transaction_cost
            current_weights = target.copy()

        values.append(value)

    index = pd.DatetimeIndex([initial_date]).append(pd.DatetimeIndex(returns.index))
    equity = pd.Series(values, index=index, name="Portfoy degeri (USD)")
    daily_net_returns = equity.pct_change().dropna()

    # Drawdown yoluna ilk yatirilan sermayeyi de ekle; ilk alim komisyonu da
    # en buyuk dusus hesabinda gorunsun. CVaR ise gunluk net portfoy getirileriyle hesaplanir.
    drawdown_path = np.concatenate(([float(initial_capital)], equity.to_numpy(dtype=float)))
    running_peaks = np.maximum.accumulate(drawdown_path)
    drawdowns = (drawdown_path - running_peaks) / running_peaks
    max_drawdown_pct = float(np.min(drawdowns) * 100.0)

    if daily_net_returns.empty:
        cvar_pct = float("nan")
    else:
        q05 = float(daily_net_returns.quantile(0.05))
        tail = daily_net_returns[daily_net_returns <= q05]
        cvar_pct = float(tail.mean() * 100.0) if not tail.empty else float(q05 * 100.0)

    ending_value = float(equity.iloc[-1])
    summary = {
        "Net son deger (USD)": round(ending_value, 2),
        "Net toplam getiri (%)": round((ending_value / float(initial_capital) - 1.0) * 100.0, 2),
        "Toplam komisyon (USD)": round(total_fees, 2),
        "Maksimum dusus (%)": round(max_drawdown_pct, 2),
        "CVaR %95 gunluk getiri (%)": round(cvar_pct, 2) if np.isfinite(cvar_pct) else np.nan,
    }
    return summary, equity


try:
    markowitz_summary, markowitz_curve = simulate_portfolio(
        test_returns, markowitz_weights, commission_rate, budget, previous_date
    )
    hrp_summary, hrp_curve = simulate_portfolio(
        test_returns, hrp_weights, commission_rate, budget, previous_date
    )
    equal_summary, equal_curve = simulate_portfolio(
        test_returns, equal_weights, commission_rate, budget, previous_date
    )
except Exception as exc:
    st.error(f"Portfoy testi hesaplanamadi: {exc}")
    st.stop()

# Deney kosullarini raporda aynen kullanabilmek icin tarihleri acik goster.
col_a, col_b, col_c = st.columns(3)
col_a.metric("Ortak fiyat gozlemi", f"{len(prices):,}")
col_b.metric("Egitim donemi", f"{prices.index[0]:%d.%m.%Y} – {train_prices.index[-1]:%d.%m.%Y}")
col_c.metric("Test donemi", f"{test_returns.index[0]:%d.%m.%Y} – {test_returns.index[-1]:%d.%m.%Y}")
st.caption(
    f"Veri baslangici: {DATA_START}. Test ayrimi kronolojiktir (%{(1-TRAIN_FRACTION)*100:.1f} test). "
    f"Yeniden dengeleme her {REBALANCE_EVERY} test getiri gozleminde yapilir. "
    "Varliklar, uc fiyat serisinin ortak tarihlerinde degerlendirilir."
)

st.subheader(f"{budget:,.2f} USD baslangic sermayesi icin hedef dagilimlar")
weight_table = pd.DataFrame(
    {
        "Varlik": prices.columns,
        "Markowitz (%)": [100 * markowitz_weights.get(col, 0.0) for col in prices.columns],
        "HRP (%)": [100 * hrp_weights.get(col, 0.0) for col in prices.columns],
        "Esit agirlikli 1/N (%)": [100 * equal_weights[col] for col in prices.columns],
    }
).set_index("Varlik")
st.dataframe(weight_table.style.format("{:.2f}"), use_container_width=True)
st.caption(f"Markowitz cozum yontemi: {markowitz_method}.")

st.subheader("Orneklem disi test sonuclari")
results = pd.DataFrame(
    {
        "Esit agirlikli 1/N": equal_summary,
        "Markowitz": markowitz_summary,
        "HRP": hrp_summary,
    }
)
st.dataframe(results, use_container_width=True)
st.caption(
    "CVaR %95, test donemindeki en dusuk yuzde 5'lik gunluk net portfoy getirilerinin ortalamasidir. "
    "Negatif deger kaybi ifade eder. Komisyon varsayimi, ilk alim ve yeniden dengeleme islemleri icin uygulanir."
)

st.subheader("Test donemi portfoy degeri")
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(equal_curve.index, equal_curve.values, label="Esit agirlikli 1/N", linestyle="--")
ax.plot(markowitz_curve.index, markowitz_curve.values, label="Markowitz", linewidth=2)
ax.plot(hrp_curve.index, hrp_curve.values, label="HRP", linewidth=2)
ax.set_ylabel("Portfoy degeri (USD)")
ax.set_xlabel("Tarih")
ax.grid(alpha=0.3)
ax.legend()
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

best_strategy = max(
    [("Esit agirlikli 1/N", equal_summary), ("Markowitz", markowitz_summary), ("HRP", hrp_summary)],
    key=lambda item: item[1]["Net son deger (USD)"],
)[0]
st.subheader("Sonuclarin kisa yorumu")
st.write(
    f"Secilen komisyon oraninda ({commission_pct:.2f}%), test donemi sonunda en yuksek net portfoy "
    f"degerine ulasan strateji **{best_strategy}** olmustur. Bu sonuc yalnizca secilen varliklar, "
    "tarih araligi ve test varsayimlari icin gecerlidir; tek basina gelecekteki performans gostergesi degildir."
)

st.subheader("Yontem notlari ve sinirliliklar")
st.markdown(
    "- Fiyat verileri Yahoo Finance uzerinden alinir ve saatlik onbellekte tutulur.\n"
    "- Veriler uc varligin ortak tarihlerine gore hizalanir; bu nedenle Bitcoin'in hafta sonu getirileri "
    "ortak islem takvimine dahil edilmez.\n"
    "- Model agirliklari egitim doneminde hesaplanir ve test doneminde sabit hedef agirliklar kullanilir.\n"
    "- Test doneminde agirliklar her 21 getiri gozleminde hedef dagilima geri cekilir; hedef agirliklar "
    "test donemi icinde yeniden optimize edilmez.\n"
    "- Alis-satis makasi, piyasa etkisi/kayma, vergiler ve fonlama maliyetleri modellenmemistir.\n"
    "- Sonuclar veri saglayicisindaki duzeltmelere ve kutuphane surumlerine gore degisebilir."
)
