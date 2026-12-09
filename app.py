"""Akıllı Portföy Optimizasyonu ve Risk Analizi.

Bu uygulama eğitim ve analiz amaçlı bir prototiptir; yatırım tavsiyesi değildir.
Sonuçlar veri sağlayıcısına, seçilen döneme ve açıklanan test varsayımlarına bağlıdır.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.cluster.hierarchy as sch
import streamlit as st
import yfinance as yf
from pypfopt import EfficientFrontier, HRPOpt, expected_returns, risk_models

# PyPortfolioOpt ile bazı SciPy sürümleri arasındaki eski uyumluluk farkı.
# Uzun vadede bağımlılık sürümlerini sabitlemek bu yamaya duyulan ihtiyacı azaltır.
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

st.set_page_config(
    page_title="Akıllı Portföy Optimizasyonu",
    page_icon="📊",
    layout="wide",
)

# Arayüz: sade, tutarlı ve masaüstü/mobil ekranda okunabilir bir akademik tasarım.
st.markdown(
    """
    <style>
      .block-container {max-width: 1240px; padding-top: 2rem; padding-bottom: 3rem;}
      .hero {
        padding: 1.35rem 1.55rem; border-radius: 16px; margin-bottom: 1.2rem;
        background: linear-gradient(115deg, rgba(24, 55, 83, .10), rgba(31, 128, 120, .08));
        border: 1px solid rgba(100, 116, 139, .22);
      }
      .hero-kicker {font-size: .76rem; font-weight: 700; letter-spacing: .10em;
        text-transform: none; opacity: .72; margin-bottom: .35rem;}
      .hero-title {font-size: clamp(1.55rem, 3vw, 2.15rem); font-weight: 750;
        line-height: 1.2; margin: 0;}
      .hero-subtitle {font-size: .98rem; opacity: .82; margin-top: .55rem;}
      div[data-testid="stMetric"] {
        background: rgba(128, 128, 128, .055); border: 1px solid rgba(128, 128, 128, .18);
        padding: .85rem 1rem; border-radius: 12px;
      }
      div[data-testid="stMetricLabel"] p {font-size: .82rem;}
      div[data-testid="stDataFrame"] {border: 1px solid rgba(128, 128, 128, .18); border-radius: 10px;}
      h2 {padding-top: .35rem;}
      .section-note {opacity: .76; font-size: .9rem; margin-top: -.45rem;}
      @media (max-width: 700px) {
        .block-container {padding-top: 1rem; padding-left: 1rem; padding-right: 1rem;}
        .hero {padding: 1rem;}
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <div class="hero-kicker" lang="tr">FİNANSAL VERİ ANALİZİ · MATEMATİKSEL MODELLEME</div>
      <div class="hero-title">Akıllı Portföy Optimizasyonu ve Risk Analizi</div>
      <div class="hero-subtitle">
        Altın, gümüş ve Bitcoin varlıklarında Markowitz, Hiyerarşik Risk Paritesi (HRP)
        ve eşit ağırlıklı portföy yaklaşımlarının karşılaştırılması
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.info(
    "Bu uygulama eğitim ve araştırma amacıyla geliştirilmiş bir karar destek prototipidir; "
    "yatırım tavsiyesi değildir. Geçmiş performans gelecekteki performansı garanti etmez."
)

TICKERS = ["GC=F", "SI=F", "BTC-USD"]
TICKER_NAMES = {"GC=F": "Altın", "SI=F": "Gümüş", "BTC-USD": "Bitcoin"}
DATA_START = "2023-11-01"
TRAIN_FRACTION = 2 / 3
REBALANCE_EVERY = 21

st.sidebar.header("Analiz Ayarları")
budget = st.sidebar.number_input(
    "Başlangıç sermayesi (USD)",
    min_value=100.0,
    value=10000.0,
    step=500.0,
    format="%.2f",
)
commission_pct = st.sidebar.slider(
    "İşlem komisyonu (%)",
    min_value=0.0,
    max_value=1.0,
    value=0.2,
    step=0.05,
    format="%.2f",
)
commission_rate = commission_pct / 100.0


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_prices():
    """Fiyat serilerini ortak tarihlerde hizalar ve eksik gözlemleri temizler."""
    raw = yf.download(
        TICKERS,
        start=DATA_START,
        progress=False,
        auto_adjust=False,
        group_by="column",
        threads=True,
    )
    if raw is None or raw.empty:
        raise ValueError("Veri sağlayıcıdan fiyat verisi alınamadı.")

    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            prices = raw["Close"].copy()
        elif "Close" in raw.columns.get_level_values(1):
            prices = raw.xs("Close", axis=1, level=1).copy()
        else:
            raise ValueError("İndirilen veride kapanış fiyatları bulunamadı.")
    else:
        raise ValueError("Birden fazla varlık için beklenen fiyat tablosu alınamadı.")

    missing = [ticker for ticker in TICKERS if ticker not in prices.columns]
    if missing:
        raise ValueError("Eksik varlık verisi: " + ", ".join(missing))

    prices = prices[TICKERS].rename(columns=TICKER_NAMES)
    prices = prices.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if len(prices) < 250:
        raise ValueError(
            f"Analiz için yeterli ortak fiyat gözlemi yok: {len(prices)} satır bulundu."
        )
    return prices


with st.spinner("Piyasa verileri alınıyor ve hazırlanıyor..."):
    try:
        prices = fetch_prices()
    except Exception as exc:
        st.error(f"Fiyat verisi alınamadı veya doğrulanamadı: {exc}")
        st.stop()

# Getirileri ayrımdan önce hesaplamak, test döneminin ilk günündeki getiriyi
# önceki eğitim günü kapanışına göre korur.
all_returns = prices.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
split_pos = int(len(prices) * TRAIN_FRACTION)
if split_pos < 2 or split_pos >= len(prices):
    st.error("Eğitim-test ayrımı için yeterli veri bulunmuyor.")
    st.stop()

test_start_date = prices.index[split_pos]
previous_date = prices.index[split_pos - 1]
train_prices = prices.iloc[:split_pos]
train_returns = all_returns.loc[all_returns.index < test_start_date]
test_returns = all_returns.loc[all_returns.index >= test_start_date]

if train_returns.empty or test_returns.empty:
    st.error("Eğitim veya test döneminde getiri gözlemi bulunamadı.")
    st.stop()

# 1. Markowitz: önce maksimum Sharpe; çözüm başarısızsa minimum varyans.
try:
    mu = expected_returns.mean_historical_return(train_prices, frequency=252)
    cov = risk_models.sample_cov(train_prices, frequency=252)
except Exception as exc:
    st.error(f"Markowitz modeli için beklenen getiri veya kovaryans matrisi hesaplanamadı: {exc}")
    st.stop()

markowitz_method = "Maksimum Sharpe Oranı"
try:
    ef = EfficientFrontier(mu, cov, weight_bounds=(0, 1))
    ef.max_sharpe(risk_free_rate=0.0)
    markowitz_weights = ef.clean_weights()
except Exception as first_error:
    warnings.warn(
        f"Maksimum Sharpe optimizasyonu başarısız; minimum varyans deneniyor: {first_error}"
    )
    markowitz_method = "Minimum Varyans (yedek çözüm)"
    try:
        ef = EfficientFrontier(mu, cov, weight_bounds=(0, 1))
        ef.min_volatility()
        markowitz_weights = ef.clean_weights()
    except Exception as second_error:
        st.error(f"Markowitz optimizasyonu başarısız: {second_error}")
        st.stop()

# 2. Hiyerarşik Risk Paritesi (HRP).
try:
    hrp_model = HRPOpt(train_returns)
    hrp_model.optimize()
    hrp_weights = hrp_model.clean_weights()
except Exception as exc:
    st.error(f"HRP optimizasyonu başarısız; sonuç üretilmeden analiz durduruldu: {exc}")
    st.stop()

# 3. Eşit ağırlıklı 1/N kıyaslama portföyü.
equal_weights = {name: 1.0 / len(prices.columns) for name in prices.columns}


def simulate_portfolio(returns, weights, fee_rate, initial_capital, initial_date):
    """Hedef ağırlıkları, 21 getiri gözleminde bir yeniden dengelemeyle test eder.

    Komisyon; başlangıç alımında ve yeniden dengelemede toplam mutlak ağırlık
    değişimi (alış ve satış hacimlerinin toplamı yaklaşımı) üzerinden uygulanır.
    """
    target = np.array([float(weights.get(col, 0.0)) for col in returns.columns], dtype=float)
    if not np.isfinite(target).all() or target.sum() <= 0:
        raise ValueError("Portföy ağırlıkları geçerli değil.")
    target = target / target.sum()

    value = float(initial_capital) * (1.0 - fee_rate)
    total_fees = float(initial_capital) * fee_rate
    current_weights = target.copy()
    values = [value]

    for i, (_, row) in enumerate(returns.iterrows()):
        daily_returns = row.to_numpy(dtype=float)
        if not np.isfinite(daily_returns).all():
            raise ValueError("Test getirilerinde geçersiz sayısal değer bulundu.")

        value *= 1.0 + float(np.dot(current_weights, daily_returns))
        drifted_values = current_weights * (1.0 + daily_returns)
        drifted_total = float(drifted_values.sum())
        if not np.isfinite(drifted_total) or drifted_total <= 0:
            raise ValueError("Portföy değeri geçersiz bir duruma geldi.")
        current_weights = drifted_values / drifted_total

        if (i + 1) % REBALANCE_EVERY == 0:
            turnover = float(np.abs(current_weights - target).sum())
            transaction_cost = value * turnover * fee_rate
            value -= transaction_cost
            total_fees += transaction_cost
            current_weights = target.copy()

        values.append(value)

    # İlk veri noktası, test döneminden önceki son eğitim günüdür.
    index = pd.DatetimeIndex([initial_date]).append(pd.DatetimeIndex(returns.index))
    equity = pd.Series(values, index=index, name="Portföy değeri (USD)")
    daily_net_returns = equity.pct_change().dropna()

    # Başlangıç sermayesini tepe değerlerine eklemek, ilk alım komisyonunu da
    # maksimum düşüş hesabında görünür kılar.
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
        "Net son değer (USD)": round(ending_value, 2),
        "Net toplam getiri (%)": round((ending_value / float(initial_capital) - 1.0) * 100.0, 2),
        "Toplam komisyon (USD)": round(total_fees, 2),
        "Maksimum düşüş (%)": round(max_drawdown_pct, 2),
        "CVaR %95 günlük getiri (%)": round(cvar_pct, 2) if np.isfinite(cvar_pct) else np.nan,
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
    st.error(f"Portföy testi hesaplanamadı: {exc}")
    st.stop()

# Veri dönemi ve deney tasarımı.
st.subheader("Veri Dönemi ve Eğitim-Test Ayrımı")
st.caption(
    "Fiyat verileri 1 Kasım 2023 tarihinden itibaren alınmıştır. Gözlemler kronolojik sırayla "
    "eğitim ve örneklem dışı test dönemlerine ayrılmıştır."
)
date_col1, date_col2 = st.columns(2)
with date_col1:
    st.metric(
        "Eğitim dönemi",
        f"{train_prices.index[0]:%d.%m.%Y} – {train_prices.index[-1]:%d.%m.%Y}",
        help="Model ağırlıkları bu dönemin verileri kullanılarak hesaplanır.",
    )
with date_col2:
    st.metric(
        "Örneklem dışı test dönemi",
        f"{test_returns.index[0]:%d.%m.%Y} – {prices.index[-1]:%d.%m.%Y}",
        help="Model performansı, eğitim sırasında kullanılmayan bu dönemde değerlendirilir.",
    )
st.caption(
    f"Toplam {len(prices):,} ortak fiyat gözlemi. Eğitim oranı: %{TRAIN_FRACTION * 100:.1f}; "
    f"test oranı: %{(1 - TRAIN_FRACTION) * 100:.1f}. Yeniden dengeleme, test döneminde "
    f"her {REBALANCE_EVERY} getiri gözleminde bir yapılır."
)

st.divider()
st.subheader(f"{budget:,.2f} USD Başlangıç Sermayesi İçin Portföy Dağılımları")
weight_table = pd.DataFrame(
    {
        "Varlık": prices.columns,
        "Markowitz (%)": [100 * markowitz_weights.get(col, 0.0) for col in prices.columns],
        "HRP (%)": [100 * hrp_weights.get(col, 0.0) for col in prices.columns],
        "Eşit ağırlıklı 1/N (%)": [100 * equal_weights[col] for col in prices.columns],
    }
).set_index("Varlık")
st.dataframe(
    weight_table.style.format("{:.2f}"),
    use_container_width=True,
)
st.caption(f"Markowitz çözüm yöntemi: {markowitz_method}. Ağırlıklar eğitim dönemi verilerinden hesaplanmıştır.")

st.divider()
st.subheader("Örneklem Dışı Test Sonuçları")
st.caption(
    f"Başlangıç sermayesi: {budget:,.2f} USD · İşlem komisyonu: %{commission_pct:.2f} · "
    f"Yeniden dengeleme aralığı: {REBALANCE_EVERY} getiri gözlemi"
)
results = pd.DataFrame(
    {
        "Eşit ağırlıklı 1/N": equal_summary,
        "Markowitz": markowitz_summary,
        "HRP": hrp_summary,
    }
)
st.dataframe(results.style.format("{:.2f}"), use_container_width=True)
st.caption(
    "CVaR %95, en düşük yüzde 5'lik günlük net portföy getirilerinin ortalamasıdır. "
    "Negatif değer, günlük kaybı ifade eder. Komisyon; başlangıç alımı ve yeniden dengeleme "
    "işlemleri için modele dâhil edilmiştir."
)

st.divider()
st.subheader("Test Döneminde Portföy Değerinin Seyri")
st.caption("Grafik, üç stratejinin komisyonlar düşüldükten sonraki portföy değerlerini göstermektedir.")
fig, ax = plt.subplots(figsize=(11, 4.8))
ax.plot(equal_curve.index, equal_curve.values, label="Eşit ağırlıklı 1/N", linestyle="--", linewidth=1.8)
ax.plot(markowitz_curve.index, markowitz_curve.values, label="Markowitz", linewidth=2.0)
ax.plot(hrp_curve.index, hrp_curve.values, label="HRP", linewidth=2.0)
ax.set_ylabel("Portföy değeri (USD)")
ax.set_xlabel("Tarih")
ax.grid(alpha=0.25)
ax.legend(frameon=False, ncol=3, loc="best")
fig.tight_layout()
st.pyplot(fig, use_container_width=True)
plt.close(fig)

strategies = {
    "Eşit ağırlıklı 1/N": equal_summary,
    "Markowitz": markowitz_summary,
    "HRP": hrp_summary,
}
best_strategy = max(strategies, key=lambda name: strategies[name]["Net son değer (USD)"])
st.subheader("Kısa Değerlendirme")
st.write(
    f"Seçilen komisyon oranı ve test dönemi varsayımları altında en yüksek net son portföy "
    f"değerine ulaşan strateji **{best_strategy}** olmuştur. Bu bulgu yalnızca incelenen "
    "varlıklar, dönem ve model ayarları için geçerlidir; tek başına gelecekteki performans "
    "hakkında sonuç vermez."
)

with st.expander("Yöntem, varsayımlar ve sınırlılıklar"):
    st.markdown(
        "- Fiyat verileri Yahoo Finance üzerinden alınır ve bir saat süreyle önbelleğe alınır.\n"
        "- Varlıklar ortak tarihler üzerinden hizalanır; bu nedenle Bitcoin'in hafta sonu getirileri "
        "analize dâhil edilmez.\n"
        "- Markowitz ve HRP ağırlıkları eğitim döneminde hesaplanır; test döneminde hedef ağırlıklar "
        "yeniden optimize edilmez.\n"
        "- Portföy, test döneminde her 21 getiri gözleminde hedef ağırlıklara göre yeniden dengelenir.\n"
        "- Alış-satış makası, piyasa etkisi/kayma, vergiler ve fonlama maliyetleri modellenmemiştir.\n"
        "- Sonuçlar veri sağlayıcısındaki düzeltmelere ve yazılım kütüphanelerinin sürümlerine göre değişebilir."
    )

st.caption("Veri kaynağı: Yahoo Finance · Uygulama: Python ve Streamlit · Kullanım amacı: Eğitim ve araştırma")
