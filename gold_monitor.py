"""
╔══════════════════════════════════════════════════════════╗
║           🥇 黄金价格影响因素监测系统                        ║
║  综合监测: 利率/美元/通胀/美债/货币供应/黄金价格趋势           ║
╚══════════════════════════════════════════════════════════╝

运行方式: streamlit run gold_monitor.py
"""

import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from datetime import datetime, timedelta
import numpy as np
import warnings
warnings.filterwarnings("ignore")

# ================================================================
# ⚙️  配置区：在这里填入你的免费 FRED API Key
#     申请地址: https://fred.stlouisfed.org/docs/api/api_key.html
# ================================================================
DEFAULT_FRED_KEY = "6798d25a670ce2d02c007e91e1d35049"

# ================================================================
# 页面设置
# ================================================================
st.set_page_config(
    page_title="黄金价格监测系统",
    page_icon="🥇",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    /* 主背景 */
    .main { background-color: #0e1117; }
    .block-container { padding: 1.5rem 2rem; }

    /* 信号卡片 */
    .signal-card {
        padding: 12px 16px;
        border-radius: 8px;
        margin: 4px 0;
        border-left: 4px solid;
    }
    /* 中国习惯：红色=涨=利好黄金，绿色=跌=压制黄金 */
    .bull  { background: #2a0a0a; border-color: #ff4444; color: #ff4444; }
    .bear  { background: #0a2a0a; border-color: #00cc66; color: #00cc66; }
    .neut  { background: #1a1a1a; border-color: #888888; color: #cccccc; }

    /* 总评框 */
    .verdict-box {
        padding: 20px; border-radius: 12px;
        text-align: center; border: 2px solid;
    }

    /* 隐藏 Streamlit 默认 footer */
    footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ================================================================
# 数据获取层
# ================================================================

@st.cache_data(ttl=1800)  # 30分钟缓存
def fetch_yf(ticker: str, period: str) -> pd.DataFrame | None:
    """Yahoo Finance（无需 API Key，实时数据）"""
    try:
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
        return df if not df.empty else None
    except Exception as e:
        return None


@st.cache_data(ttl=86400)  # 24小时缓存（FRED月度数据）
def fetch_fred(series_id: str, api_key: str, start: str = "2020-01-01") -> pd.Series | None:
    """FRED 美联储经济数据库（需要免费 API Key）"""
    if not api_key or len(api_key) < 10:
        return None
    url = "https://api.stlouisfed.org/fred/series/observations"
    params = {
        "series_id": series_id, "api_key": api_key,
        "file_type": "json", "observation_start": start,
    }
    try:
        r = requests.get(url, params=params, timeout=12)
        data = r.json()
        if "observations" not in data:
            return None
        df = pd.DataFrame(data["observations"])
        df["date"]  = pd.to_datetime(df["date"])
        df["value"] = pd.to_numeric(df["value"], errors="coerce")
        df = df.dropna(subset=["value"]).set_index("date")
        return df["value"]
    except Exception:
        return None


# ================================================================
# 分析工具函数
# ================================================================

def flatten(series: pd.Series | pd.DataFrame) -> pd.Series:
    """确保是一维 Series"""
    if isinstance(series, pd.DataFrame):
        series = series.iloc[:, 0]
    return series.dropna()


def trend(series, short=20, long=60) -> tuple[str, float]:
    """
    综合判断趋势方向
    返回: ('up'|'down'|'neutral', 相对均线的偏离百分比)
    """
    s = flatten(series)
    if len(s) < short:
        return "neutral", 0.0
    ma_s = s.rolling(short).mean().iloc[-1]
    ma_l = s.rolling(min(long, len(s))).mean().iloc[-1]
    cur   = s.iloc[-1]
    # 当前价 vs 短期均线 偏离度
    pct = (cur - ma_s) / ma_s * 100 if ma_s else 0
    # 短均线 vs 长均线 → 判断中期趋势
    if pct > 1.5 and ma_s > ma_l:
        return "up", round(pct, 2)
    elif pct < -1.5 and ma_s < ma_l:
        return "down", round(pct, 2)
    else:
        return "neutral", round(pct, 2)


def cpi_yoy(cpi_series: pd.Series | None) -> pd.Series | None:
    """计算 CPI 同比增速（%）"""
    if cpi_series is None:
        return None
    return cpi_series.pct_change(12) * 100


# ================================================================
# 央行购金模块
# ================================================================

# 静态数据表：世界黄金协会（WGC）公开数据，定期人工更新
# 数据截至 2025年Q1
CB_STATIC = [
    # (国家,          储备吨,    占外储%,  近12月变化吨,  趋势描述)
    ("美国",          8133.5,    72.4,    0.0,   "持平"),
    ("德国",          3352.3,    74.5,    0.0,   "持平"),
    ("意大利",        2451.8,    69.0,    0.0,   "持平"),
    ("法国",          2436.8,    71.1,    0.0,   "持平"),
    ("俄罗斯",        2335.9,    29.5,   +3.1,  "小幅增持"),
    ("中国",          2279.6,     4.9,  +28.5,  "持续增持 🔴"),
    ("瑞士",          1040.0,     7.7,    0.0,   "持平"),
    ("印度",           853.6,    10.1,  +57.5,  "大幅增持 🔴"),
    ("日本",           845.9,     4.3,    0.0,   "持平"),
    ("荷兰",           612.5,    68.2,    0.0,   "持平"),
    ("土耳其",         570.5,    28.4,  +74.8,  "大幅增持 🔴"),
    ("波兰",           391.8,    16.3,  +89.5,  "大幅增持 🔴"),
    ("乌兹别克斯坦",   386.3,    63.2,  +14.2,  "增持"),
    ("哈萨克斯坦",     296.6,    18.0,   -5.3,  "小幅减持"),
    ("欧洲央行",       506.5,     2.3,    0.0,   "持平"),
]
CB_COLUMNS = ["国家/机构", "黄金储备(吨)", "占外储比例%", "近12月变化(吨)", "趋势"]


@st.cache_data(ttl=43200)  # 12小时缓存
def fetch_cb_fred(api_key: str) -> dict:
    """从 FRED 获取全球央行净购金量 + 美国黄金储备历史数据"""
    results = {}
    # 全球央行净购金量（吨/季度）
    net = fetch_fred("CBGOLDNETPURCHASES", api_key, "2010-01-01")
    if net is not None:
        results["全球净购金"] = net
    # 美国黄金储备（百万盎司 → 吨）
    us = fetch_fred("GOLDRESUSG", api_key, "2015-01-01")
    if us is not None:
        results["美国储备"] = us * 31.1035
    return results


def get_cb_signal() -> tuple[str, str, str]:
    """根据静态数据生成央行购金信号"""
    net = sum(r[3] for r in CB_STATIC)
    buyers  = [(r[0], r[3]) for r in CB_STATIC if r[3] > 5]
    buyer_s = "、".join(f"{b[0]}(+{b[1]:.0f}t)" for b in buyers[:4])
    if net > 200:
        return "bull",  f"全球央行净增持 {net:.0f} 吨 → 强烈利好", buyer_s
    elif net > 50:
        return "bull",  f"央行温和净增持 {net:.0f} 吨 → 利好",     buyer_s
    elif net > -50:
        return "neutral", f"央行购金基本持平（净 {net:+.0f} 吨）",  buyer_s
    else:
        return "bear",  f"央行净减持 {abs(net):.0f} 吨 → 压制",    buyer_s


# ================================================================
# 央行宽松政策模块
# ================================================================

# 主要央行 FRED 政策利率序列
EASING_CB_SERIES = {
    "美联储(Fed)":  "FEDFUNDS",           # 联邦基金利率
    "欧洲央行(ECB)": "ECBDFR",            # ECB存款便利利率
    "英国央行(BoE)": "IRSTCB01GBM156N",   # 英国银行利率
    "日本央行(BoJ)": "IRSTCB01JPM156N",   # 日本隔夜拆借利率
}

# 美联储资产负债表（QE检测）
WALCL_SERIES = "WALCL"   # Fed Total Assets (Billions USD)

# 量化宽松（QE）识别：鸽派/鹰派语言词汇
DOVISH_KEYWORDS = [
    "accommodative", "support", "ease", "cut", "stimulus",
    "lower for longer", "patient", "gradual", "flexible",
]
HAWKISH_KEYWORDS = [
    "tighten", "hike", "raise", "restrictive", "above neutral",
    "vigilant", "determined", "resolve",
]


@st.cache_data(ttl=3600)   # 1小时缓存
def fetch_easing_data(api_key: str) -> dict:
    """获取各央行政策利率历史 + Fed资产负债表"""
    result = {}
    for cb_name, series_id in EASING_CB_SERIES.items():
        s = fetch_fred(series_id, api_key, "2018-01-01")
        if s is not None and len(s) >= 6:
            result[cb_name] = s
    # Fed资产负债表（QE/QT）
    walcl = fetch_fred(WALCL_SERIES, api_key, "2018-01-01")
    if walcl is not None:
        result["Fed资产负债表"] = walcl
    return result


def classify_cb_stance(series: pd.Series, window_months: int = 12) -> dict:
    """
    判断单个央行当前货币政策立场
    返回: {stance, cut_from_peak, recent_change, current, peak_12m, label, color}
    """
    s = series.dropna()
    if len(s) < 3:
        return {"stance": "unknown", "label": "数据不足", "color": "#888888",
                "current": None, "cut_from_peak": 0, "recent_change": 0, "peak_12m": None}

    current      = float(s.iloc[-1])
    prev_3m      = float(s.iloc[-min(3, len(s)-1)])    # 3个月前
    recent_chg   = current - prev_3m                    # 近3个月变化

    # 取12个月内的峰值（判断是否在降息周期）
    cutoff = s.index[-1] - pd.DateOffset(months=window_months)
    peak_12m = float(s[s.index >= cutoff].max())
    cut_from_peak = peak_12m - current                  # 从峰值下降多少

    # 分类
    if cut_from_peak >= 1.5:
        stance, label, color = "aggressive_easing", f"激进宽松 ▼{cut_from_peak:.2f}%", "#FF4444"
    elif cut_from_peak >= 0.25:
        stance, label, color = "easing",             f"降息周期 ▼{cut_from_peak:.2f}%", "#FF8844"
    elif cut_from_peak < -0.5:
        stance, label, color = "tightening",         f"加息周期 ▲{abs(cut_from_peak):.2f}%", "#00CC66"
    else:
        # 再看近3个月有没有微小变化
        if recent_chg <= -0.10:
            stance, label, color = "easing",    f"轻微降息 ▼{abs(recent_chg):.2f}%", "#FFAA44"
        elif recent_chg >= 0.10:
            stance, label, color = "tightening",f"轻微加息 ▲{recent_chg:.2f}%",       "#88CC44"
        else:
            stance, label, color = "neutral",   f"按兵不动 {current:.2f}%",            "#888888"

    return {
        "stance": stance, "label": label, "color": color,
        "current": current, "cut_from_peak": cut_from_peak,
        "recent_change": recent_chg, "peak_12m": peak_12m,
    }


def analyze_easing_signals(easing_data: dict) -> dict:
    """
    分析全球主要央行宽松程度，生成综合信号
    返回:
      {
        cb_stances:    {cb_name: stance_dict},
        easing_count:  int,       # 宽松的央行数
        tighten_count: int,       # 收紧的央行数
        global_signal: 'bull'|'bear'|'neutral',
        global_desc:   str,
        qe_active:     bool,      # Fed是否在扩表
        qe_change_pct: float,     # Fed资产负债表6个月变化%
      }
    """
    stances      = {}
    easing_count = 0
    tighten_count= 0

    for cb_name, series_id in EASING_CB_SERIES.items():
        if cb_name in easing_data:
            st_info = classify_cb_stance(easing_data[cb_name])
            stances[cb_name] = st_info
            if st_info["stance"] in ("easing", "aggressive_easing"):
                easing_count += 1
            elif st_info["stance"] == "tightening":
                tighten_count += 1

    # QE检测（Fed资产负债表）
    qe_active    = False
    qe_change_pct= 0.0
    if "Fed资产负债表" in easing_data:
        walcl = easing_data["Fed资产负债表"].dropna()
        if len(walcl) >= 26:    # 约6个月
            v_now  = float(walcl.iloc[-1])
            v_6m   = float(walcl.iloc[-26])
            qe_change_pct = (v_now - v_6m) / v_6m * 100
            qe_active = qe_change_pct > 3.0   # 6个月扩张超3%认为在QE

    # 综合信号
    total_cbs = len([k for k in EASING_CB_SERIES if k in easing_data])

    if qe_active and easing_count >= 2:
        signal, desc = "bull", f"QE扩表 + {easing_count}家央行降息 → 全球货币大放水，黄金强烈利好"
    elif easing_count >= 3:
        signal, desc = "bull", f"{easing_count}/{total_cbs}家主要央行处于降息周期 → 全球同步宽松，极强利好"
    elif easing_count >= 2:
        signal, desc = "bull", f"{easing_count}/{total_cbs}家央行降息（含Fed/ECB） → 宽松共振，利好黄金"
    elif easing_count == 1:
        signal, desc = "bull", f"{easing_count}/{total_cbs}家央行降息 → 温和利好黄金"
    elif tighten_count >= 3:
        signal, desc = "bear", f"{tighten_count}/{total_cbs}家央行处于加息周期 → 全球收紧，明显压制黄金"
    elif tighten_count >= 2:
        signal, desc = "bear", f"{tighten_count}/{total_cbs}家央行加息 → 利率上升，压制黄金"
    elif tighten_count == 1:
        signal, desc = "neutral", f"仅{tighten_count}家央行收紧，其余观望 → 中性"
    else:
        signal, desc = "neutral", "主要央行均按兵不动 → 对黄金中性"

    if qe_active and signal != "bull":
        signal = "bull"
        desc = f"Fed资产负债表扩张{qe_change_pct:+.1f}%（QE） → 货币扩张利好黄金"

    return {
        "cb_stances": stances, "easing_count": easing_count,
        "tighten_count": tighten_count, "global_signal": signal,
        "global_desc": desc, "qe_active": qe_active,
        "qe_change_pct": qe_change_pct,
    }


def chart_global_rates(easing_data: dict) -> go.Figure:
    """主要央行政策利率走势对比图"""
    # 颜色分配
    cb_colors = {
        "美联储(Fed)":    "#FF4444",
        "欧洲央行(ECB)":  "#4488FF",
        "英国央行(BoE)":  "#FFAA00",
        "日本央行(BoJ)":  "#AA44FF",
    }
    fig = go.Figure()
    has_data = False
    for cb_name, color in cb_colors.items():
        if cb_name in easing_data:
            s = easing_data[cb_name].dropna()
            fig.add_trace(go.Scatter(
                x=s.index, y=s.values, name=cb_name,
                line=dict(color=color, width=2.2),
                hovertemplate=f"<b>{cb_name}</b><br>%{{x|%Y-%m}}: %{{y:.2f}}%<extra></extra>",
            ))
            has_data = True

    if not has_data:
        fig.add_annotation(text="需要 FRED API Key 获取央行利率数据",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="white"))
    else:
        fig.add_hline(y=0, line_dash="dot", line_color="white",
                      opacity=0.4, annotation_text="零利率", annotation_position="right")

    fig.update_layout(
        title="🌐 主要央行政策利率走势（2018年至今）",
        yaxis_title="政策利率 (%)",
        template=DARK, height=400, hovermode="x unified",
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def chart_fed_balance_sheet(easing_data: dict) -> go.Figure:
    """美联储资产负债表（QE/QT指示器）"""
    fig = go.Figure()
    if "Fed资产负债表" not in easing_data:
        fig.add_annotation(text="需要 FRED API Key 获取数据",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="white"))
        fig.update_layout(template=DARK, height=340)
        return fig

    s = easing_data["Fed资产负债表"].dropna()
    # 6个月均线用于判断趋势
    ma26 = s.rolling(26).mean()
    # 给不同阶段着色
    fig.add_trace(go.Scatter(
        x=s.index, y=s.values,
        name="Fed总资产（十亿$）",
        fill="tozeroy",
        fillcolor="rgba(255,215,0,0.10)",
        line=dict(color=GOLD_COLOR, width=2),
    ))
    fig.add_trace(go.Scatter(
        x=ma26.index, y=ma26.values,
        name="26周均线",
        line=dict(color="#FF4444", width=1.5, dash="dash"),
    ))

    # 标注重大QE事件
    annotations = [
        ("2020-03-15", "COVID QE", 8500),
        ("2022-06-01", "QT开始", 8900),
        ("2023-03-01", "SVB危机", 8400),
    ]
    for date_str, text, y_pos in annotations:
        try:
            fig.add_annotation(
                x=pd.Timestamp(date_str), y=y_pos,
                text=text, showarrow=True, arrowhead=2,
                font=dict(color="#FFFFFF", size=11),
                arrowcolor="#AAAAAA",
            )
        except Exception:
            pass

    fig.update_layout(
        title="🏦 美联储资产负债表（扩张=QE=利好黄金，收缩=QT=压制黄金）",
        yaxis_title="总资产（十亿美元）",
        template=DARK, height=360,
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def chart_easing_heatmap(result: dict) -> go.Figure:
    """央行宽松程度热力图"""
    stances = result.get("cb_stances", {})
    if not stances:
        fig = go.Figure()
        fig.add_annotation(text="需要 FRED API Key",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="white"))
        fig.update_layout(template=DARK, height=240)
        return fig

    cb_names     = list(stances.keys())
    cut_vals     = [max(stances[k]["cut_from_peak"], -2.0) for k in cb_names]  # 从峰值降幅
    current_vals = [stances[k]["current"] or 0.0 for k in cb_names]
    labels       = [stances[k]["label"] for k in cb_names]
    colors       = [stances[k]["color"] for k in cb_names]

    fig = go.Figure()
    # 当前利率（背景柱）
    fig.add_trace(go.Bar(
        name="当前利率 (%)",
        x=cb_names, y=current_vals,
        marker_color=colors, opacity=0.85,
        text=[f"{v:.2f}%" for v in current_vals],
        textposition="outside",
    ))
    fig.add_trace(go.Scatter(
        name="距峰值降幅",
        x=cb_names, y=cut_vals,
        mode="markers+text",
        marker=dict(size=14, color="#FFD700", symbol="diamond"),
        text=[f"▼{v:.2f}%" if v > 0 else "→" for v in cut_vals],
        textposition="top center",
        yaxis="y2",
    ))

    fig.update_layout(
        title="📊 主要央行当前利率 & 距峰值降幅",
        yaxis=dict(title="当前利率 (%)"),
        yaxis2=dict(title="距峰值降幅 (%)", overlaying="y", side="right"),
        template=DARK, height=380,
        legend=dict(orientation="h", y=-0.15),
        bargap=0.35,
    )
    return fig


def chart_cb_netbuy(cb_data: dict) -> go.Figure:
    """全球央行净购金量趋势图"""
    fig = go.Figure()
    if "全球净购金" in cb_data:
        s = cb_data["全球净购金"].dropna()
        colors = ["#FF4444" if v > 0 else "#00CC66" for v in s.values]
        fig.add_trace(go.Bar(x=s.index, y=s.values,
            marker_color=colors, name="净购金量(吨/季度)"))
        ma4 = s.rolling(4).mean()
        fig.add_trace(go.Scatter(x=ma4.index, y=ma4.values,
            name="4季移动均线", line=dict(color=GOLD_COLOR, width=2, dash="dash")))
        fig.add_hline(y=0, line_color="white", line_width=1)
    else:
        fig.add_annotation(text="需要 FRED API Key 获取全球央行购金数据",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="white"))
    fig.update_layout(title="🌍 全球央行黄金净购买量（吨/季度）",
        yaxis_title="净购金量（吨）", template=DARK, height=360,
        legend=dict(orientation="h", y=-0.15))
    return fig


# ================================================================
# 核心信号引擎
# ================================================================

def build_signals(
    gold_tr, dxy_tr, tnx_val, fed_val, cpi_val, m2_tr, sp500_tr,
    cb_direction="neutral", easing_signal="neutral"
) -> tuple[list[dict], int, int]:
    """
    生成黄金多空信号列表
    返回: (signals列表, 总分, 最大分)
    """
    signals = []
    score = 0
    max_s = 0

    def add(name, value_str, impact_str, reason, direction, weight=1):
        nonlocal score, max_s
        max_s += weight
        pts = weight if direction == "bull" else (-weight if direction == "bear" else 0)
        score += pts
        # 中国习惯：红色=涨=利好黄金，绿色=跌=压制黄金
        icon = "🔴" if direction == "bull" else ("🟢" if direction == "bear" else "⚪")
        arrow = "↑" if direction == "bull" else ("↓" if direction == "bear" else "→")
        signals.append({
            "icon": icon, "name": name,
            "value": value_str, "impact": f"{arrow} {impact_str}",
            "reason": reason, "direction": direction, "pts": pts,
        })

    # ── 1. 美联储利率水平 ──────────────────────────────────
    if fed_val is not None:
        if fed_val <= 2.0:
            add("美联储基准利率", f"{fed_val:.2f}%（极低）",
                "强烈利好黄金",
                "超低利率 → 存款/债券回报几乎为零 → 资金大量涌入黄金",
                "bull", weight=2)
        elif fed_val <= 3.5:
            add("美联储基准利率", f"{fed_val:.2f}%（低）",
                "利好黄金",
                "低利率环境 → 持有黄金机会成本低 → 黄金需求上升",
                "bull", weight=1)
        elif fed_val <= 5.0:
            add("美联储基准利率", f"{fed_val:.2f}%（中偏高）",
                "轻微压制黄金",
                "较高利率 → 存款/国债有吸引力 → 黄金相对不利",
                "bear", weight=1)
        else:
            add("美联储基准利率", f"{fed_val:.2f}%（高位）",
                "明显压制黄金",
                "高利率 → 无息黄金竞争力大幅下降 → 资金流出",
                "bear", weight=2)

    # ── 2. 实际利率（名义利率 - 通胀）──────────────────────
    if fed_val is not None and cpi_val is not None:
        real = fed_val - cpi_val
        if real < 0:
            add("实际利率", f"{real:.2f}%（⚠️ 负利率）",
                "🔥 极强利好黄金",
                f"名义利率{fed_val:.1f}% < 通胀{cpi_val:.1f}% → 存钱实际亏损 → 黄金是唯一不亏的选择",
                "bull", weight=3)
        elif real < 1.5:
            add("实际利率", f"{real:.2f}%（低）",
                "利好黄金",
                "低实际回报率 → 持有黄金相对有吸引力",
                "bull", weight=1)
        elif real < 3.0:
            add("实际利率", f"{real:.2f}%（中性偏高）",
                "轻微压制黄金",
                "实际回报尚可 → 黄金需求有限压力",
                "bear", weight=1)
        else:
            add("实际利率", f"{real:.2f}%（高）",
                "明显压制黄金",
                "高实际回报 → 黄金零息劣势明显 → 资金回流债券",
                "bear", weight=2)

    # ── 3. 美元指数趋势 ─────────────────────────────────────
    d, dpct = dxy_tr
    if d == "down":
        add("美元指数(DXY)趋势", f"走弱 ({dpct:+.1f}%)",
            "利好黄金",
            "美元贬值 → 同样的黄金需要更多美元 → 金价上升（计价效应）"
            " + 其他货币购买力增加 → 全球黄金需求上升",
            "bull", weight=2)
    elif d == "up":
        add("美元指数(DXY)趋势", f"走强 ({dpct:+.1f}%)",
            "压制黄金",
            "美元升值 → 黄金用其他货币计价变贵 → 全球需求下降"
            " + 美元资产吸引力上升 → 资金离开黄金",
            "bear", weight=2)
    else:
        add("美元指数(DXY)趋势", "横盘震荡", "中性",
            "美元无明确方向，对黄金价格中性", "neutral", weight=0)

    # ── 4. 10年期美债收益率 ──────────────────────────────────
    if tnx_val is not None:
        if tnx_val < 3.0:
            add("10年美债收益率", f"{tnx_val:.2f}%（极低）",
                "强烈利好黄金",
                "债券回报低 → 大量资金离开债券市场 → 寻求黄金替代",
                "bull", weight=2)
        elif tnx_val < 4.0:
            add("10年美债收益率", f"{tnx_val:.2f}%（适中）",
                "温和利好黄金",
                "债券回报一般 → 黄金相对有吸引力",
                "bull", weight=1)
        elif tnx_val < 5.0:
            add("10年美债收益率", f"{tnx_val:.2f}%（偏高）",
                "轻微压制黄金",
                "债券回报提升 → 黄金竞争力减弱",
                "bear", weight=1)
        else:
            add("10年美债收益率", f"{tnx_val:.2f}%（高位）",
                "明显压制黄金",
                "高债券收益率 → 无息黄金吸引力大降 → 资金转移",
                "bear", weight=2)

    # ── 5. CPI 通胀率 ────────────────────────────────────────
    if cpi_val is not None:
        if cpi_val > 5.0:
            add("CPI通胀率(同比)", f"{cpi_val:.1f}%（高通胀）",
                "🔥 强烈利好黄金",
                "货币购买力快速蒸发 → 黄金成为最佳保值手段"
                " → 全民抢购黄金对抗贬值",
                "bull", weight=3)
        elif cpi_val > 3.0:
            add("CPI通胀率(同比)", f"{cpi_val:.1f}%（通胀偏高）",
                "利好黄金",
                "通胀超目标 → 货币贬值担忧 → 黄金避险需求上升",
                "bull", weight=2)
        elif cpi_val > 2.0:
            add("CPI通胀率(同比)", f"{cpi_val:.1f}%（温和通胀）",
                "中性偏多",
                "通胀温和可控 → 黄金保值需求有但不强烈",
                "bull", weight=1)
        elif cpi_val >= 0:
            add("CPI通胀率(同比)", f"{cpi_val:.1f}%（低通胀）",
                "中性",
                "低通胀 → 货币购买力稳定 → 黄金保值需求下降",
                "neutral", weight=0)
        else:
            add("CPI通胀率(同比)", f"{cpi_val:.1f}%（通缩！）",
                "压制黄金",
                "通缩 → 持有现金反而增值 → 黄金吸引力大降",
                "bear", weight=2)

    # ── 6. M2 货币供应量趋势 ─────────────────────────────────
    if m2_tr is not None:
        m2d, m2pct = m2_tr
        if m2d == "up":
            add("M2货币供应量趋势", f"扩张 ({m2pct:+.1f}%)",
                "利好黄金",
                "货币超发 → 流动性泛滥 → 通胀预期上升"
                " → 更多资金追逐有限黄金供应 → 金价上涨",
                "bull", weight=1)
        elif m2d == "down":
            add("M2货币供应量趋势", f"收缩 ({m2pct:+.1f}%)",
                "轻微压制",
                "流动性收紧 → 通胀预期降温 → 部分黄金需求减少",
                "bear", weight=1)
        else:
            add("M2货币供应量趋势", "平稳", "中性",
                "货币供应稳定，对黄金影响中性", "neutral", weight=0)

    # ── 7. 股市风险情绪（S&P 500）────────────────────────────
    sd, spct = sp500_tr
    if sd == "down":
        add("股市风险情绪(SPX)", f"股市下跌 ({spct:+.1f}%)",
            "利好黄金",
            "股市下跌 → 投资者恐慌 → 抛售风险资产"
            " → 资金涌入黄金避险（黄金与股市通常负相关）",
            "bull", weight=1)
    elif sd == "up":
        add("股市风险情绪(SPX)", f"股市上涨 ({spct:+.1f}%)",
            "轻微压制黄金",
            "股市强劲 → 风险偏好提升 → 资金流向股票"
            " → 黄金避险需求相对减少",
            "bear", weight=1)
    else:
        add("股市风险情绪(SPX)", "横盘", "中性",
            "股市无明确方向，避险情绪中性", "neutral", weight=0)

    # ── 8. 全球央行购金（权重2）─────────────────────────────
    if cb_direction == "bull":
        add("全球央行购金", "持续净增持 🔴", "利好黄金",
            "主要央行大量购金 → 直接增加需求 + 传递信心信号 → 中国/印度/土耳其等持续买入体现去美元化趋势",
            "bull", weight=2)
    elif cb_direction == "bear":
        add("全球央行购金", "净减持 🟢", "压制黄金",
            "央行减持黄金 → 供应增加 + 释放负面信号 → 压制金价",
            "bear", weight=2)
    else:
        add("全球央行购金", "基本持平", "中性",
            "央行购金无明显变化，对金价中性。可关注世界黄金协会季报了解最新动态",
            "neutral", weight=0)

    # ── 9. 全球央行宽松政策（权重2）──────────────────────────
    if easing_signal == "bull":
        add("全球央行宽松政策", "多家央行降息/QE 🔴", "利好黄金",
            "降息 → 黄金持有成本（机会成本）下降；QE扩表 → 货币超发 → 通胀预期上升"
            " → 双重驱动黄金上涨，是近年金价上涨最强推手",
            "bull", weight=2)
    elif easing_signal == "bear":
        add("全球央行宽松政策", "多家央行加息收紧 🟢", "压制黄金",
            "加息 → 无息黄金机会成本大增；QT缩表 → 流动性收紧"
            " → 资金回流债券/存款 → 黄金承压",
            "bear", weight=2)
    else:
        add("全球央行宽松政策", "政策观望期", "中性",
            "主要央行均按兵不动，市场等待下一步政策信号，对黄金影响中性",
            "neutral", weight=0)

    return signals, score, max_s


# ================================================================
# 图表绘制函数
# ================================================================

DARK = "plotly_dark"
GOLD_COLOR   = "#FFD700"
RED_COLOR    = "#FF4444"
BLUE_COLOR   = "#4488FF"
GREEN_COLOR  = "#00CC66"
PURPLE_COLOR = "#AA44FF"


def chart_gold(gold_s: pd.Series) -> go.Figure:
    """黄金价格走势图（含均线）"""
    s = flatten(gold_s)
    ma20 = s.rolling(20).mean()
    ma60 = s.rolling(60).mean()

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s.values,
        name="黄金价格", line=dict(color=GOLD_COLOR, width=2.5)))
    fig.add_trace(go.Scatter(x=ma20.index, y=ma20.values,
        name="20日均线", line=dict(color="#AAAAAA", width=1.2, dash="dash")))
    fig.add_trace(go.Scatter(x=ma60.index, y=ma60.values,
        name="60日均线", line=dict(color="#666666", width=1.2, dash="dot")))

    # 标注最新价
    last_date  = s.index[-1]
    last_price = s.iloc[-1]
    fig.add_annotation(x=last_date, y=last_price,
        text=f"  ${last_price:,.0f}",
        showarrow=False, font=dict(color=GOLD_COLOR, size=13))

    fig.update_layout(
        title="🥇 黄金价格走势（含均线）",
        yaxis_title="美元/盎司",
        template=DARK, height=380, hovermode="x unified",
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def chart_dxy_vs_gold(gold_s: pd.Series, dxy_s: pd.Series) -> go.Figure:
    """美元指数 vs 黄金对比（双轴）"""
    gs = flatten(gold_s)
    ds = flatten(dxy_s).reindex(gs.index, method="nearest")

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=gs.index, y=gs.values,
        name="黄金价格", line=dict(color=GOLD_COLOR, width=2)), secondary_y=False)
    fig.add_trace(go.Scatter(x=ds.index, y=ds.values,
        name="美元指数DXY", line=dict(color=BLUE_COLOR, width=2)), secondary_y=True)

    fig.update_yaxes(title_text="黄金（美元/盎司）", secondary_y=False)
    fig.update_yaxes(title_text="美元指数", secondary_y=True)
    fig.update_layout(
        title="💵 黄金 vs 美元指数（通常反向走势）",
        template=DARK, height=360, hovermode="x unified",
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def chart_treasury(tnx_s: pd.Series) -> go.Figure:
    """10年期美债收益率"""
    s = flatten(tnx_s)
    colors = [RED_COLOR if v > 4.5 else (GREEN_COLOR if v < 3.5 else BLUE_COLOR)
              for v in s.values]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=s.index, y=s.values,
        mode="lines", line=dict(color=BLUE_COLOR, width=2), name="10年美债"))
    # 填色区域
    fig.add_hrect(y0=4.5, y1=s.max() + 0.5, fillcolor="rgba(255,68,68,0.1)",
                  line_width=0, annotation_text="⚠️ 高位：压制黄金",
                  annotation_position="top right")
    fig.add_hrect(y0=s.min() - 0.2, y1=3.5, fillcolor="rgba(0,204,102,0.1)",
                  line_width=0, annotation_text="✅ 低位：利好黄金",
                  annotation_position="bottom right")

    fig.update_layout(
        title="📈 10年期美债收益率",
        yaxis_title="收益率 (%)", template=DARK, height=360,
    )
    return fig


def chart_inflation(fed_s: pd.Series | None, cpi_yoy_s: pd.Series | None) -> go.Figure:
    """联邦基金利率 vs CPI 通胀（双轴）"""
    fig = make_subplots(specs=[[{"secondary_y": True}]])

    if cpi_yoy_s is not None:
        cs = cpi_yoy_s.dropna()
        colors = [RED_COLOR if v > 4 else (GOLD_COLOR if v > 2.5 else GREEN_COLOR)
                  for v in cs.values]
        fig.add_trace(go.Bar(x=cs.index, y=cs.values,
            name="CPI同比%", marker_color=colors, opacity=0.7), secondary_y=False)
        fig.add_hline(y=2, line_dash="dash", line_color="white",
                      annotation_text="Fed目标2%", secondary_y=False)

    if fed_s is not None:
        fs = fed_s.dropna()
        fig.add_trace(go.Scatter(x=fs.index, y=fs.values,
            name="联邦基金利率", line=dict(color=RED_COLOR, width=2.5)), secondary_y=True)

    fig.update_yaxes(title_text="CPI同比 (%)", secondary_y=False)
    fig.update_yaxes(title_text="联邦基金利率 (%)", secondary_y=True)
    fig.update_layout(
        title="🏦 联邦基金利率 vs CPI通胀（决定实际利率）",
        template=DARK, height=360, hovermode="x unified",
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def chart_m2(m2_s: pd.Series) -> go.Figure:
    """M2 货币供应量"""
    s = m2_s.dropna()
    yoy = s.pct_change(12) * 100

    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(x=s.index, y=s.values,
        name="M2总量（十亿$）", fill="tozeroy",
        line=dict(color=PURPLE_COLOR, width=2)), secondary_y=False)
    fig.add_trace(go.Bar(x=yoy.index, y=yoy.values,
        name="M2同比增速%", opacity=0.6,
        marker_color=[RED_COLOR if v > 10 else GREEN_COLOR for v in yoy.fillna(0)]),
        secondary_y=True)

    fig.update_yaxes(title_text="M2总量（十亿美元）", secondary_y=False)
    fig.update_yaxes(title_text="同比增速 (%)", secondary_y=True)
    fig.update_layout(
        title="💰 M2货币供应量（货币超发→利好黄金）",
        template=DARK, height=360,
        legend=dict(orientation="h", y=-0.15),
    )
    return fig


def chart_real_rate(fed_s: pd.Series | None, cpi_yoy_s: pd.Series | None) -> go.Figure:
    """实际利率 = 名义利率 - 通胀（最重要的黄金定价因子）"""
    if fed_s is None or cpi_yoy_s is None:
        fig = go.Figure()
        fig.add_annotation(text="需要FRED API Key才能显示实际利率",
            xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False,
            font=dict(size=14, color="white"))
        fig.update_layout(template=DARK, height=320)
        return fig

    fed_m  = fed_s.resample("ME").last()
    cpi_a  = cpi_yoy_s.dropna()
    # 对齐
    common = fed_m.index.intersection(cpi_a.index)
    rr = fed_m.loc[common] - cpi_a.loc[common]
    rr = rr.dropna()

    colors = [GREEN_COLOR if v < 0 else (GOLD_COLOR if v < 2 else RED_COLOR)
              for v in rr.values]

    fig = go.Figure()
    fig.add_trace(go.Bar(x=rr.index, y=rr.values,
        marker_color=colors, name="实际利率"))
    fig.add_hline(y=0, line_dash="solid", line_color="white", line_width=1.5,
                  annotation_text="0% 分界线",
                  annotation_position="bottom right")
    fig.add_hrect(y0=rr.min() - 0.5, y1=0,
                  fillcolor="rgba(0,204,102,0.08)", line_width=0)

    fig.update_layout(
        title="⚡ 实际利率 = 名义利率 - CPI（负值时黄金最强势）",
        yaxis_title="实际利率 (%)", template=DARK, height=360,
    )
    return fig


def chart_correlation(gold_s: pd.Series, dxy_s: pd.Series) -> go.Figure:
    """滚动相关性：黄金 vs 美元"""
    gs = flatten(gold_s)
    ds = flatten(dxy_s).reindex(gs.index, method="nearest")
    df = pd.DataFrame({"gold": gs, "dxy": ds}).dropna()
    rolling_corr = df["gold"].rolling(60).corr(df["dxy"])

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rolling_corr.index, y=rolling_corr.values,
        mode="lines", line=dict(color=GOLD_COLOR, width=2), name="60日滚动相关系数"))
    fig.add_hline(y=0, line_dash="dash", line_color="white")
    fig.add_hrect(y0=-1, y1=0, fillcolor="rgba(0,204,102,0.08)",
                  annotation_text="负相关（正常）", annotation_position="bottom right",
                  line_width=0)
    fig.add_hrect(y0=0, y1=1, fillcolor="rgba(255,68,68,0.08)",
                  annotation_text="正相关（异常）", annotation_position="top right",
                  line_width=0)
    fig.update_layout(
        title="🔗 黄金与美元的60日滚动相关系数",
        yaxis_title="相关系数", yaxis_range=[-1, 1],
        template=DARK, height=320,
    )
    return fig


# ================================================================
# 主界面
# ================================================================

def main():
    # ─── 侧边栏 ───────────────────────────────────────────────
    st.sidebar.title("⚙️ 设置")

    fred_key = st.sidebar.text_input(
        "FRED API Key",
        value=DEFAULT_FRED_KEY,
        type="password",
        help="免费申请: https://fred.stlouisfed.org/docs/api/api_key.html",
    )
    has_fred = len(fred_key) > 8

    period = st.sidebar.selectbox(
        "数据时间范围",
        ["3mo", "6mo", "1y", "2y", "5y"],
        index=2,
        format_func=lambda x: {
            "3mo": "3个月", "6mo": "6个月",
            "1y": "1年", "2y": "2年", "5y": "5年",
        }[x],
    )
    fred_start = {
        "3mo": "2024-10-01", "6mo": "2024-07-01",
        "1y":  "2024-01-01", "2y":  "2023-01-01", "5y": "2020-01-01",
    }[period]

    if st.sidebar.button("🔄 刷新所有数据", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.sidebar.markdown("---")
    st.sidebar.markdown("**📡 数据来源**")
    st.sidebar.markdown("| 指标 | 来源 |\n|---|---|\n"
                        "| 黄金价格 | Yahoo Finance |\n"
                        "| 美元指数 | Yahoo Finance |\n"
                        "| 美债收益率 | Yahoo Finance |\n"
                        "| 股市(SPX) | Yahoo Finance |\n"
                        "| 联邦利率 | FRED API |\n"
                        "| CPI通胀 | FRED API |\n"
                        "| M2货币供应 | FRED API |")
    if not has_fred:
        st.sidebar.warning("⚠️ 未填 FRED Key，利率/通胀/M2 数据不可用")

    # ─── 数据获取 ─────────────────────────────────────────────
    st.title("🥇 黄金价格影响因素监测系统")
    st.caption(f"更新时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
               f"数据范围: 最近{period}")

    with st.spinner("⏳ 正在获取最新市场数据..."):
        gold_df  = fetch_yf("GC=F",      period)
        dxy_df   = fetch_yf("DX-Y.NYB",  period)
        tnx_df   = fetch_yf("^TNX",      period)
        sp500_df = fetch_yf("^GSPC",     period)

        fed_s  = fetch_fred("FEDFUNDS", fred_key, fred_start) if has_fred else None
        cpi_s  = fetch_fred("CPIAUCSL", fred_key, "2019-01-01") if has_fred else None
        m2_s   = fetch_fred("M2SL",     fred_key, fred_start) if has_fred else None
        cb_data    = fetch_cb_fred(fred_key)    if has_fred else {}
        easing_data = fetch_easing_data(fred_key) if has_fred else {}

    # 提取 Close 列
    gold_close  = gold_df["Close"]  if gold_df  is not None else None
    dxy_close   = dxy_df["Close"]   if dxy_df   is not None else None
    tnx_close   = tnx_df["Close"]   if tnx_df   is not None else None
    sp500_close = sp500_df["Close"] if sp500_df is not None else None

    cpi_yoy_s = cpi_yoy(cpi_s)

    tnx_val  = float(flatten(tnx_close).iloc[-1])  if tnx_close  is not None else None
    fed_val  = float(fed_s.iloc[-1])               if fed_s      is not None else None
    cpi_val  = float(cpi_yoy_s.dropna().iloc[-1])  if cpi_yoy_s  is not None else None

    gold_tr  = trend(gold_close)  if gold_close  is not None else ("neutral", 0)
    dxy_tr   = trend(dxy_close)   if dxy_close   is not None else ("neutral", 0)
    sp500_tr = trend(sp500_close) if sp500_close is not None else ("neutral", 0)
    m2_tr    = trend(m2_s)        if m2_s        is not None else None

    # ─── 顶部 KPI 卡片 ────────────────────────────────────────
    st.subheader("📊 核心指标实时看板")
    c1, c2, c3, c4, c5, c6 = st.columns(6)

    def safe_metric(col, label, series, fmt="%.2f", suffix=""):
        if series is not None:
            s = flatten(series)
            cur  = float(s.iloc[-1])
            prev = float(s.iloc[-2]) if len(s) > 1 else cur
            delta = cur - prev
            pct   = delta / prev * 100 if prev else 0
            col.metric(label, f"{fmt % cur}{suffix}", f"{pct:+.2f}%",
                       delta_color="inverse")   # 中国习惯：涨红跌绿
        else:
            col.metric(label, "N/A（需FRED Key）")

    safe_metric(c1, "🥇 黄金价格", gold_close,  "%.0f", " $/oz")
    safe_metric(c2, "💵 美元指数", dxy_close,   "%.2f")
    safe_metric(c3, "📈 10Y美债",  tnx_close,   "%.2f", "%")

    if fed_val  is not None: c4.metric("🏦 联邦利率",  f"{fed_val:.2f}%")
    else:                    c4.metric("🏦 联邦利率",  "需FRED Key")

    if cpi_val  is not None: c5.metric("📦 CPI通胀",   f"{cpi_val:.1f}%")
    else:                    c5.metric("📦 CPI通胀",   "需FRED Key")

    if fed_val and cpi_val:
        rr = fed_val - cpi_val
        c6.metric("⚡ 实际利率", f"{rr:.2f}%",
                  "🔴 负利率！极强看涨" if rr < 0 else ("低位 偏多" if rr < 2 else "高位 偏空"),
                  delta_color="inverse")   # 中国习惯：涨红跌绿
    else:
        c6.metric("⚡ 实际利率", "需FRED Key")

    st.markdown("---")

    # ─── 信号引擎 ─────────────────────────────────────────────
    cb_direction, cb_desc, cb_buyers = get_cb_signal()
    easing_result = analyze_easing_signals(easing_data)
    easing_signal  = easing_result["global_signal"]

    signals, score, max_s = build_signals(
        gold_tr, dxy_tr, tnx_val, fed_val, cpi_val, m2_tr, sp500_tr,
        cb_direction, easing_signal
    )

    st.subheader("🎯 综合多空信号")

    col_verdict, col_signals = st.columns([1, 2])

    with col_verdict:
        if max_s > 0:
            pct = score / max_s * 100
            if pct > 50:
                vc, vt, vd = "#ff4444", "🔴 强烈看涨", "多重因素共振，黄金上行动能强劲"
            elif pct > 20:
                vc, vt, vd = "#ff8844", "📈 温和看涨", "整体偏多，适合逢低关注"
            elif pct > -20:
                vc, vt, vd = "#ffaa00", "⚖️ 多空均衡", "方向不明，建议观望"
            elif pct > -50:
                vc, vt, vd = "#88cc44", "📉 温和看跌", "短期承压，注意回调风险"
            else:
                vc, vt, vd = "#00cc66", "🟢 强烈看跌", "多项指标不利黄金"

            st.markdown(f"""
            <div class="verdict-box" style="border-color:{vc}; background:#0e1117;">
                <div style="font-size:2rem">{vt}</div>
                <div style="color:{vc}; font-size:1.5rem; font-weight:bold;
                    margin:10px 0">评分: {score} / {max_s}</div>
                <div style="color:#cccccc; font-size:0.9rem">{vd}</div>
                <div style="margin-top:10px">
                    <div style="background:#333;border-radius:8px;height:12px;">
                        <div style="background:{vc};width:{max(0,(pct+100)/2):.0f}%;
                            height:12px;border-radius:8px;"></div>
                    </div>
                    <div style="color:#888;font-size:0.75rem;margin-top:4px">
                        看跌 ← 中性 → 看涨
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    with col_signals:
        for sg in signals:
            cls = "bull" if sg["direction"] == "bull" else (
                  "bear" if sg["direction"] == "bear" else "neut")
            st.markdown(f"""
            <div class="signal-card {cls}">
                <b>{sg['icon']} {sg['name']}</b> &nbsp;|&nbsp;
                <span style="color:#ffffff">{sg['value']}</span> &nbsp;|&nbsp;
                <b>{sg['impact']}</b><br>
                <small style="color:#aaaaaa">💡 {sg['reason']}</small>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # ─── 趋势图表 ─────────────────────────────────────────────
    st.subheader("📈 各指标趋势图表")

    tab1, tab2, tab3, tab4, tab5, tab6, tab7 = st.tabs([
        "🥇 黄金走势",
        "💵 美元 vs 黄金",
        "🏦 利率 & 通胀",
        "⚡ 实际利率",
        "💰 货币供应 & 债券",
        "🏛️ 央行购金",
        "🕊️ 央行宽松政策",
    ])

    with tab1:
        if gold_close is not None:
            st.plotly_chart(chart_gold(gold_close), use_container_width=True)
            gs = flatten(gold_close)
            chg_1m  = (gs.iloc[-1] - gs.iloc[-22]) / gs.iloc[-22] * 100 if len(gs) > 22 else None
            chg_3m  = (gs.iloc[-1] - gs.iloc[-66]) / gs.iloc[-66] * 100 if len(gs) > 66 else None
            chg_6m  = (gs.iloc[-1] - gs.iloc[-132]) / gs.iloc[-132] * 100 if len(gs) > 132 else None

            sc1, sc2, sc3 = st.columns(3)
            if chg_1m: sc1.metric("1个月涨跌", f"{chg_1m:+.2f}%", delta_color="inverse")
            if chg_3m: sc2.metric("3个月涨跌", f"{chg_3m:+.2f}%", delta_color="inverse")
            if chg_6m: sc3.metric("6个月涨跌", f"{chg_6m:+.2f}%", delta_color="inverse")
        else:
            st.error("无法获取黄金价格数据")

    with tab2:
        if gold_close is not None and dxy_close is not None:
            st.plotly_chart(chart_dxy_vs_gold(gold_close, dxy_close),
                            use_container_width=True)
            st.plotly_chart(chart_correlation(gold_close, dxy_close),
                            use_container_width=True)
            gs = flatten(gold_close)
            ds = flatten(dxy_close).reindex(gs.index, method="nearest")
            corr = gs.corr(ds)
            if corr < -0.3:
                st.success(f"✅ 当前相关系数 **{corr:.3f}**：黄金与美元呈**负相关**（正常状态）。美元下跌时黄金倾向上涨。")
            elif corr > 0.3:
                st.warning(f"⚠️ 当前相关系数 **{corr:.3f}**：黄金与美元罕见地呈**正相关**。"
                           "可能原因：避险情绪同时推高两者，或市场结构发生变化。")
            else:
                st.info(f"ℹ️ 当前相关系数 **{corr:.3f}**：相关性较弱，其他因素（地缘、央行购金）正在主导市场。")
        else:
            st.error("数据获取失败")

    with tab3:
        if not has_fred:
            st.warning("⚠️ 请在左侧输入 FRED API Key 以获取利率和通胀数据")
            st.markdown("[点击此处免费申请 FRED API Key](https://fred.stlouisfed.org/docs/api/api_key.html)")
        else:
            st.plotly_chart(chart_inflation(fed_s, cpi_yoy_s), use_container_width=True)
            st.info("💡 **解读**: 当 CPI（蓝柱）持续超过美联储2%目标线，且联邦利率（红线）低于CPI时，实际利率为负，是黄金最强劲的上涨环境。")

    with tab4:
        st.plotly_chart(chart_real_rate(fed_s, cpi_yoy_s), use_container_width=True)
        st.markdown("""
        **🔑 实际利率是黄金最核心的定价因子**
        - 🟢 **绿色柱（实际利率 < 0）**：存钱实际亏损，黄金是唯一保值出路，强烈利好黄金
        - 🟡 **黄色柱（0~2%）**：黄金有一定吸引力
        - 🔴 **红色柱（> 2%）**：现金/债券回报丰厚，黄金承压
        """)

    with tab5:
        c_l, c_r = st.columns(2)
        with c_l:
            if tnx_close is not None:
                st.plotly_chart(chart_treasury(tnx_close), use_container_width=True)
            else:
                st.error("无法获取美债收益率")
        with c_r:
            if m2_s is not None:
                st.plotly_chart(chart_m2(m2_s), use_container_width=True)
            else:
                st.warning("⚠️ 需要 FRED API Key 获取 M2 数据")

    # ─── Tab6：央行购金 ───────────────────────────────────────
    with tab6:
        st.markdown("### 🏛️ 全球主要央行黄金储备动态")
        st.caption("数据来源：世界黄金协会（WGC）| 静态表每季度人工更新 | FRED实时历史趋势")

        # 信号总结横幅
        sig_color = "#FF4444" if cb_direction == "bull" else ("#00CC66" if cb_direction == "bear" else "#888888")
        sig_icon  = "🔴" if cb_direction == "bull" else ("🟢" if cb_direction == "bear" else "⚪")
        st.markdown(f"""
        <div style="background:#1a1a1a; padding:16px; border-radius:8px;
                    border-left:4px solid {sig_color}; margin-bottom:16px;">
            <b style="color:{sig_color}; font-size:1.1rem">{sig_icon} 央行购金综合信号：{cb_desc}</b><br>
            <small style="color:#aaaaaa">主要增持方：{cb_buyers if cb_buyers else "暂无大额增持"}</small><br>
            <small style="color:#888">
            💡 央行购金为何影响金价？①直接拉升需求（年购金约1000吨≈全球产量30%）
            ②传递信心信号（"央行都在买"引发机构跟风）③体现去美元化趋势加速
            </small>
        </div>""", unsafe_allow_html=True)

        # 实时历史趋势（FRED数据）
        st.markdown("#### 📈 全球央行净购金量历史趋势")
        st.plotly_chart(chart_cb_netbuy(cb_data), use_container_width=True)
        if not has_fred:
            st.warning("⚠️ 请在左侧填入 FRED API Key 以获取历史趋势图")

        st.markdown("---")

        # 储备明细表
        st.markdown("#### 📋 主要央行黄金储备明细（最新数据）")
        df_cb = pd.DataFrame(CB_STATIC, columns=CB_COLUMNS)

        def style_cb(row):
            chg = row["近12月变化(吨)"]
            c = "#FF4444" if chg > 5 else ("#00CC66" if chg < -5 else "#cccccc")
            return [f"color: {c}"] * len(row)

        st.dataframe(
            df_cb.style.apply(style_cb, axis=1)
                       .format({"黄金储备(吨)": "{:,.1f}",
                                "占外储比例%": "{:.1f}",
                                "近12月变化(吨)": "{:+.1f}"}),
            use_container_width=True, height=480,
        )

        # 可视化对比图
        st.markdown("#### 📊 储备量 & 近12月变化对比")
        cb_l, cb_r = st.columns(2)

        with cb_l:
            top10 = df_cb.nlargest(10, "黄金储备(吨)")
            fig_bar = go.Figure(go.Bar(
                x=top10["黄金储备(吨)"], y=top10["国家/机构"],
                orientation="h", marker_color=GOLD_COLOR,
                text=top10["黄金储备(吨)"].map("{:,.0f}吨".format),
                textposition="outside",
            ))
            fig_bar.update_layout(title="Top10 黄金储备国（吨）",
                template=DARK, height=420, xaxis_title="吨",
                margin=dict(l=120))
            st.plotly_chart(fig_bar, use_container_width=True)

        with cb_r:
            chg_df = df_cb[df_cb["近12月变化(吨)"] != 0].sort_values("近12月变化(吨)")
            chg_colors = ["#FF4444" if v > 0 else "#00CC66" for v in chg_df["近12月变化(吨)"]]
            fig_chg = go.Figure(go.Bar(
                x=chg_df["近12月变化(吨)"], y=chg_df["国家/机构"],
                orientation="h", marker_color=chg_colors,
                text=chg_df["近12月变化(吨)"].map("{:+.1f}吨".format),
                textposition="outside",
            ))
            fig_chg.update_layout(title="近12月变化（🔴增持 / 🟢减持）",
                template=DARK, height=420, xaxis_title="变化量（吨）",
                margin=dict(l=120))
            st.plotly_chart(fig_chg, use_container_width=True)

        # 手动追踪指引
        with st.expander("📚 如何手动追踪央行购金动态"):
            st.markdown("""
| 数据来源 | 内容 | 链接 |
|---------|------|------|
| 世界黄金协会 | 各国央行月度购金量，最权威 | https://www.gold.org/goldhub/data/gold-demand-trends |
| 中国人民银行 | 中国外汇储备（含黄金吨位） | http://www.pbc.gov.cn/ → 货币政策 |
| IMF 官网 | 全球官方黄金储备数据库 | https://data.imf.org |
| FRED 数据库 | 全球央行净购金量季度图 | https://fred.stlouisfed.org/series/CBGOLDNETPURCHASES |

**重点关注信号：**
- 🔴 中国增持：储备占比仅 ~5%，远低于欧美的 60-70%，增持空间极大，每次公告均引发市场跟风
- 🔴 新兴市场集体增持：印度/土耳其/波兰同步增持 = 全球去美元化加速的最强信号
- 🟢 欧美大规模减持：增加供给 + 打压信心，需警惕""")

    st.markdown("---")

    # ─── Tab7：央行宽松政策 ────────────────────────────────────
    with tab7:
        st.markdown("### 🕊️ 全球主要央行货币政策立场")
        st.caption("数据来源：FRED API（每小时更新）| 覆盖美联储、欧洲央行、英国央行、日本央行")

        if not has_fred:
            st.warning("⚠️ 请在左侧填入 FRED API Key 以获取全球央行利率数据")
        else:
            # ── 综合信号横幅 ──────────────────────────────────
            es  = easing_result
            e_signal = es["global_signal"]
            e_desc   = es["global_desc"]
            e_color  = "#FF4444" if e_signal == "bull" else ("#00CC66" if e_signal == "bear" else "#888888")
            e_icon   = "🔴" if e_signal == "bull" else ("🟢" if e_signal == "bear" else "⚪")

            # QE 状态
            qe_txt = ""
            if es["qe_active"]:
                qe_txt = f" ｜ 🔴 Fed资产负债表扩张 {es['qe_change_pct']:+.1f}%（QE模式）"
            elif es["qe_change_pct"] < -3:
                qe_txt = f" ｜ 🟢 Fed资产负债表收缩 {es['qe_change_pct']:+.1f}%（QT模式）"

            st.markdown(f"""
            <div style="background:#1a1a1a; padding:16px; border-radius:8px;
                        border-left:4px solid {e_color}; margin-bottom:16px;">
                <b style="color:{e_color}; font-size:1.1rem">
                    {e_icon} 全球宽松政策信号：{e_desc}
                </b>{qe_txt}<br><br>
                <small style="color:#888">
                💡 <b>为什么宽松政策利好黄金？</b><br>
                &nbsp;&nbsp;① <b>降息</b>：存款/债券收益率下降 → 持有无息黄金的机会成本降低 → 黄金吸引力相对上升<br>
                &nbsp;&nbsp;② <b>QE扩表</b>：央行购买债券印钞 → 货币供应量增加 → 通胀预期上升 → 黄金保值需求爆发<br>
                &nbsp;&nbsp;③ <b>多央行同步宽松</b>：全球流动性泛滥 → 资产价格普涨 → 黄金作为硬资产更受青睐
                </small>
            </div>""", unsafe_allow_html=True)

            # ── KPI 行：各央行当前状态卡片 ────────────────────
            stances = es["cb_stances"]
            cb_cols = st.columns(len(stances) if stances else 1)
            for idx, (cb_name, info) in enumerate(stances.items()):
                with cb_cols[idx]:
                    delta_txt  = f"距峰值 ▼{info['cut_from_peak']:.2f}%" if info["cut_from_peak"] > 0.05 else (
                                 f"距谷底 ▲{abs(info['cut_from_peak']):.2f}%" if info["cut_from_peak"] < -0.05 else "按兵不动")
                    # 中国习惯：利率上涨=红，利率下降=绿
                    delta_color = "normal"  if info["stance"] in ("easing","aggressive_easing") else (
                                  "inverse" if info["stance"] == "tightening" else "off")
                    st.metric(
                        label=cb_name,
                        value=f"{info['current']:.2f}%" if info["current"] is not None else "N/A",
                        delta=delta_txt,
                        delta_color=delta_color,
                    )
                    st.markdown(f"<small style='color:{info['color']}'>{info['label']}</small>",
                                unsafe_allow_html=True)

            st.markdown("")

            # ── 图表区 ────────────────────────────────────────
            chart_row1_l, chart_row1_r = st.columns(2)

            with chart_row1_l:
                st.plotly_chart(chart_global_rates(easing_data), use_container_width=True)
                st.info("💡 **解读**：曲线持续下行 = 降息周期，多条曲线同时下行 = 全球宽松共振，是历史上黄金涨幅最大的宏观背景")

            with chart_row1_r:
                st.plotly_chart(chart_easing_heatmap(easing_result), use_container_width=True)
                st.info("💡 **解读**：红色=降息（利多黄金），绿色=加息（利空黄金）；黄色菱形显示距峰值降幅")

            st.plotly_chart(chart_fed_balance_sheet(easing_data), use_container_width=True)

            # ── 宽松周期对黄金影响历史回顾 ────────────────────
            with st.expander("📚 三大央行政策工具详解及黄金影响"):
                st.markdown(f"""
**工具一：降息（最常用）**

| 利率区间 | 黄金反应 | 逻辑 |
|---------|---------|------|
| 利率 > 5% | 🟢 承压 | 高利率→债券收益丰厚，黄金无竞争力 |
| 利率 3~5% | ⚪ 中性 | 持有成本尚可，方向看通胀 |
| 利率 1~3% | 🔴 利好 | 低利率→债券吸引力下降，资金寻找黄金替代 |
| 利率 0~1% | 🔴🔴 强利好 | 零利率→持有黄金几乎零成本，全球资金涌入 |
| 负利率 | 🔴🔴🔴 极强 | 负利率→存钱亏钱，黄金是唯一保值出路 |

**工具二：量化宽松（QE）**

央行购买国债等资产 → 向市场注入大量流动性 → 货币供应暴增 → 通胀预期飙升 → 黄金大涨

典型案例：
- 2008年金融危机后 QE1/QE2/QE3 → 黄金从700美元涨至1920美元
- 2020年 COVID QE（4万亿美元）→ 黄金从1500涨至2070美元

**观察指标**：美联储资产负债表 `WALCL`（FRED实时数据）
- 扩张（斜率向上）= QE 进行中 = 看涨
- 收缩（斜率向下）= QT 缩表 = 看跌
- 6个月扩张 >3% 可视为 QE 启动

**工具三：前瞻指引（Forward Guidance）**

央行语言信号同样影响市场预期：

| 鸽派信号（利好黄金 🔴） | 鹰派信号（压制黄金 🟢） |
|----------------------|----------------------|
| "accommodative" | "restrictive" |
| "patient / gradual" | "determined to tighten" |
| "support growth" | "above neutral rate" |
| "lower for longer" | "inflation vigilance" |
| "flexible QE" | "balance sheet normalization" |

**CME FedWatch 工具（实时降息预期）**：
https://www.cmegroup.com/markets/interest-rates/cme-fedwatch-tool.html

市场预期降息概率 >70% 时，黄金往往提前上涨；预期加息时则提前承压
                """)

    # ─── 快速操作手册 ─────────────────────────────────────────
    with st.expander("📚 快速参考手册：各指标如何影响黄金价格"):
        st.markdown("""
| 指标 | 利好黄金（看涨） | 利空黄金（看跌） | 数据来源 |
|------|----------------|----------------|---------|
| 美联储利率 | 降息 / 低利率 | 加息 / 高利率 | FRED: FEDFUNDS |
| 实际利率 | **负值**（最强信号） | 高正值（>3%） | 计算 = 利率 - CPI |
| 美元指数DXY | 走弱 (<100) | 走强 (>106) | Yahoo: DX-Y.NYB |
| 10年美债收益率 | 低 (<3.5%) | 高 (>4.5%) | Yahoo: ^TNX |
| CPI通胀率 | 高 (>3%) | 低 (<1%) / 通缩 | FRED: CPIAUCSL |
| M2货币供应 | 扩张/超发 | 收缩/缩表 | FRED: M2SL |
| 股市(S&P500) | 下跌（避险需求） | 大涨（风险偏好提升） | Yahoo: ^GSPC |
| 地缘政治 | 紧张/战争 | 缓和/和平协议 | 新闻判断 |
| 央行购金 | 持续增持 | 大量抛售 | 世界黄金协会 |
| 央行宽松政策 | 降息/QE扩表 | 加息/QT缩表 | FRED: WALCL+各国利率 |
| 美元信用 | 受损/债务危机 | 强化/改革 | 新闻+美债拍卖数据 |
        """)

    st.caption("⚠️ 本工具仅供学习参考，不构成投资建议。投资有风险，决策需谨慎。")


if __name__ == "__main__":
    main()
