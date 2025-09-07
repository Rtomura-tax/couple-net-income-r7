import math
from dataclasses import dataclass
from typing import Dict, Literal, Tuple

import numpy as np
import pandas as pd
import streamlit as st
import altair as alt

# =========================================================
# 令和7年度 改正対応：東京都 国保＋国民年金（妻130万超で切替）
# 配偶者(特別)控除は国税庁テーブル準拠／基礎控除はR7段階（95/88/68/63/58万）
# 本ツールは学習用の概算モデルです（市区町村差・軽減・限度額・年少扶養等は未対応）。
# =========================================================

@dataclass
class TaxParams:
    employment_income_deduction_table_pre: list
    employment_income_deduction_table_post: list
    basic_deduction_pre: int
    spouse_deduction_full_pre: int
    spouse_deduction_full_post: int
    income_tax_brackets: list
    resident_tax_rate: float
    resident_tax_nontaxable_salary_threshold: int
    kempo_health_rate_employee: float
    kosei_pension_rate_employee: float
    standard_monthly_table: list
    kokumin_nenkin_monthly: int
    tokyo_kokuho_income_rate_medical: float
    tokyo_kokuho_capita_medical: int
    tokyo_kokuho_income_rate_support: float
    tokyo_kokuho_capita_support: int
    tokyo_kokuho_income_rate_care: float
    tokyo_kokuho_capita_care: int
    care_age_min: int
    care_age_max: int


def default_params() -> TaxParams:
    return TaxParams(
        # ▼給与所得控除テーブル（概形：必要に応じて精緻化してください）
        employment_income_deduction_table_pre=[
            (0, 1_625_000, lambda s: max(550_000, int(s * 0.40))),
            (1_625_000, 1_800_000, lambda s: 650_000),
            (1_800_000, 3_600_000, lambda s: 650_000 + int((s - 1_800_000) * 0.30)),
            (3_600_000, 6_600_000, lambda s: 1_100_000 + int((s - 3_600_000) * 0.20)),
            (6_600_000, 8_500_000, lambda s: 1_900_000 + int((s - 6_600_000) * 0.10)),
            (8_500_000, 10**12, lambda s: 1_950_000),
        ],
        employment_income_deduction_table_post=[
            (0, 1_625_000, lambda s: max(650_000, int(s * 0.40))),
            (1_625_000, 1_800_000, lambda s: 750_000),
            (1_800_000, 3_600_000, lambda s: 750_000 + int((s - 1_800_000) * 0.30)),
            (3_600_000, 6_600_000, lambda s: 1_200_000 + int((s - 3_600_000) * 0.20)),
            (6_600_000, 8_500_000, lambda s: 2_000_000 + int((s - 6_600_000) * 0.10)),
            (8_500_000, 10**12, lambda s: 2_050_000),
        ],
        basic_deduction_pre=480_000,
        spouse_deduction_full_pre=380_000,
        spouse_deduction_full_post=480_000,
        income_tax_brackets=[
            (1_950_000, 0.05, 0),
            (3_300_000, 0.10, 97_500),
            (6_950_000, 0.20, 427_500),
            (9_000_000, 0.23, 636_000),
            (18_000_000, 0.33, 1_536_000),
            (40_000_000, 0.40, 2_796_000),
            (10**12, 0.45, 4_796_000),
        ],
        resident_tax_rate=0.10,
        resident_tax_nontaxable_salary_threshold=1_100_000,
        # ▼協会けんぽ（東京）本人負担率（例）。PDFに合わせて調整可。
        kempo_health_rate_employee=0.04955,  # 例：9.91%/2
        kosei_pension_rate_employee=0.0915,   # 例：18.3%/2
        # ▼標準報酬月額テーブル（簡易）
        standard_monthly_table=[
            (58_000, 63_000, 60_500), (63_000, 73_000, 68_000), (73_000, 83_000, 78_000), (83_000, 93_000, 88_000),
            (93_000, 101_000, 97_000), (101_000, 107_000, 104_000), (107_000, 114_000, 110_000), (114_000, 122_000, 118_000),
            (122_000, 130_000, 126_000), (130_000, 138_000, 134_000), (138_000, 146_000, 142_000), (146_000, 155_000, 150_000),
            (155_000, 165_000, 160_000), (165_000, 175_000, 170_000), (175_000, 185_000, 180_000), (185_000, 195_000, 190_000),
            (195_000, 210_000, 200_000), (210_000, 230_000, 220_000), (230_000, 250_000, 240_000), (250_000, 270_000, 260_000),
            (270_000, 290_000, 280_000), (290_000, 310_000, 300_000), (310_000, 330_000, 320_000), (330_000, 10**9, 330_000),
        ],
        kokumin_nenkin_monthly=17_510,  # 令和7年度
        tokyo_kokuho_income_rate_medical=0.0789,
        tokyo_kokuho_capita_medical=48_804,
        tokyo_kokuho_income_rate_support=0.0289,
        tokyo_kokuho_capita_support=17_638,
        tokyo_kokuho_income_rate_care=0.0238,   # 40-64歳
        tokyo_kokuho_capita_care=17_310,        # 40-64歳
        care_age_min=40,
        care_age_max=64,
    )

# ===== 改正後 基礎控除（R7/R8）：合計所得金額で段階適用 =====
def basic_deduction_post_by_total_income(total_income: int) -> int:
    ti = int(max(0, total_income))
    if ti <= 1_320_000:
        return 950_000
    elif ti <= 3_360_000:
        return 880_000
    elif ti <= 4_890_000:
        return 680_000
    elif ti <= 6_550_000:
        return 630_000
    elif ti <= 23_500_000:
        return 580_000
    else:
        return 0

# ===== 給与所得控除 =====
def employment_income_deduction(salary: int, table) -> int:
    for lo, hi, fn in table:
        if lo <= salary < hi:
            return int(fn(salary))
    return 0

# ===== 所得税 =====
def income_tax(taxable: int, brackets) -> int:
    t = max(0, taxable)
    for upper, rate, quick in brackets:
        if t <= upper:
            return int(t * rate - quick)
    return 0

# ===== 住民税（概算） =====
def resident_tax_from_salary_income(salary_income: int, params: TaxParams) -> int:
    return int(max(0, salary_income) * params.resident_tax_rate)

# ===== 協会けんぽ（東京） =====
def find_standard_monthly(monthly_salary: float, table) -> int:
    for lo, hi, std in table:
        if lo <= monthly_salary < hi:
            return std
    return table[-1][2]

def kempo_premiums_annual(gross_salary: int, params: TaxParams) -> Dict[str, int]:
    monthly = gross_salary / 12.0
    std = find_standard_monthly(monthly, params.standard_monthly_table)
    health = int(std * params.kempo_health_rate_employee)
    kosei = int(std * params.kosei_pension_rate_employee)
    total = (health + kosei) * 12
    return {"health": health * 12, "kosei": kosei * 12, "total": total}

# ===== 国保（東京都 標準 2方式）・国民年金 =====
def kokuho_annual_premium(wife_salary_income: int, params: TaxParams, wife_age: int) -> int:
    income_base = max(0, wife_salary_income)
    income_rate = params.tokyo_kokuho_income_rate_medical + params.tokyo_kokuho_income_rate_support
    capita = params.tokyo_kokuho_capita_medical + params.tokyo_kokuho_capita_support
    if params.care_age_min <= wife_age <= params.care_age_max:
        income_rate += params.tokyo_kokuho_income_rate_care
        capita += params.tokyo_kokuho_capita_care
    return int(income_base * income_rate + capita)

# ===== 配偶者(特別)控除（国税庁テーブル） =====
def taxpayer_income_bracket(total_income: int) -> int:
    ti = int(max(0, total_income))
    if ti <= 9_000_000:
        return 0
    elif ti <= 9_500_000:
        return 1
    elif ti <= 10_000_000:
        return 2
    else:
        return 3

def spouse_controls(spouse_total_income: int, taxpayer_total_income: int) -> Dict[str, int]:
    tb = taxpayer_income_bracket(taxpayer_total_income)
    if tb == 3:
        return {"配偶者控除": 0, "配偶者特別控除": 0}
    if spouse_total_income <= 480_000:
        spouse_ded_table = [380_000, 260_000, 130_000]
        return {"配偶者控除": spouse_ded_table[tb], "配偶者特別控除": 0}
    if spouse_total_income > 1_330_000:
        return {"配偶者控除": 0, "配偶者特別控除": 0}
    bands = [
        (480_000,   950_000,  [380_000, 260_000, 130_000]),
        (950_000, 1_000_000,  [360_000, 240_000, 120_000]),
        (1_000_000,1_050_000, [310_000, 210_000, 110_000]),
        (1_050_000,1_100_000, [260_000, 180_000,  90_000]),
        (1_100_000,1_150_000, [210_000, 140_000,  70_000]),
        (1_150_000,1_200_000, [160_000, 110_000,  60_000]),
        (1_200_000,1_250_000, [110_000,  80_000,  40_000]),
        (1_250_000,1_300_000, [ 60_000,  40_000,  20_000]),
        (1_300_000,1_330_000, [ 30_000,  20_000,  10_000]),
    ]
    for lo, hi, vals in bands:
        if spouse_total_income > lo and spouse_total_income <= hi:
            return {"配偶者控除": 0, "配偶者特別控除": vals[tb]}
    return {"配偶者控除": 0, "配偶者特別控除": 0}

# ===== 1人分（夫/妻）計算 =====
def one_person(role: Literal["夫", "妻"], salary: int, scheme: Literal["pre", "post"], params: TaxParams, wife_age: int, wife_over_130: bool) -> Dict[str, int]:
    e_table = params.employment_income_deduction_table_pre if scheme == "pre" else params.employment_income_deduction_table_post
    emp_ded = employment_income_deduction(salary, e_table)
    salary_income = max(0, salary - emp_ded)  # 合計所得金額（給与のみ）

    if scheme == "pre":
        basic = params.basic_deduction_pre
    else:
        basic = basic_deduction_post_by_total_income(salary_income)

    if role == "夫":
        prem = kempo_premiums_annual(salary, params)
        shakai = prem["total"]
    else:
        if wife_over_130:
            nenkin = params.kokumin_nenkin_monthly * 12
            kokuho = kokuho_annual_premium(salary_income, params, wife_age)
            shakai = nenkin + kokuho
        else:
            shakai = 0

    taxable_before_spouse = max(0, salary_income - basic - shakai)

    return {
        "給与収入": int(salary),
        "給与所得控除": int(emp_ded),
        "給与所得": int(salary_income),
        "基礎控除": int(basic),
        "社会保険料": int(shakai),
        "配偶者控除": 0,
        "配偶者特別控除": 0,
        "課税所得(配偶者控除前)": int(taxable_before_spouse),
        "所得税": 0,
        "住民税": 0,
        "手取り": 0,
    }

# ===== 家族計（前/後） =====
def compute_family(h_salary: int, w_salary: int, wife_age: int, params: TaxParams, scheme: Literal["pre", "post"]) -> Dict[str, Dict[str, int]]:
    wife_over_130 = w_salary > 1_300_000

    h = one_person("夫", h_salary, scheme, params, wife_age, wife_over_130)
    w = one_person("妻", w_salary, scheme, params, wife_age, wife_over_130)

    e_table = params.employment_income_deduction_table_pre if scheme == "pre" else params.employment_income_deduction_table_post
    w_emp_ded = employment_income_deduction(w_salary, e_table)
    w_total_income = max(0, w_salary - w_emp_ded)  # 妻の合計所得（給与所得）
    h_total_income = h["給与所得"]

    sp = spouse_controls(w_total_income, h_total_income)

    h_taxable = max(0, h["課税所得(配偶者控除前)"] - (sp["配偶者控除"] + sp["配偶者特別控除"]))
    h_income_tax = income_tax(h_taxable, params.income_tax_brackets)

    h["配偶者控除"] = int(sp["配偶者控除"]) if sp else 0
    h["配偶者特別控除"] = int(sp["配偶者特別控除"]) if sp else 0

    w_income_tax = income_tax(w["課税所得(配偶者控除前)"], params.income_tax_brackets)

    h_res_tax = 0 if h["給与収入"] <= params.resident_tax_nontaxable_salary_threshold else resident_tax_from_salary_income(h["給与所得"], params)
    w_res_tax = 0 if w["給与収入"] <= params.resident_tax_nontaxable_salary_threshold else resident_tax_from_salary_income(w["給与所得"], params)

    h_take = h["給与収入"] - h["社会保険料"] - h_income_tax - h_res_tax
    w_take = w["給与収入"] - w["社会保険料"] - w_income_tax - w_res_tax

    h.update({"所得税": int(h_income_tax), "住民税": int(h_res_tax), "手取り": int(h_take)})
    w.update({"所得税": int(w_income_tax), "住民税": int(w_res_tax), "手取り": int(w_take)})

    return {"夫": h, "妻": w}

# ===== 妻の年収スイープ（改正後） =====
def simulate_wife_salary_curve(h_salary: int, wife_age: int, params: TaxParams, scheme: Literal["pre", "post"], w_min: int, w_max: int, step: int) -> pd.DataFrame:
    rows = []
    for w in range(w_min, w_max + 1, step):
        fam = compute_family(h_salary, w, wife_age, params, scheme)
        total_take = fam["夫"]["手取り"] + fam["妻"]["手取り"]
        rows.append({
            "妻の年収": w,
            "夫手取り": fam["夫"]["手取り"],
            "妻手取り": fam["妻"]["手取り"],
            f"家族手取り({scheme})": int(total_take),
            "妻の年収>130万": int(w > 1_300_000),
            "妻合計所得": fam["妻"]["給与所得"],
            "夫配偶者控除": fam["夫"]["配偶者控除"],
            "夫配偶者特別控除": fam["夫"]["配偶者特別控除"],
        })
    return pd.DataFrame(rows)

# ===== 130万円超の減少ポイントと「直前水準へ復活」検出 =====
def find_drop_at_130_and_recovery(df: pd.DataFrame, col: str) -> Tuple[int, int, int]:
    """
    ・drop_w: 130万円を超えた直後（最初の w > 1,300,000）
    ・pre_peak_val: 130万円以下の最後の家族手取り（直前水準）
    ・recov_w: drop直後以降で『pre_peak_val 以上』に回復する最初の w
    見つからない場合は -1 を返す。
    """
    df = df.sort_values("妻の年収").reset_index(drop=True)
    pre_df = df[df["妻の年収"] <= 1_300_000]
    post_df = df[df["妻の年収"] > 1_300_000]
    if pre_df.empty or post_df.empty:
        return -1, -1, -1
    pre_peak_val = int(pre_df.iloc[-1][col])
    drop_w = int(post_df.iloc[0]["妻の年収"])  # 最初の>130万
    recov_w = -1
    for _, r in post_df.iterrows():
        if r[col] >= pre_peak_val:
            recov_w = int(r["妻の年収"])
            break
    return drop_w, recov_w, pre_peak_val

# =============================
# Streamlit UI
# =============================
params = default_params()

st.set_page_config(page_title="夫婦の手取り比較（東京都 国保＋国民年金・R7）", layout="wide")
st.title("夫婦の手取り比較（令和7年度改正・東京都の国保＋国民年金）")
st.caption("※ 学習用概算。基礎控除はR7/R8の所得別95/88/68/63/58万円。配偶者(特別)控除は国税庁テーブル。妻130万超で国保+国民年金に切替。")

with st.sidebar:
    st.header("入力")
    h_salary = st.number_input("夫の年収（固定・円）", min_value=0, step=10_000, value=5_000_000)
    wife_age = st.number_input("妻の年齢（歳）", min_value=20, max_value=64, value=35)
    w_min = st.number_input("妻の年収レンジ（最小・円）", min_value=0, step=10_000, value=0)
    w_max = st.number_input("妻の年収レンジ（最大・円）", min_value=0, step=10_000, value=2_000_000)
    step = st.number_input("刻み幅（円）", min_value=1_000, step=1_000, value=10_000)

# 計算（改正後のみグラフ化・テーブル化）
post_df = simulate_wife_salary_curve(h_salary, wife_age, params, "post", int(w_min), int(w_max), int(step))

# 130万超の減少＆復活ポイント
colname = "家族手取り(post)"
drop_w, recov_w, pre_peak_val = find_drop_at_130_and_recovery(post_df, colname)

# 前レンジからの差額（家族手取りの増減）列を追加
post_df["前レンジからの差額"] = post_df[colname].diff().fillna(0).astype(int)

# テーブル表示（2箇所のみハイライト列）
post_df["130万超の減少ポイント"] = post_df["妻の年収"].eq(drop_w)
post_df["直前水準に復活"] = post_df["妻の年収"].eq(recov_w)

st.subheader("妻の年収ごとの家族手取り（テーブル：改正後）")
st.dataframe(
    post_df.rename(columns={colname: "家族手取り(改正後)"})
          .style.format({
              "妻の年収": "{:,.0f}",
              "夫手取り": "{:,.0f}",
              "妻手取り": "{:,.0f}",
              "家族手取り(改正後)": "{:,.0f}",
              "前レンジからの差額": "{:,.0f}",
              "夫配偶者控除": "{:,.0f}",
              "夫配偶者特別控除": "{:,.0f}",
          }),
    use_container_width=True,
)

# ハイライトのメトリクス（2箇所のみ）
c1, c2, c3 = st.columns(3)
with c1:
    st.metric("130万円直前の家族手取り", f"{pre_peak_val:,.0f} 円" if pre_peak_val != -1 else "-")
with c2:
    st.metric("130万円超で家族手取りが減る 妻の年収", f"{drop_w:,.0f} 円" if drop_w != -1 else "検出できず")
with c3:
    st.metric("直前の手取りに復活する 妻の年収", f"{recov_w:,.0f} 円" if recov_w != -1 else "未回復")

# グラフ作成（改正後）。縦線は2本のみ。
chart_df = post_df[["妻の年収", colname]].rename(columns={colname: "改正後"})

base = alt.Chart(chart_df).mark_line().encode(
    x=alt.X("妻の年収:Q", title="妻の年収(円)"),
    y=alt.Y("改正後:Q", title="家族の手取り(円)"),
    tooltip=[alt.Tooltip("妻の年収:Q", format=","), alt.Tooltip("改正後:Q", format=",")]
)

rules = []
if drop_w != -1:
    rules.append(alt.Chart(pd.DataFrame({"x": [drop_w]})).mark_rule(strokeDash=[4,4]).encode(x="x:Q"))
if recov_w != -1:
    rules.append(alt.Chart(pd.DataFrame({"x": [recov_w]})).mark_rule(strokeDash=[2,6]).encode(x="x:Q"))

st.subheader("妻の年収ごとの家族手取り（グラフ：改正後）")
st.altair_chart(alt.layer(base, *rules).resolve_scale(y='shared').properties(height=380), use_container_width=True)

st.caption("凡例：破線=130万円超での減少ポイント、点線=減少直前の手取りに再到達する復活ポイント。130万円超で国保+国民年金へ切替。住民税110万円非課税は給与収入ベース。")
