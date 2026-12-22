"""
Shared feature engineering for ClearScore.

Builds the model's feature matrix from the raw Home Credit CSVs. Used by both
train.py (fits new artifacts) and evaluate.py (loads the persisted held-out
test set) — previously this logic was duplicated between eda-credit.ipynb and
evaluate.py, which caused a real bug (a missed .replace(" ", "_") silently
produced wrong PREV_STATUS_* column names). One shared module now.

Adds four previously-unused tables (bureau_balance, POS_CASH_balance,
credit_card_balance, installments_payments) plus explicit credit/annuity/
income ratio features — the latter added specifically because a diagnostic
sweep found the model's response to raw loan-amount fields was non-monotonic
and, in the worst case, backwards (bigger loan scoring as *safer* when
ext_source was already bad) when those ratios were left for the tree to
infer implicitly from separate raw columns.
"""
import numpy as np
import pandas as pd


def bureau_aggregate(bureau: pd.DataFrame) -> pd.DataFrame:
    agg_dict = {
        "CREDIT_DAY_OVERDUE": ["count", "max", "min", "mean", "sum"],
        "AMT_CREDIT_SUM_DEBT": ["max", "mean", "sum"],
        "AMT_CREDIT_MAX_OVERDUE": ["max", "mean"],
        "CNT_CREDIT_PROLONG": ["sum", "mean"],
        "AMT_CREDIT_SUM": ["max", "mean", "sum"],
    }
    bureau_agg = bureau.groupby("SK_ID_CURR").agg(agg_dict)
    bureau_agg.columns = [
        f"BUREAU_{col[0]}_{col[1].upper()}" for col in bureau_agg.columns.values
    ]
    return bureau_agg.reset_index()


def aggregate_previous(prev: pd.DataFrame) -> pd.DataFrame:
    agg_dict = {
        "AMT_CREDIT": ["mean", "sum", "max", "min"],
        "AMT_APPLICATION": ["mean", "sum", "max", "min"],
        "DAYS_DECISION": ["mean", "min", "max"],
        "CNT_PAYMENT": ["mean", "sum"],
    }
    num_agg = prev.groupby("SK_ID_CURR").agg(agg_dict)
    num_agg.columns = [f"PREV_{col[0]}_{col[1].upper()}" for col in num_agg.columns]
    num_agg = num_agg.reset_index()

    status_agg = pd.get_dummies(prev["NAME_CONTRACT_STATUS"])
    status_counts = pd.concat([prev[["SK_ID_CURR"]], status_agg], axis=1)
    status_counts = status_counts.groupby("SK_ID_CURR").sum().reset_index()
    status_counts.columns = ["SK_ID_CURR"] + [
        f"PREV_STATUS_{c}" for c in status_counts.columns if c != "SK_ID_CURR"
    ]

    prev_agg = num_agg.merge(status_counts, on="SK_ID_CURR", how="left")
    prev_agg.columns = [col.replace(" ", "_") for col in prev_agg.columns]
    return prev_agg


def aggregate_bureau_balance(bureau_balance: pd.DataFrame, bureau: pd.DataFrame) -> pd.DataFrame:
    """bureau_balance is keyed on SK_ID_BUREAU only — bridge to SK_ID_CURR via
    bureau, then aggregate monthly STATUS per applicant. STATUS values:
    '0'-'5' = days-past-due buckets (5 worst), 'C' = closed, 'X' = unknown."""
    bridge = bureau[["SK_ID_BUREAU", "SK_ID_CURR"]].drop_duplicates()
    bb = bureau_balance.merge(bridge, on="SK_ID_BUREAU", how="inner")

    match_rate = len(bb) / len(bureau_balance) if len(bureau_balance) else 0.0
    if match_rate < 0.5:
        raise ValueError(
            f"aggregate_bureau_balance: only {match_rate:.1%} of bureau_balance rows "
            "matched a SK_ID_CURR via the SK_ID_BUREAU bridge join — the linkage "
            "looks broken. Aborting rather than silently producing all-NaN features."
        )

    bb = bb.assign(
        DPD_FLAG=bb["STATUS"].isin(["1", "2", "3", "4", "5"]).astype(int),
        CLOSED_FLAG=(bb["STATUS"] == "C").astype(int),
    )
    agg = bb.groupby("SK_ID_CURR").agg(
        BB_DPD_STATUS_COUNT=("DPD_FLAG", "sum"),
        BB_CLOSED_COUNT=("CLOSED_FLAG", "sum"),
        BB_MONTHS_COUNT=("MONTHS_BALANCE", "count"),
        BB_MONTHS_BALANCE_MIN=("MONTHS_BALANCE", "min"),
    ).reset_index()

    # MONTHS_BALANCE: 0 = most recent, more negative = further in the past.
    most_recent = (
        bb.sort_values("MONTHS_BALANCE")
        .groupby("SK_ID_CURR")["STATUS"]
        .last()
        .rename("BB_STATUS_MOST_RECENT")
        .reset_index()
    )
    return agg.merge(most_recent, on="SK_ID_CURR", how="left")


def aggregate_pos_cash(pos_cash: pd.DataFrame) -> pd.DataFrame:
    completed_flag = (pos_cash["NAME_CONTRACT_STATUS"] == "Completed").astype(int)
    agg = pos_cash.assign(COMPLETED_FLAG=completed_flag).groupby("SK_ID_CURR").agg(
        POS_SK_DPD_MAX=("SK_DPD", "max"),
        POS_SK_DPD_MEAN=("SK_DPD", "mean"),
        POS_SK_DPD_DEF_MAX=("SK_DPD_DEF", "max"),
        POS_SK_DPD_DEF_MEAN=("SK_DPD_DEF", "mean"),
        POS_CNT_INSTALMENT_FUTURE_MEAN=("CNT_INSTALMENT_FUTURE", "mean"),
        POS_RECORD_COUNT=("MONTHS_BALANCE", "count"),
        POS_COMPLETED_COUNT=("COMPLETED_FLAG", "sum"),
    ).reset_index()
    return agg


def aggregate_credit_card(credit_card: pd.DataFrame) -> pd.DataFrame:
    cc = credit_card.copy()
    cc["UTILIZATION"] = cc["AMT_BALANCE"] / cc["AMT_CREDIT_LIMIT_ACTUAL"].replace(0, np.nan)
    drawings_cols = [
        "AMT_DRAWINGS_ATM_CURRENT", "AMT_DRAWINGS_CURRENT",
        "AMT_DRAWINGS_OTHER_CURRENT", "AMT_DRAWINGS_POS_CURRENT",
    ]
    cc["TOTAL_DRAWINGS"] = cc[drawings_cols].sum(axis=1)

    agg = cc.groupby("SK_ID_CURR").agg(
        CC_AMT_BALANCE_MEAN=("AMT_BALANCE", "mean"),
        CC_AMT_BALANCE_MAX=("AMT_BALANCE", "max"),
        CC_UTILIZATION_MEAN=("UTILIZATION", "mean"),
        CC_TOTAL_DRAWINGS_SUM=("TOTAL_DRAWINGS", "sum"),
        CC_TOTAL_DRAWINGS_MEAN=("TOTAL_DRAWINGS", "mean"),
        CC_SK_DPD_MAX=("SK_DPD", "max"),
        CC_SK_DPD_DEF_MAX=("SK_DPD_DEF", "max"),
    ).reset_index()
    return agg


def aggregate_installments(installments: pd.DataFrame) -> pd.DataFrame:
    inst = installments.copy()
    inst["PAYMENT_DELAY"] = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]
    inst["PAYMENT_SHORTFALL"] = inst["AMT_INSTALMENT"] - inst["AMT_PAYMENT"]
    inst["IS_LATE"] = (inst["PAYMENT_DELAY"] > 0).astype(int)

    agg = inst.groupby("SK_ID_CURR").agg(
        INSTAL_PAYMENT_DELAY_MEAN=("PAYMENT_DELAY", "mean"),
        INSTAL_PAYMENT_DELAY_MAX=("PAYMENT_DELAY", "max"),
        INSTAL_LATE_RATE=("IS_LATE", "mean"),
        INSTAL_SHORTFALL_MEAN=("PAYMENT_SHORTFALL", "mean"),
        INSTAL_SHORTFALL_MAX=("PAYMENT_SHORTFALL", "max"),
        INSTAL_COUNT=("NUM_INSTALMENT_NUMBER", "count"),
    ).reset_index()
    return agg


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """Explicit credit/annuity/income ratios. Applied both at training time
    (here) and at inference time (app.py's preprocess_applicant) so the live
    demo actually benefits from the same signal the model was trained and
    monotonic-constrained on — not just an offline-only feature.

    Deliberately does NOT include an annuity/credit ratio. It was tried and
    dropped: even unconstrained, the model kept naturally learning that a
    lower annuity/credit ratio (a bigger loan against the same payment size,
    implying a longer term) predicts lower risk — plausible on its own, but
    it fights AMT_CREDIT's constraint whenever annuity is held fixed while
    credit grows (a realistic demo interaction), reintroducing the exact
    "bigger loan scores safer" inversion this feature set exists to fix.
    Rather than guess at a constraint direction for an admittedly ambiguous
    feature, it's excluded so it can't undermine the two features that do
    have a clear, defensible direction (CREDIT_INCOME_RATIO,
    ANNUITY_INCOME_RATIO)."""
    df = df.copy()
    df["CREDIT_INCOME_RATIO"] = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    df["ANNUITY_INCOME_RATIO"] = df["AMT_ANNUITY"] / df["AMT_INCOME_TOTAL"].replace(0, np.nan)
    df["CREDIT_GOODS_RATIO"] = df["AMT_CREDIT"] / df["AMT_GOODS_PRICE"].replace(0, np.nan)
    return df


# Protected attributes excluded from the feature set (see build_features).
PROTECTED_ATTRIBUTES = ["CODE_GENDER", "NAME_FAMILY_STATUS"]


def build_features(
    bureau: pd.DataFrame,
    prev: pd.DataFrame,
    bureau_balance: pd.DataFrame,
    pos_cash: pd.DataFrame,
    credit_card: pd.DataFrame,
    installments: pd.DataFrame,
    train: pd.DataFrame,
):
    bureau_features = bureau_aggregate(bureau)
    prev_features = aggregate_previous(prev)
    bb_features = aggregate_bureau_balance(bureau_balance, bureau)
    pos_features = aggregate_pos_cash(pos_cash)
    cc_features = aggregate_credit_card(credit_card)
    inst_features = aggregate_installments(installments)

    df = train.merge(bureau_features, on="SK_ID_CURR", how="left")
    df = df.merge(prev_features, on="SK_ID_CURR", how="left")
    df = df.merge(bb_features, on="SK_ID_CURR", how="left")
    df = df.merge(pos_features, on="SK_ID_CURR", how="left")
    df = df.merge(cc_features, on="SK_ID_CURR", how="left")
    df = df.merge(inst_features, on="SK_ID_CURR", how="left")
    df = add_ratio_features(df)

    y = df["TARGET"]
    # CODE_GENDER and NAME_FAMILY_STATUS are protected attributes under fair-lending
    # rules (e.g. the US Equal Credit Opportunity Act) and are never model inputs.
    X = df.drop(columns=["TARGET", "SK_ID_CURR", *PROTECTED_ATTRIBUTES], errors="ignore")
    return X, y


# Features where the diagnostic sweep found non-monotonic or backwards
# behavior and where the correct direction is domain-obvious. Used by
# train.py to build LightGBM's monotone_constraints, and referenced here so
# app.py's preprocess_applicant and train.py stay in agreement about which
# features these are.
#
# Every raw amount that feeds a constrained ratio is constrained alongside
# it, deliberately: constraining only the ratios wasn't enough. A first
# attempt (ratios only) still inverted when AMT_CREDIT moved in lockstep with
# CREDIT_INCOME_RATIO (income held fixed), because the tree could split on
# the unconstrained raw column to route around the ratio's constraint. Adding
# AMT_CREDIT/AMT_ANNUITY fixed that specific path, but a second attempt still
# inverted when AMT_GOODS_PRICE moved in lockstep with AMT_CREDIT (a
# realistic case — the demo form lets a user raise both together) via
# CREDIT_GOODS_RATIO. If every raw amount that can move together with a
# constrained ratio is itself constrained the same direction, the composite
# path is guaranteed non-decreasing regardless of which combination of
# fields a user changes at once.
#
# An annuity/credit ratio was tried here too (constrained, then
# unconstrained) and dropped entirely — see add_ratio_features' docstring for
# why: even unconstrained, the model kept naturally learning a direction that
# fights AMT_CREDIT's constraint on the exact "credit grows, annuity fixed"
# path a real demo user can trigger, so it's not part of the feature set at
# all rather than left in as an unresolved source of the same inversion.
MONOTONE_INCREASING = {
    "CREDIT_INCOME_RATIO", "ANNUITY_INCOME_RATIO", "CREDIT_GOODS_RATIO",
    "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE",
}
MONOTONE_DECREASING = {"EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"}


def monotone_constraints_for(columns) -> list:
    """Build LightGBM's monotone_constraints list in the exact column order
    given — must be computed from the live column order, never hardcoded by
    position, or a reordering would silently apply the wrong constraint to
    the wrong feature."""
    constraints = []
    for col in columns:
        if col in MONOTONE_INCREASING:
            constraints.append(1)
        elif col in MONOTONE_DECREASING:
            constraints.append(-1)
        else:
            constraints.append(0)
    return constraints
