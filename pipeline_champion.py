# ============================================================
# HOME CREDIT DEFAULT RISK — EDA-GROUNDED CHAMPION PIPELINE
#   Dual-Platform Compatible: Google Colab + Kaggle GPU + Local
#
#   Complete Implementation of the 5 Empirical Pillars:
#     1. Bureau Inquiries & Thin-File Anomaly
#        - Dedicated BUREAU_IS_THIN_FILE flag (35% risk spike)
#        - Clean count zero-fill for established borrowers
#        - Thin-file crosses with Age, Credit size, and Employment status
#     2. Pensioner Reality & Demographic Peer Imputation
#        - DAYS_EMPLOYED == 365243 handled logically: active tenure = 0
#        - IS_PENSIONER flag preserving state-guaranteed income stability
#        - Expected pension capacity benchmarked from Education x Region x Gender
#        - Pensioner vulnerability indicators (debt burden & low EXT crosses)
#     3. Behavioral Recency Shocks & Life Instability Index
#        - Discrete recency triggers (<30d phone, <60d ID, <180d registration)
#        - Compound identity churn (Phone + ID + Address registration)
#        - Relative instability index scaled by age
#     4. Household Economic Realities & Financing Depth
#        - Financing depth: Downpayment vs 100% vs Excess Cash Borrowing
#        - Excess cash stats (CONSUMER_EXTRA_CREDIT, EXCESS_CREDIT_RATIO)
#        - Per-capita disposable living buffer post-annuity
#        - Log-differenced scale-invariant income ratios
#     5. The Three External Credit Scores (Maturity, Solvency, Discipline)
#        - Fold-safe independent LightGBM regressors for missing score imputation
#        - Cross-bureau spread (EXT_MAX - EXT_MIN) and harmonic mean
#        - Multi-score disagreement and poor-score warning flags
#        - Debt-service capacity scaled by external credit standing
# ============================================================

import os, sys, gc, time, json, hashlib, warnings, subprocess
from pathlib import Path
from itertools import combinations

# ------------------------------------------------------------
# 0. ENVIRONMENT DETECTION & DUAL-PLATFORM SETUP
# ------------------------------------------------------------
IN_KAGGLE = os.path.exists('/kaggle')
IN_COLAB  = 'google.colab' in sys.modules or os.path.exists('/content')

print(f"[INIT] Platform: {'Kaggle' if IN_KAGGLE else 'Colab' if IN_COLAB else 'Local'}")

def ensure_package(pkg_name, import_name=None):
    if import_name is None:
        import_name = pkg_name
    try:
        __import__(import_name)
    except ImportError:
        print(f"[SETUP] Installing {pkg_name} ...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg_name])

if IN_COLAB or IN_KAGGLE:
    ensure_package('optuna')
    ensure_package('catboost')
    ensure_package('lightgbm')
    ensure_package('xgboost')

import numpy as np
import pandas as pd
import lightgbm as lgb
try:
    import xgboost as xgb
except ImportError:
    xgb = None
try:
    from catboost import CatBoostClassifier
except ImportError:
    CatBoostClassifier = None
import optuna
import joblib
from scipy.optimize import minimize
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import QuantileTransformer
from sklearn.decomposition import TruncatedSVD

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
except ImportError:
    HAS_TORCH = False
    DEVICE = 'cpu'

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ------------------------------------------------------------
# CONFIG
# ------------------------------------------------------------
RANDOM_STATE      = 42
N_SPLITS          = 5
N_TRIALS          = 35          # Optuna trials for LightGBM
LGB_SEEDS         = [42, 7, 2024]
TOP_K_FEATURES    = 320         # Final feature budget
CORR_THRESHOLD    = 0.995       # Drop collinear redundant columns
USE_EXT_IMPUTE    = True        # Fold-safe LightGBM regression for missing EXT_SOURCE
USE_TARGET_ENC    = True        # M-estimate regularized out-of-fold target encoding
USE_KNN           = True        # Out-of-fold kNN target probability features
KNN_KS            = [50, 250, 500]
USE_DAE           = True and HAS_TORCH
DAE_EPOCHS        = 20
NN_EPOCHS         = 25
RUN_CATBOOST      = True
CLASS_WEIGHT_MODE = 'tune'      # Search scale_pos_weight via Optuna
CALIBRATE         = True        # Platt calibration on final probabilities
USE_CACHE         = True

# Setup output directory
if IN_KAGGLE:
    output_dir = Path('/kaggle/working/output')
elif IN_COLAB:
    output_dir = Path('/content/output')
else:
    output_dir = Path('./output')
os.makedirs(output_dir, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def g(df, c):
    """Safe column retrieval, returns all-NaN Series if column is not in df."""
    return df[c] if c in df.columns else pd.Series(np.nan, index=df.index)


def sdiv(a, b):
    """Safe division: x/0 -> NaN."""
    if isinstance(b, np.ndarray):
        b = pd.Series(b, index=a.index if hasattr(a, 'index') else None)
    return a / b.where(b != 0) if hasattr(b, 'where') else a / np.where(b == 0, np.nan, b)


def add(df, d):
    """Concat dictionary of series to dataframe."""
    return pd.concat([df, pd.DataFrame(d, index=df.index)], axis=1)


def rank01(a):
    """Normalize array to [0, 1] rank space."""
    return rankdata(a) / len(a)


# ============================================================
# 1. LOAD DATA (Universal Search Across Kaggle, Colab, Local)
# ============================================================
CANDIDATE_PATHS = [
    '/kaggle/input/datasets/aminebessaad/competition',
    '/kaggle/input/home-credit-default-risk-dataset',
    '/kaggle/input/competition',
    '/content/drive/MyDrive/competition',
    '/content/drive/MyDrive/home-credit',
    '/content/competition',
    '/content',
    './input',
    '.'
]

data_dir = None
for p in CANDIDATE_PATHS:
    if os.path.exists(os.path.join(p, 'train.csv')):
        data_dir = p
        break

if data_dir is None:
    raise FileNotFoundError(f"Could not find train.csv in any candidate path: {CANDIDATE_PATHS}")

log(f"Loading data from: {data_dir}")
train      = pd.read_csv(os.path.join(data_dir, 'train.csv'))
test       = pd.read_csv(os.path.join(data_dir, 'test.csv'))
sample_sub = pd.read_csv(os.path.join(data_dir, 'sample_submission.csv'))
log(f"train shape: {train.shape}  |  test shape: {test.shape}")

y        = train['TARGET'].values.astype(int)
test_ids = test['SK_ID_CURR'].copy()
n_train  = len(train)
POS_RATE  = y.mean()
POS_RATIO = (y == 0).sum() / max((y == 1).sum(), 1)
log(f"Class balance: {int(y.sum())} defaults / {len(y)} rows ({POS_RATE:.2%}) — neg:pos ratio = {POS_RATIO:.1f}:1")

df = pd.concat([train.drop(columns=['TARGET', 'SK_ID_CURR']),
                test.drop(columns=['SK_ID_CURR'])], axis=0, ignore_index=True)
del train, test
gc.collect()

# ============================================================
# 2. PILLAR 1: CREDIT BUREAU INQUIRIES & THIN-FILE ENCODING
# ============================================================
# Missing value in AMT_REQ_CREDIT_BUREAU_* denotes "No Record Found" (Thin-File)
df['BUREAU_IS_THIN_FILE'] = df['AMT_REQ_CREDIT_BUREAU_YEAR'].isna().astype(int)

# For borrowers with a file, fill missing counts with 0 (clean inquiry counts)
bureau_cols = [c for c in df.columns if c.startswith('AMT_REQ_CREDIT_BUREAU_')]
for c in bureau_cols:
    df[c + '_CLEAN'] = df[c].fillna(0)

# Total inquiries across time horizons
df['BUREAU_ENQUIRIES_TOTAL'] = df[[c + '_CLEAN' for c in bureau_cols]].sum(axis=1)

# Recent share of inquiries (Monthly inquiries relative to yearly)
if 'AMT_REQ_CREDIT_BUREAU_MON' in df and 'AMT_REQ_CREDIT_BUREAU_YEAR' in df:
    df['BUREAU_RECENT_RATIO'] = sdiv(df['AMT_REQ_CREDIT_BUREAU_MON_CLEAN'], df['AMT_REQ_CREDIT_BUREAU_YEAR_CLEAN'] + 1.0)

# ============================================================
# 3. PILLAR 2: PENSIONER DEMOGRAPHICS & PEER INCOME IMPUTATION
# ============================================================
# Explicit Pensioner identifier (DAYS_EMPLOYED == 365243 or stated Pensioner)
df['IS_PENSIONER'] = ((df['DAYS_EMPLOYED'] == 365243) | (df['NAME_INCOME_TYPE'] == 'Pensioner')).astype(int)
df['DAYS_EMPLOYED_ANOM'] = (df['DAYS_EMPLOYED'] == 365243).astype(int)

# Separate clean active employment duration:
# For pensioners, active job tenure is 0 (no active employer).
# For working people, clean employment duration in days/years.
df['DAYS_EMPLOYED_CLEAN'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)
df['ACTIVE_JOB_TENURE_YEARS'] = (-df['DAYS_EMPLOYED_CLEAN'] / 365.25).fillna(0)

# Actuarial estimated lifetime career length prior to retirement
applicant_age = -df['DAYS_BIRTH'] / 365.25
retire_age = np.where(df['CODE_GENDER'] == 'F', 58.0, 62.0)
df['ESTIMATED_CAREER_YEARS'] = np.where(
    df['IS_PENSIONER'] == 1,
    np.clip(applicant_age - 20.0, 5.0, retire_age - 20.0),
    df['ACTIVE_JOB_TENURE_YEARS']
)

# Standardize categorical sentinels
if 'OWN_CAR_AGE' in df:
    df['OWN_CAR_AGE'] = df['OWN_CAR_AGE'].where(df['OWN_CAR_AGE'] <= 60, np.nan)

for c in ['ORGANIZATION_TYPE', 'NAME_FAMILY_STATUS', 'CODE_GENDER']:
    if c in df:
        df[c] = df[c].replace({'XNA': np.nan, 'Unknown': np.nan})

if 'CODE_GENDER' in df:
    df['CODE_GENDER'] = df['CODE_GENDER'].map({'M': 1, 'F': 0})

if 'NAME_EDUCATION_TYPE' in df:
    df['EDU_ORD'] = df['NAME_EDUCATION_TYPE'].map({
        'Lower secondary': 0, 'Secondary / secondary special': 1,
        'Incomplete higher': 2, 'Higher education': 3, 'Academic degree': 4
    })

# Raw file missingness count
df['NAN_COUNT'] = df.isna().sum(axis=1)

# Demographic Peer Pension & Income Benchmarking:
# Group median income across Education x Region x Gender
peer_key = df['NAME_EDUCATION_TYPE'].astype(str) + '_' + df['REGION_RATING_CLIENT'].astype(str) + '_' + df['CODE_GENDER'].astype(str)
peer_income_median = df.groupby(peer_key)['AMT_INCOME_TOTAL'].transform('median')
df['INCOME_TO_PEER_BENCHMARK'] = sdiv(df['AMT_INCOME_TOTAL'], peer_income_median)

# ============================================================
# 4. PILLAR 3: BEHAVIORAL RECENCY & LIFE INSTABILITY SHOCKS
# ============================================================
AGE = -df['DAYS_BIRTH'] / 365.25
df['AGE_YEARS'] = AGE

# Discrete behavioral recency shocks
df['PHONE_CHANGED_RECENTLY']           = (g(df, 'DAYS_LAST_PHONE_CHANGE') > -30).astype(int)
df['PHONE_CHANGED_DAY_OF_APPLICATION'] = (g(df, 'DAYS_LAST_PHONE_CHANGE') == 0).astype(int)
df['PHONE_STABLE_3Y']                  = (g(df, 'DAYS_LAST_PHONE_CHANGE') < -1095).astype(int)
df['PHONE_RECENT_1Y']                  = (g(df, 'DAYS_LAST_PHONE_CHANGE') >= -365).astype(int)
df['ID_CHANGED_RECENTLY']              = (g(df, 'DAYS_ID_PUBLISH') > -60).astype(int)
df['REGISTRATION_RECENT']              = (g(df, 'DAYS_REGISTRATION') > -180).astype(int)
df['FLAG_NO_WORK_PHONE']               = ((g(df, 'FLAG_WORK_PHONE') == 0) & (df['IS_PENSIONER'] == 0)).astype(int)
df['CONTACT_TRIO']                     = df['FLAG_MOBIL'].astype(str) + '_' + df['FLAG_EMP_PHONE'].astype(str) + '_' + df['FLAG_WORK_PHONE'].astype(str)

# Composite Life Instability Score (0 to 4)
df['INSTABILITY_SHOCK_SCORE'] = (
    df['PHONE_CHANGED_RECENTLY'] +
    df['ID_CHANGED_RECENTLY'] +
    df['REGISTRATION_RECENT'] +
    df['FLAG_NO_WORK_PHONE']
)
df['DOUBLE_INSTABILITY_SHOCK'] = (df['INSTABILITY_SHOCK_SCORE'] >= 2).astype(int)

# Compound acute identity churn (Phone + ID changed simultaneously)
df['ACUTE_IDENTITY_CHURN'] = (df['PHONE_CHANGED_RECENTLY'] & df['ID_CHANGED_RECENTLY']).astype(int)

# Instability relative to borrower age
df['INSTABILITY_TO_AGE'] = sdiv(df['INSTABILITY_SHOCK_SCORE'], AGE)

# Additional temporal stability metrics
d_temporal = {
    'PHONE_CHANGE_RATIO': sdiv(g(df, 'DAYS_LAST_PHONE_CHANGE'), df['DAYS_BIRTH']),
    'ID_PUBLISH_RATIO': sdiv(df['DAYS_ID_PUBLISH'], df['DAYS_BIRTH']),
    'REGISTRATION_RATIO': sdiv(df['DAYS_REGISTRATION'], df['DAYS_BIRTH']),
    'ID_MINUS_REGISTRATION': (df['DAYS_ID_PUBLISH'] - df['DAYS_REGISTRATION']) / 365.25,
    'CAR_AGE_PER_AGE': sdiv(g(df, 'OWN_CAR_AGE'), AGE),
    'CAR_AGE_PER_TENURE': sdiv(g(df, 'OWN_CAR_AGE'), df['ESTIMATED_CAREER_YEARS']),
    'EMP_TO_AGE_RATIO': sdiv(df['ACTIVE_JOB_TENURE_YEARS'], (df['AGE_YEARS'] - 18.0).clip(lower=1.0)),
    'CAR_AGE_TO_CLIENT_AGE': sdiv(g(df, 'OWN_CAR_AGE'), df['AGE_YEARS']),
    'PHONE_MINUS_REG': (df['DAYS_LAST_PHONE_CHANGE'] - df['DAYS_REGISTRATION']) / 365.25,
}
df = add(df, d_temporal)

# Thin-file cross interactions
df['THIN_FILE_x_AGE']          = df['BUREAU_IS_THIN_FILE'] * AGE
df['THIN_FILE_x_WORKING']      = df['BUREAU_IS_THIN_FILE'] * (df['NAME_INCOME_TYPE'] == 'Working').astype(int)
df['THIN_FILE_x_CREDIT']       = df['BUREAU_IS_THIN_FILE'] * df['AMT_CREDIT']
df['THIN_FILE_YOUNG_BORROWER'] = ((df['BUREAU_IS_THIN_FILE'] == 1) & (AGE < 30.0)).astype(int)

# ============================================================
# 5. PILLAR 4: HOUSEHOLD ECONOMIC REALITIES & FINANCING DEPTH
# ============================================================
cr, an, gp, inc = df['AMT_CREDIT'], df['AMT_ANNUITY'], df['AMT_GOODS_PRICE'], df['AMT_INCOME_TOTAL']
fam, chl = g(df, 'CNT_FAM_MEMBERS').fillna(1).clip(lower=1), g(df, 'CNT_CHILDREN').fillna(0)
pr_calc = sdiv(an, cr)
dti_calc = sdiv(cr, inc)
log_dti = np.log1p(dti_calc)

d_fin = {
    # Financing Depth & Downpayment
    'CONSUMER_EXTRA_CREDIT':  cr - gp,                          # Excess cash borrowed above goods
    'IS_EXCESS_BORROWING':    (cr > gp).astype(int),            # 64.8% of borrowers take extra cash
    'EXCESS_CASH_OVER_25PCT': (sdiv(cr - gp, gp) > 0.25).astype(int), # Cash extraction danger zone (12.21% default)
    'IS_DOWNPAYMENT_PAID':    (cr < gp).astype(int),            # Skin in the game flag
    'DOWNPAYMENT_PCT':        sdiv(gp - cr, gp),                # Downpayment percentage
    'EXCESS_CREDIT_RATIO':    sdiv(cr - gp, gp),                # Excess cash ratio
    'CREDIT_GOODS_RATIO':     sdiv(cr, gp),
    'OVER_BORROW_PCT':        sdiv(cr - gp, gp).clip(lower=0),
    'EXTREME_OVER_BORROW':    (cr > 1.30 * gp).astype(int),
    'EXACT_GOODS_MATCH':      (cr == gp).astype(int),

    # Core Payment Burden
    'PAYMENT_RATE':            pr_calc,                          # Olivier's #1 feature
    'PAYMENT_RATE_BELL_SHAPE': np.exp(-((pr_calc - 0.068) ** 2) / (2 * (0.018 ** 2))),
    'PAYMENT_RATE_PARABOLA':   (pr_calc - 0.068) ** 2,
    'CREDIT_TERM':             sdiv(cr, an),                     # Loan duration in months
    'CREDIT_INCOME_RATIO':     dti_calc,
    'DTI_VETTING_BELL_SHAPE':  np.exp(-((log_dti - 1.45) ** 2) / (2 * (0.35 ** 2))),
    'DTI_VETTING_PARABOLA':    (log_dti - 1.45) ** 2,
    'ANNUITY_INCOME_RATIO':    sdiv(an, inc),

    # Disposable Living Cash Flow Buffer
    'DISPOSABLE_INCOME':            inc - an,                  # Net cash flow post-annuity
    'DISPOSABLE_PER_CAPITA':        sdiv(inc - an, fam),       # Net living buffer per dependent
    'INCOME_PER_PERSON':            sdiv(inc, fam),
    'CREDIT_PER_PERSON':            sdiv(cr, fam),
    'ANNUITY_PER_PERSON':           sdiv(an, fam),
    'CHILDREN_RATIO':               sdiv(chl, fam),
    'INCOME_PER_CHILD':             inc / (chl + 1),

    # Log-differenced scale-invariant ratios (stabilizes 13.5M outliers)
    'LOG_CREDIT_TO_INCOME':  np.log1p(cr) - np.log1p(inc),
    'LOG_ANNUITY_TO_INCOME': np.log1p(an) - np.log1p(inc),
    'LOG_GOODS_TO_INCOME':   np.log1p(gp) - np.log1p(inc),
    'LOG_CREDIT_TERM':       np.log1p(cr) - np.log1p(an),

    # Behavioral salary reporting flag
    'INCOME_IS_ROUND_50K':   (inc % 50000 == 0).astype(int),

    # Pensioner financial vulnerability crosses
    'PENSIONER_DEBT_BURDEN': df['IS_PENSIONER'] * sdiv(an, inc),

    # Contract Type Loan Scale Interactions
    'IS_CASH_LOAN':          (df['NAME_CONTRACT_TYPE'] == 'Cash loans').astype(int),
    'CASH_LOAN_x_CREDIT':    (df['NAME_CONTRACT_TYPE'] == 'Cash loans').astype(int) * cr,
    'CASH_LOAN_x_ANNUITY':   (df['NAME_CONTRACT_TYPE'] == 'Cash loans').astype(int) * an,
    'CASH_CREDIT_BELL_SHAPE': (df['NAME_CONTRACT_TYPE'] == 'Cash loans').astype(int) * np.exp(-((np.log1p(cr) - 13.199) ** 2) / (2 * (0.65 ** 2))),
    'CASH_CREDIT_PARABOLA':   (df['NAME_CONTRACT_TYPE'] == 'Cash loans').astype(int) * ((np.log1p(cr) - 13.199) ** 2),
    'PRIME_REVOLVING_CREDIT': ((df['NAME_CONTRACT_TYPE'] == 'Revolving loans') & (cr >= 450000)).astype(int),

    # Family Structure & Demographic Vulnerabilities
    'SINGLE_MOTHER_FLAG':       ((df['CODE_GENDER'] == 0) & (df['NAME_FAMILY_STATUS'].isin(['Single / not married', 'Civil marriage', 'Separated'])) & (chl > 0)).astype(int),
    'CHILDREN_PER_ACTIVE_AGE':  (chl * (df['AGE_YEARS'] < 50)).astype(float),
    'HAS_CHILDREN_AND_OLDER':   ((chl > 0) & (df['AGE_YEARS'] >= 50)).astype(int),
    'GENDER_x_CREDIT_BURDEN':   df['CODE_GENDER'].fillna(0) * sdiv(cr, inc),

    # Debt Leverage & Severe Cash Flow Strain Flags
    'IS_HIGH_LEVERAGE':      (sdiv(cr, inc) > 5.0).astype(int),
    'IS_SEVERE_BURDEN':      (sdiv(an, inc) > 0.35).astype(int),
}
df = add(df, d_fin)

# Category-Specific Income Percentile Signals
inc_pct_in_type = df.groupby('NAME_INCOME_TYPE')['AMT_INCOME_TOTAL'].rank(pct=True)
df['INCOME_PERCENTILE_IN_TYPE'] = inc_pct_in_type
df['IS_TOP_TIER_PROFESSIONAL'] = (
    (df['NAME_INCOME_TYPE'].isin(['State servant', 'Commercial associate'])) &
    (inc_pct_in_type >= 0.90)
).astype(int)
df['IS_LOW_INCOME_WORKER'] = (
    (df['NAME_INCOME_TYPE'] == 'Working') &
    (inc_pct_in_type <= 0.10)
).astype(int)

# ------------------------------------------------------------
# BATCH 2: REFINED DEMOGRAPHIC, HOUSING, TENURE & CONTACT SIGNALS
# ------------------------------------------------------------
d_batch2 = {
    # Family Status & Widow Specifics
    'YOUNG_WIDOW_WITH_KIDS':   ((df['CODE_GENDER'] == 0) & (df['NAME_FAMILY_STATUS'] == 'Widow') & (df['AGE_YEARS'] < 50) & (chl > 0)).astype(int),
    'ELDERLY_WIDOW':           ((df['CODE_GENDER'] == 0) & (df['NAME_FAMILY_STATUS'] == 'Widow') & (df['AGE_YEARS'] >= 60)).astype(int),
    'UNMARRIED_MALE':          ((df['CODE_GENDER'] == 1) & (df['NAME_FAMILY_STATUS'].isin(['Single / not married', 'Civil marriage', 'Separated']))).astype(int),
    'MARRIED_MALE':            ((df['CODE_GENDER'] == 1) & (df['NAME_FAMILY_STATUS'] == 'Married')).astype(int),
    'SINGLE_FATHER_FLAG':      ((df['CODE_GENDER'] == 1) & ((fam - chl) == 1) & (chl > 0)).astype(int),
    'YOUNG_UNMARRIED_MALE':    ((df['CODE_GENDER'] == 1) & (df['AGE_YEARS'] < 35) & (df['NAME_FAMILY_STATUS'].isin(['Single / not married', 'Civil marriage', 'Separated']))).astype(int),
    'MALE_WIDOWER':            ((df['CODE_GENDER'] == 1) & (df['NAME_FAMILY_STATUS'] == 'Widow')).astype(int),
    'MALE_YOUTH_RISK':         ((df['CODE_GENDER'] == 1).astype(int) * (70.0 - df['AGE_YEARS'])).astype(float),
    'UNMARRIED_MALE_HIGH_DTI': ((df['CODE_GENDER'] == 1) & (df['NAME_FAMILY_STATUS'].isin(['Single / not married', 'Civil marriage', 'Separated'])) & (sdiv(cr, inc) > 3.0)).astype(int),

    # Housing Vulnerability & Stability
    'IS_RENTER':             (df['NAME_HOUSING_TYPE'] == 'Rented apartment').astype(int),
    'LIVES_WITH_PARENTS':    (df['NAME_HOUSING_TYPE'] == 'With parents').astype(int),
    'IS_HOMEOWNER':          (df['NAME_HOUSING_TYPE'] == 'House / apartment').astype(int),
    'IS_MUNICIPAL_HOUSING':  (df['NAME_HOUSING_TYPE'] == 'Municipal apartment').astype(int),

    # Education Tier Extremes
    'IS_HIGHER_EDUCATION':   df['NAME_EDUCATION_TYPE'].isin(['Higher education', 'Academic degree']).astype(int),
    'IS_LOWER_SECONDARY':    (df['NAME_EDUCATION_TYPE'] == 'Lower secondary').astype(int),

    # Housing & Education Cross-Interactions
    'RENTER_HIGH_DTI':       ((df['NAME_HOUSING_TYPE'] == 'Rented apartment') & (sdiv(cr, inc) > 3.0)).astype(int),
    'HOMEOWNER_HIGH_EDU':    ((df['NAME_HOUSING_TYPE'] == 'House / apartment') & (df['NAME_EDUCATION_TYPE'].isin(['Higher education', 'Academic degree']))).astype(int),

    # Active Job Tenure & Career Stickiness
    'IS_TENURED_WORKER':       ((df['IS_PENSIONER'] == 0) & (df['ACTIVE_JOB_TENURE_YEARS'] >= 10.0)).astype(int),
    'IS_PROBATIONARY_WORKER':  ((df['IS_PENSIONER'] == 0) & (df['ACTIVE_JOB_TENURE_YEARS'] < 1.0)).astype(int),
    'IS_SHORT_TENURE':         ((df['IS_PENSIONER'] == 0) & (df['ACTIVE_JOB_TENURE_YEARS'] < 5.0)).astype(int),
    'TENURE_5Y_EXP_DECAY':     np.where(df['IS_PENSIONER'] == 0, np.exp(-df['ACTIVE_JOB_TENURE_YEARS'] / 5.0), 0.0),
    'JOB_TENURE_TO_ADULT_AGE': sdiv(df['ACTIVE_JOB_TENURE_YEARS'], (df['AGE_YEARS'] - 18.0).clip(lower=1.0)),

    # Registration Anchoring
    'REGISTRATION_ROOTED':        (-df['DAYS_REGISTRATION'] / 365.25 >= 10.0).astype(int),
    'REGISTRATION_RECENT_1Y':     (-df['DAYS_REGISTRATION'] / 365.25 < 1.0).astype(int),
    'ACUTE_REGISTRATION_CHURN':   (-df['DAYS_REGISTRATION'] / 365.25 < 0.5).astype(int),
    'SIMULTANEOUS_IDENTITY_CHURN':(np.abs(df['DAYS_ID_PUBLISH'] - df['DAYS_REGISTRATION']) < 90).astype(int),

    # Vehicle Maintenance Burden vs Modern Affluence
    'HAS_CAR':               df['OWN_CAR_AGE'].notna().astype(int),
    'OLD_CAR_BURDEN':        (df['OWN_CAR_AGE'] >= 15.0).astype(int),
    'NEW_CAR_AFFLUENCE':     ((df['OWN_CAR_AGE'].notna()) & (df['OWN_CAR_AGE'] <= 7.0)).astype(int),
    'YOUNG_DRIVER_OLD_CAR':  ((df['AGE_YEARS'] < 35) & (df['OWN_CAR_AGE'] >= 15.0)).astype(int),
    'CAR_AGE_TO_INCOME':     sdiv(df['OWN_CAR_AGE'], np.log1p(df['AMT_INCOME_TOTAL'])),

    # Geography & Contactability Integrity
    'IS_METRO_CITY':             (df['REGION_POPULATION_RELATIVE'] >= 0.03).astype(int),
    'RURAL_IMPOVERISHED_REGION': ((df['REGION_POPULATION_RELATIVE'] < 0.01) & (df['REGION_RATING_CLIENT'] == 3)).astype(int),
    'METRO_PRIME_ELITE':         ((df['REGION_POPULATION_RELATIVE'] >= 0.03) & (df['REGION_RATING_CLIENT'] == 1)).astype(int),
    'CONTACT_INTEGRITY_RISK': (
        ((g(df, 'FLAG_EMP_PHONE') == 0) & (df['IS_PENSIONER'] == 0)).astype(int) +
        (g(df, 'FLAG_WORK_PHONE') == 0).astype(int) +
        (g(df, 'DAYS_LAST_PHONE_CHANGE') > -30).astype(int)
    ),
}
df = add(df, d_batch2)

# Social circle ratios
if 'DEF_30_CNT_SOCIAL_CIRCLE' in df and 'OBS_30_CNT_SOCIAL_CIRCLE' in df:
    df['DEF30_RATIO'] = sdiv(df['DEF_30_CNT_SOCIAL_CIRCLE'], df['OBS_30_CNT_SOCIAL_CIRCLE'])
if 'DEF_60_CNT_SOCIAL_CIRCLE' in df and 'OBS_60_CNT_SOCIAL_CIRCLE' in df:
    df['DEF60_RATIO'] = sdiv(df['DEF_60_CNT_SOCIAL_CIRCLE'], df['OBS_60_CNT_SOCIAL_CIRCLE'])

# Contact flags and regional interactions
df['PHONE_FLAGS_SUM']     = g(df, 'FLAG_EMP_PHONE') + g(df, 'FLAG_WORK_PHONE') + g(df, 'FLAG_MOBIL')
df['REGION_RATING_x_POP'] = g(df, 'REGION_RATING_CLIENT') * g(df, 'REGION_POPULATION_RELATIVE')

# ------------------------------------------------------------
# BATCH 3: OCCUPATION CLASSES, INDUSTRY INTERACTIONS, REGION POVERTY & INQUIRY VELOCITY
# ------------------------------------------------------------
high_risk_occ = ['Low-skill Laborers', 'Waiters/barmen staff', 'Drivers', 'Security staff', 'Laborers', 'Cooking staff', 'Sales staff', 'Cleaning staff']
executive_occ = ['Managers', 'Accountants', 'High skill tech staff', 'Core staff']

d_batch3 = {
    # 1. Socioeconomic Occupation Tiers
    'OCC_HIGH_RISK_MANUAL': df['OCCUPATION_TYPE'].isin(high_risk_occ).astype(int),
    'OCC_EXECUTIVE_PROF':   df['OCCUPATION_TYPE'].isin(executive_occ).astype(int),
    'OCC_IS_DRIVER':        (df['OCCUPATION_TYPE'] == 'Drivers').astype(int),
    'OCC_IS_ACCOUNTANT':    (df['OCCUPATION_TYPE'] == 'Accountants').astype(int),

    # 2. Industry Macro-Sectors
    'ORG_HIGH_RISK_SECTOR': df['ORGANIZATION_TYPE'].astype(str).str.contains('Construction|Agriculture|Transport', na=False).astype(int),
    'ORG_STABLE_SECTOR':    df['ORGANIZATION_TYPE'].astype(str).str.contains('Bank|Insurance|School|University|Medicine|Police|Military|Government', na=False).astype(int),

    # 3. Industry x Title Interactions (Manager in Banking 1.37% vs Construction 7.93%)
    'MGR_IN_PRIME_SECTOR':  ((df['OCCUPATION_TYPE'] == 'Managers') & df['ORGANIZATION_TYPE'].astype(str).str.contains('Bank|Insurance|School|University', na=False)).astype(int),
    'MGR_IN_RISKY_SECTOR':  ((df['OCCUPATION_TYPE'] == 'Managers') & df['ORGANIZATION_TYPE'].astype(str).str.contains('Construction|Transport|Trade', na=False)).astype(int),

    # 4. Regional Rating Interplay & High-Risk Borrowing
    'REGION_RATING_1_FLAG': (df['REGION_RATING_CLIENT'] == 1).astype(int),
    'REGION_RATING_3_FLAG': (df['REGION_RATING_CLIENT'] == 3).astype(int),
    'POOR_REGION_x_LARGE_LOAN': ((df['REGION_RATING_CLIENT'] == 3) & (df['AMT_CREDIT'] >= 800000)).astype(int),
    'REGION_RATING_to_INCOME':  sdiv(df['REGION_RATING_CLIENT'], np.log1p(df['AMT_INCOME_TOTAL'])),

    # 5. Credit Bureau Inquiries: Velocity, Surge, and History
    'BUREAU_INQUIRY_VELOCITY_MON': sdiv(df['AMT_REQ_CREDIT_BUREAU_MON_CLEAN'], df['AMT_REQ_CREDIT_BUREAU_YEAR_CLEAN'] + 1.0),
    'BUREAU_INQUIRY_VELOCITY_QRT': sdiv(df['AMT_REQ_CREDIT_BUREAU_QRT_CLEAN'], df['AMT_REQ_CREDIT_BUREAU_YEAR_CLEAN'] + 1.0),
    'BUREAU_QRT_SURGE':            (df['AMT_REQ_CREDIT_BUREAU_QRT_CLEAN'] > 1).astype(int),
    'DESPERATE_CREDIT_SHOPPING':   (df['AMT_REQ_CREDIT_BUREAU_QRT_CLEAN'] >= 4).astype(int),
    'BUREAU_CALM_HISTORY':         ((df['AMT_REQ_CREDIT_BUREAU_YEAR_CLEAN'] > 0) & (df['AMT_REQ_CREDIT_BUREAU_MON_CLEAN'] == 0) & (df['AMT_REQ_CREDIT_BUREAU_QRT_CLEAN'] == 0)).astype(int),
    'BUREAU_RECENT_ACCELERATION':  ((df['AMT_REQ_CREDIT_BUREAU_MON_CLEAN'] > 0) & (df['AMT_REQ_CREDIT_BUREAU_MON_CLEAN'] >= df['AMT_REQ_CREDIT_BUREAU_QRT_CLEAN'])).astype(int),

    # 6. Contact & Loan Magnitude Cross
    'PHONE_CHANGED_x_LARGE_LOAN':  ((g(df, 'DAYS_LAST_PHONE_CHANGE') > -30) & (df['AMT_CREDIT'] >= 800000)).astype(int),
}
df = add(df, d_batch3)

log(f"Base + 4 Pillars engineered: {df.shape[1]} columns")

# ============================================================
# 6. PILLAR 5: EXTERNAL CREDIT BUREAU SCORES & DISPERSION
# ============================================================
EXT = [c for c in ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3'] if c in df.columns]

if USE_EXT_IMPUTE and EXT:
    log("Imputing missing EXT_SOURCE scores via chained out-of-fold LightGBM Regressors ...")
    feat_cols = [c for c in df.select_dtypes('number').columns
                 if not c.startswith('EXT_SOURCE') and c not in ['IS_PENSIONER', 'DAYS_EMPLOYED_ANOM']]
    Xf = df[feat_cols].replace([np.inf, -np.inf], np.nan).astype('float32')
    out_ext = {}
    # Sequential chained imputation: least missing first to enrich subsequent predictors
    chain_order = [c for c in ['EXT_SOURCE_2', 'EXT_SOURCE_3', 'EXT_SOURCE_1'] if c in EXT]
    for c in chain_order:
        obs = df[c].notna().to_numpy()
        obs_idx = np.where(obs)[0]
        miss_idx = np.where(~obs)[0]
        pred = np.zeros(len(df))
        for tr_i, va_i in KFold(3, shuffle=True, random_state=RANDOM_STATE).split(obs_idx):
            m = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.06, num_leaves=31,
                                  colsample_bytree=0.6, subsample=0.8, subsample_freq=1,
                                  min_child_samples=40, verbose=-1, n_jobs=-1,
                                  random_state=RANDOM_STATE)
            m.fit(Xf.iloc[obs_idx[tr_i]], df[c].iloc[obs_idx[tr_i]])
            pred[obs_idx[va_i]] = m.predict(Xf.iloc[obs_idx[va_i]])
            if len(miss_idx):
                pred[miss_idx] += m.predict(Xf.iloc[miss_idx]) / 3
        out_ext[f'{c}_PRED']  = pred
        out_ext[f'{c}_IMP']   = df[c].where(obs, pred)
        out_ext[f'{c}_RESID'] = df[c] - pred
        Xf[f'{c}_IMP']        = out_ext[f'{c}_IMP'].values.astype('float32')
    df = add(df, out_ext)
    del Xf
else:
    for c in EXT:
        df[f'{c}_IMP'] = df[c].fillna(df[c].median())

EXT_IMP = [f'{c}_IMP' for c in EXT]

# External score dispersion, harmonic penalty, and bureau disagreement
d_ext = {}
if EXT:
    E, EI = df[EXT], df[EXT_IMP]
    d_ext.update({
        'EXT_COUNT_OBSERVED': E.notna().sum(axis=1),
        'EXT_NAN_COUNT':      E.isna().sum(axis=1),
        'EXT_RAW_MEAN':       E.mean(axis=1),
        'EXT_IMP_MEAN':       EI.mean(axis=1),
        'EXT_IMP_STD':        EI.std(axis=1),
        'EXT_IMP_MIN':        EI.min(axis=1),
        'EXT_IMP_MAX':        EI.max(axis=1),
        'EXT_MAX_MIN_DIFF':   EI.max(axis=1) - EI.min(axis=1),
        'EXT_IMP_PROD':       EI.prod(axis=1),
    })
    # Harmonic mean severely penalizes an applicant with even one bad score
    d_ext['EXT_HARMONIC'] = 3.0 / (
        1.0 / (df['EXT_SOURCE_1_IMP'] + 1e-4) +
        1.0 / (df['EXT_SOURCE_2_IMP'] + 1e-4) +
        1.0 / (df['EXT_SOURCE_3_IMP'] + 1e-4)
    )
    # Weighted bureau composite (emphasizing EXT2 and EXT3)
    d_ext['EXT_WEIGHTED'] = (
        0.20 * df['EXT_SOURCE_1_IMP'] +
        0.35 * df['EXT_SOURCE_2_IMP'] +
        0.45 * df['EXT_SOURCE_3_IMP']
    )
    # Binary alert: Poor risk indicators (< 0.35 threshold)
    d_ext['EXT_POOR_COUNT']   = (EI < 0.35).sum(axis=1)
    d_ext['EXT2_AND_EXT3_POOR'] = ((df['EXT_SOURCE_2_IMP'] < 0.35) & (df['EXT_SOURCE_3_IMP'] < 0.35)).astype(int)
    d_ext['EXT3_RISK_CLIFF'] = (df['EXT_SOURCE_3_IMP'] < 0.15).astype(int)
    d_ext['EXT2_RISK_CLIFF'] = (df['EXT_SOURCE_2_IMP'] < 0.15).astype(int)
    d_ext['EXT_SEVERE_DISAGREEMENT'] = (d_ext['EXT_MAX_MIN_DIFF'] > 0.32).astype(int)

    # Cross bureau pairs
    for (i, a), (j, b) in combinations(list(enumerate(EXT, 1)), 2):
        d_ext[f'ES{i}{j}_PROD']  = df[f'{a}_IMP'] * df[f'{b}_IMP']
        d_ext[f'ES{i}{j}_DIFF']  = df[f'{a}_IMP'] - df[f'{b}_IMP']
        d_ext[f'ES{i}{j}_RATIO'] = sdiv(df[f'{a}_IMP'], df[f'{b}_IMP'])

df = add(df, d_ext)

# Financial leverage scaled by bureau credit rating & Compensatory Stability Surfaces
_career_frac = sdiv(df['ACTIVE_JOB_TENURE_YEARS'], (df['AGE_YEARS'] - 18.0).clip(lower=1.0)).clip(lower=0.0, upper=1.0)
_stab = pd.Series(np.where(df['IS_PENSIONER'] == 1, 0.75, _career_frac.fillna(0.15)), index=df.index)
_ext_norm = df['EXT_IMP_MEAN'].clip(0.0, 1.0)
_dti = sdiv(df['AMT_CREDIT'], df['AMT_INCOME_TOTAL']).fillna(0.0)
_annuity_inc = sdiv(df['AMT_ANNUITY'], df['AMT_INCOME_TOTAL']).fillna(0.0)
_overborrow = sdiv(df['AMT_CREDIT'], df['AMT_GOODS_PRICE']).fillna(1.0)

# Youth & Career Prospects Engine (DAYS_BIRTH De-biasing)
_is_high_edu = df['NAME_EDUCATION_TYPE'].isin(['Higher education', 'Academic degree']).astype(int)
_is_prof_job = df['OCCUPATION_TYPE'].isin(['Accountants', 'Managers', 'Core staff', 'High skill tech staff']).astype(int)
_good_career = ((_is_high_edu == 1) | (_is_prof_job == 1)).astype(int)
_age_bins = pd.cut(df['AGE_YEARS'], bins=[18, 25, 30, 35, 40, 50, 60, 100])
_inc_by_age = df.groupby(_age_bins, observed=False)['AMT_INCOME_TOTAL'].transform('median')
_inc_age_surplus = sdiv(df['AMT_INCOME_TOTAL'], _inc_by_age).clip(upper=4.0)

_is_young = (df['AGE_YEARS'] < 38).astype(int)
_career_density = _career_frac
_young_career_momentum = _is_young * _good_career * _career_density * _inc_age_surplus
_young_dense_career = (_is_young & (_career_density > 0.40) & (_good_career == 1)).astype(int)

d_ext_cross = {
    'PAYMENT_RATE_to_EXT_MEAN': sdiv(df['PAYMENT_RATE'], df['EXT_IMP_MEAN']),
    'CREDIT_TO_EXT_MEAN':       sdiv(df['AMT_CREDIT'], df['EXT_IMP_MEAN']),
    'ANNUITY_TO_EXT_MEAN':      sdiv(df['AMT_ANNUITY'], df['EXT_IMP_MEAN']),
    'DAYS_BIRTH_x_EXT2':        df['DAYS_BIRTH'] * df['EXT_SOURCE_2_IMP'],
    'DAYS_BIRTH_x_EXT3':        df['DAYS_BIRTH'] * df['EXT_SOURCE_3_IMP'],
    'PAYMENT_RATE_x_EXT2':      df['PAYMENT_RATE'] * df['EXT_SOURCE_2_IMP'],
    'PAYMENT_RATE_x_EXT3':      df['PAYMENT_RATE'] * df['EXT_SOURCE_3_IMP'],
    'PENSIONER_x_POOR_EXT':     df['IS_PENSIONER'] * df['EXT2_AND_EXT3_POOR'],
    'PENSIONER_SEVERE_DISTRESS': ((df['IS_PENSIONER'] == 1) & (df['EXT_IMP_MEAN'] < 0.25)).astype(int),
    'YOUNG_LOW_EDU_POOR_EXT3':   ((df['AGE_YEARS'] < 35) & (df['NAME_EDUCATION_TYPE'].isin(['Secondary / secondary special', 'Lower secondary'])) & (df['EXT_SOURCE_3_IMP'] < 0.35)).astype(int),
    'OVER_BORROW_POOR_EXT2':     ((df['AMT_CREDIT'] > 1.25 * df['AMT_GOODS_PRICE']) & (df['EXT_SOURCE_2_IMP'] < 0.35)).astype(int),
    'OVER_BORROW_POOR_EXT3':     ((df['AMT_CREDIT'] > 1.25 * df['AMT_GOODS_PRICE']) & (df['EXT_SOURCE_3_IMP'] < 0.35)).astype(int),
    # False Positive Protection Surfaces
    'EMPLOYMENT_STABILITY_INDEX': _stab,
    'STABILITY_RESCUE_SCORE':    _ext_norm + _stab * (1.0 - _ext_norm) * 0.60 - (1.0 - _stab) * _ext_norm * 0.20,
    'DOUBLE_TOXIC_RISK':         (1.0 - _ext_norm) * (1.0 - _stab),
    # Youth & Career Momentum Signals (DAYS_BIRTH De-biasing)
    'CAREER_DENSITY':            _career_density,
    'YOUNG_CAREER_MOMENTUM':     _young_career_momentum,
    'YOUNG_DENSE_CAREER':        _young_dense_career,
    'INCOME_AGE_SURPLUS':        _inc_age_surplus,
    # Pruned & Calibrated False Negative Signals (Eliminates over-penalizing normal home loans)
    'EXT_DEBT_FATIGUE':          _ext_norm * np.exp(-0.15 * _dti.clip(upper=15.0)),
    'OVERCONFIDENCE_BURDEN':     _ext_norm * _annuity_inc * _overborrow,
    'HIGH_EXT_LEVERAGE_CLIFF':   _ext_norm * (_dti - 5.0).clip(lower=0.0),
}
df = add(df, d_ext_cross)
log(f"All 5 Pillars + EXT Interactions added: {df.shape[1]} columns")

# ============================================================
# 5C. 3 CUSTOMER-SPECIFIC PERSONALIZED ADJUSTED EXTERNAL COLUMNS
# ============================================================
# Column 1: EXT_SOURCE_1_ADJUSTED (Age, Career & Identity Maturity Personalized Adjustment)
_age_bins_ext = pd.cut(df['AGE_YEARS'], bins=[18, 25, 30, 35, 45, 55, 65, 100])
_exp_ext1_age = df['EXT_SOURCE_1_IMP'].groupby(_age_bins_ext, observed=False).transform('median')
_ext1_age_diff = df['EXT_SOURCE_1_IMP'] - _exp_ext1_age

_phone_yrs_adj  = g(df, 'DAYS_LAST_PHONE_CHANGE').abs() / 365.25
_reg_yrs_adj    = g(df, 'DAYS_REGISTRATION').abs() / 365.25
_tenure_yrs_adj = df['ACTIVE_JOB_TENURE_YEARS']

_ext1_bonus = (
    (_tenure_yrs_adj / 8.0).clip(lower=0.0, upper=1.0) * 0.05 +
    (df['IS_PENSIONER'] == 1).astype(float) * 0.04 +
    (_phone_yrs_adj / 4.0).clip(lower=0.0, upper=1.0) * 0.03 +
    (_reg_yrs_adj / 8.0).clip(lower=0.0, upper=1.0) * 0.02
)
_ext1_penalty = (
    ((df['AGE_YEARS'] < 30) & (_tenure_yrs_adj < 1.0) & (df['IS_PENSIONER'] == 0)).astype(float) * 0.06 +
    ((df['AGE_YEARS'] > 50) & (df['EXT_SOURCE_1_IMP'] < 0.35)).astype(float) * 0.08 +
    (_phone_yrs_adj < 0.25).astype(float) * 0.05
)
_ext1_adj = (df['EXT_SOURCE_1_IMP'] + 0.5 * _ext1_age_diff + _ext1_bonus - _ext1_penalty).clip(lower=0.01, upper=0.99)

# Column 2: EXT_SOURCE_2_ADJUSTED (Cash-Flow Buffer, Solvency & Downpayment vs Over-Leverage)
_disp_cushion_adj = (df['AMT_INCOME_TOTAL'] / 12.0) - df['AMT_ANNUITY']
_ext2_bonus = (
    (_disp_cushion_adj / 25000.0).clip(lower=0.0, upper=1.0) * 0.05 +
    ((3.0 - _dti) / 3.0).clip(lower=0.0, upper=1.0) * 0.04 +
    (df['AMT_CREDIT'] < df['AMT_GOODS_PRICE']).astype(float) * 0.04
)
_excess_credit_ratio_adj = sdiv(df['AMT_CREDIT'] - df['AMT_GOODS_PRICE'], df['AMT_GOODS_PRICE']).fillna(0.0)
_ext2_penalty = (
    ((_dti - 4.5) / 4.5).clip(lower=0.0, upper=1.0) * 0.06 +
    ((_annuity_inc - 0.20) / 0.25).clip(lower=0.0, upper=1.0) * 0.05 +
    (_excess_credit_ratio_adj).clip(lower=0.0, upper=1.0) * 0.05
)
_ext2_adj = (df['EXT_SOURCE_2_IMP'] + _ext2_bonus - _ext2_penalty).clip(lower=0.01, upper=0.99)

# Column 3: EXT_SOURCE_3_ADJUSTED (Bureau Calmness, Education & Housing vs Inquiry Surge)
_inq_mon_adj = g(df, 'AMT_REQ_CREDIT_BUREAU_MON_CLEAN')
_inq_qrt_adj = g(df, 'AMT_REQ_CREDIT_BUREAU_QRT_CLEAN')
_is_thin_adj = g(df, 'BUREAU_IS_THIN_FILE')
_ext3_bonus = (
    ((_inq_mon_adj == 0) & (_inq_qrt_adj <= 1)).astype(float) * 0.05 +
    (df['NAME_EDUCATION_TYPE'] == 'Higher education').astype(float) * 0.03 +
    ((df['NAME_HOUSING_TYPE'] == 'House / apartment') & (_phone_yrs_adj >= 2.0)).astype(float) * 0.03
)
_ext3_penalty = (
    (_inq_mon_adj / 2.0).clip(lower=0.0, upper=1.0) * 0.07 +
    ((df['PAYMENT_RATE'] - 0.06) / 0.04).clip(lower=0.0, upper=1.0) * 0.05 +
    (df['NAME_HOUSING_TYPE'] == 'Municipal apartment').astype(float) * 0.04 +
    ((_is_thin_adj == 1) & (df['AGE_YEARS'] < 35)).astype(float) * 0.05
)
_ext3_adj = (df['EXT_SOURCE_3_IMP'] + _ext3_bonus - _ext3_penalty).clip(lower=0.01, upper=0.99)

# Customer personalized adjustments & composite signals
d_ext_adj = {
    'EXT_SOURCE_1_ADJUSTED': _ext1_adj,
    'EXT_SOURCE_2_ADJUSTED': _ext2_adj,
    'EXT_SOURCE_3_ADJUSTED': _ext3_adj,
    'EXT_1_PERSONAL_SHIFT':  _ext1_adj - df['EXT_SOURCE_1_IMP'],
    'EXT_2_PERSONAL_SHIFT':  _ext2_adj - df['EXT_SOURCE_2_IMP'],
    'EXT_3_PERSONAL_SHIFT':  _ext3_adj - df['EXT_SOURCE_3_IMP'],
    'EXT_ADJUSTED_MEAN':     (_ext1_adj + _ext2_adj + _ext3_adj) / 3.0,
    'EXT_ADJUSTED_HARMONIC': 3.0 / (1.0 / (_ext1_adj + 1e-4) + 1.0 / (_ext2_adj + 1e-4) + 1.0 / (_ext3_adj + 1e-4)),
    'EXT_ADJUSTED_SPREAD':   np.maximum.reduce([_ext1_adj, _ext2_adj, _ext3_adj]) - np.minimum.reduce([_ext1_adj, _ext2_adj, _ext3_adj]),
}
df = add(df, d_ext_adj)
log(f"3 Personalized Adjusted EXT Columns added: {df.shape[1]} columns")

# ============================================================
# 6B. 5-PILLAR PROTECTIVE SHIELD & STEALTH DISTRESS FORMULA
# ============================================================
# 1. Protective Pillars (Antidote to low bureau scores & youth bias for True Repayers)
_p1_inq_calm       = ((g(df, 'AMT_REQ_CREDIT_BUREAU_MON_CLEAN') == 0) & (g(df, 'AMT_REQ_CREDIT_BUREAU_QRT_CLEAN') <= 1)).astype(int)
_p2_cautious_scale = ((df['AMT_CREDIT'] <= 513531.0) & (_dti <= 3.2)).astype(int)
_disposable_cushion = (df['AMT_INCOME_TOTAL'] / 12.0) - df['AMT_ANNUITY']
_p3_income_cushion = (_disposable_cushion >= 8000.0).astype(int)
_fam_cnt           = g(df, 'CNT_FAM_MEMBERS').fillna(1.0).replace(0, 1.0)
_p4_career_house   = ((_career_frac >= 0.12) & (sdiv(df['AMT_INCOME_TOTAL'], _fam_cnt) >= 50000.0)).astype(int)
_phone_yrs         = g(df, 'DAYS_LAST_PHONE_CHANGE').abs() / 365.25
_reg_yrs           = g(df, 'DAYS_REGISTRATION').abs() / 365.25
_p5_contact_stab   = ((_phone_yrs >= 1.5) & (_reg_yrs >= 3.0)).astype(int)

_prot_score = _p1_inq_calm + _p2_cautious_scale + _p3_income_cushion + _p4_career_house + _p5_contact_stab
_low_bureau_gap = (0.45 - _ext_norm).clip(lower=0.0) / 0.45

# 2. Stealth Distress Triggers (Antidote to high bureau camouflage in False Negatives)
_d1_inq_surge    = (g(df, 'AMT_REQ_CREDIT_BUREAU_MON_CLEAN') >= 1).astype(int)
_d2_cash_gap     = (df['AMT_CREDIT'] > df['AMT_GOODS_PRICE']).astype(int)
_d3_high_dti     = (_dti >= 4.0).astype(int)
_d4_municipal    = (df['NAME_HOUSING_TYPE'] == 'Municipal apartment').astype(int)
_d5_phone_recent = (_phone_yrs <= 1.0).astype(int)

_distress_score = _d1_inq_surge + _d2_cash_gap + _d3_high_dti + _d4_municipal + _d5_phone_recent
_high_bureau_gap = (_ext_norm - 0.55).clip(lower=0.0) / 0.45

d_pillar_rescue = {
    # Protective Pillars (False Positive Rescuers)
    'PROTECTIVE_PILLARS_5P':         _prot_score,
    'RESCUE_QUALIFIED_3P':           (_prot_score >= 3).astype(int),
    'RESCUE_QUALIFIED_4P':           (_prot_score >= 4).astype(int),
    'RESCUE_DISCOUNT':               _low_bureau_gap * (_prot_score / 5.0),
    'CAPACITY_VS_BUREAU_RATIO':      sdiv(sdiv(df['AMT_INCOME_TOTAL'], _fam_cnt) * (1.0 - _annuity_inc.clip(0, 1)), (1.0 - _ext_norm).clip(lower=0.05)),
    'DISPOSABLE_MONTHLY_CUSHION':    _disposable_cushion,
    'YOUTH_STABILITY_INDEX':         _career_frac * (df['AGE_YEARS'] < 40).astype(int),
    'INQUIRY_CALM_FLAG':             _p1_inq_calm,
    
    # Stealth Distress Triggers (False Negative Unmaskers)
    'DISTRESS_TRIGGERS_5P':          _distress_score,
    'STEALTH_DISTRESS_SURCHARGE':    _high_bureau_gap * (_distress_score / 5.0),
    'INQUIRY_MOMENTUM_SURGE':        sdiv(g(df, 'AMT_REQ_CREDIT_BUREAU_MON_CLEAN'), sdiv(g(df, 'AMT_REQ_CREDIT_BUREAU_YEAR_CLEAN'), 12.0) + 0.08),
    'UNCOLLATERALIZED_FIN_BURDEN':   (df['AMT_CREDIT'] - df['AMT_GOODS_PRICE']).clip(lower=0.0) / (df['AMT_INCOME_TOTAL'] + 1e-5),
    'OVERSIZED_CREDIT_STRESS':       sdiv(df['AMT_CREDIT'], df['AMT_GOODS_PRICE']) * _annuity_inc,
    'MUNICIPAL_HOUSING_FLAG':        _d4_municipal,
}
df = add(df, d_pillar_rescue)
log(f"5-Pillar Protective & Stealth Distress features added: {df.shape[1]} columns")

# ============================================================
# 7. CATEGORICAL SIDE-TABLE & PEER GROUP BENCHMARKING
# ============================================================
obj_cols = [c for c in df.columns
            if not pd.api.types.is_numeric_dtype(df[c]) and not isinstance(df[c].dtype, pd.CategoricalDtype)]
aux = pd.DataFrame(index=df.index)
for c in obj_cols:
    aux[c] = df[c].fillna('NA').astype(str)

if 'CODE_GENDER' in df:
    aux['CODE_GENDER_S'] = df['CODE_GENDER'].fillna(-1).astype(int).astype(str)

def combo(name, cols):
    cols = [c for c in cols if c in aux.columns]
    if len(cols) >= 2:
        s = aux[cols[0]]
        for c in cols[1:]:
            s = s + '_' + aux[c]
        aux[name] = s

combo('OCC_ORG',         ['OCCUPATION_TYPE', 'ORGANIZATION_TYPE'])
combo('EDU_INC',         ['NAME_EDUCATION_TYPE', 'NAME_INCOME_TYPE'])
combo('EDU_OCC',         ['NAME_EDUCATION_TYPE', 'OCCUPATION_TYPE'])
combo('FAM_HOUSE',       ['NAME_FAMILY_STATUS', 'NAME_HOUSING_TYPE'])

aux['AGE_BIN'] = pd.cut(df['AGE_YEARS'], bins=[18, 25, 30, 35, 40, 50, 60, 100]).astype(str)
combo('AGE_EDU', ['AGE_BIN', 'NAME_EDUCATION_TYPE'])
combo('AGE_OCC', ['AGE_BIN', 'OCCUPATION_TYPE'])

if 'REGION_RATING_CLIENT' in df:
    aux['REGION_RATING_S'] = df['REGION_RATING_CLIENT'].fillna(-1).astype(int).astype(str)
combo('REGION_HOUSE',    ['REGION_RATING_S', 'NAME_HOUSING_TYPE'])

# Peer group scale-invariant comparisons & Robust Demographic Cohort Benchmarks
d_grp = {}
stat_cols = [c for c in ['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY',
                         'PAYMENT_RATE', 'AGE_YEARS', 'EXT_IMP_MEAN'] if c in df.columns]

cohort_keys = ['ORGANIZATION_TYPE', 'OCCUPATION_TYPE', 'OCC_ORG', 'EDU_INC',
               'FAM_HOUSE', 'AGE_EDU', 'AGE_OCC', 'REGION_HOUSE']
for gname in [c for c in cohort_keys if c in aux.columns]:
    key = aux[gname]
    for c in stat_cols:
        grp_med = df[c].groupby(key).transform('median')
        d_grp[f'{c}_div_grp_{gname}'] = sdiv(df[c], grp_med)
        d_grp[f'{c}_diff_grp_{gname}'] = df[c] - grp_med

df = add(df, d_grp)
log(f"Peer-group & Demographic Cohort features added: {df.shape[1]} columns")

# ============================================================
# 8. CATEGORICAL ENCODING & COLLINEARITY FILTERING
# ============================================================
for c in obj_cols:
    df[c] = df[c].astype('category')

X      = df.iloc[:n_train].copy().reset_index(drop=True)
X_test = df.iloc[n_train:].copy().reset_index(drop=True)
aux_tr = aux.iloc[:n_train].copy().reset_index(drop=True)
aux_te = aux.iloc[n_train:].copy().reset_index(drop=True)
del df, aux
gc.collect()

# Drop temporary non-predictive intermediate columns
cols_to_drop = [c for c in ['DAYS_EMPLOYED_CLEAN'] if c in X.columns]
if cols_to_drop:
    X.drop(columns=cols_to_drop, inplace=True)
    X_test.drop(columns=cols_to_drop, inplace=True)

# Collinearity filter
if CORR_THRESHOLD is not None:
    sample_size = min(30000, len(X))
    num_sub = X.sample(sample_size, random_state=RANDOM_STATE).select_dtypes('number')
    corr = num_sub.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    drop_corr = [c for c in upper.columns if any(upper[c] > CORR_THRESHOLD)]
    log(f"Dropping {len(drop_corr)} collinear features (> {CORR_THRESHOLD})")
    X.drop(columns=drop_corr, inplace=True)
    X_test.drop(columns=drop_corr, inplace=True)

log(f"Total features ready for models: {X.shape[1]}")

# ============================================================
# 8B. CONTINUOUS MANIFOLD LATENT COORDINATES (TruncatedSVD)
# ============================================================
log("Extracting Continuous Manifold Latent Coordinates (TruncatedSVD) ...")
num_manifold_cols = [c for c in ['EXT_SOURCE_1_IMP', 'EXT_SOURCE_2_IMP', 'EXT_SOURCE_3_IMP',
                                'EXT_IMP_MEAN', 'EXT_HARMONIC', 'EXT_SOURCE_1_ADJUSTED',
                                'EXT_SOURCE_2_ADJUSTED', 'EXT_SOURCE_3_ADJUSTED',
                                'AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY', 'AMT_GOODS_PRICE',
                                'PAYMENT_RATE', 'CREDIT_TERM', 'LOG_CREDIT_TO_INCOME',
                                'AGE_YEARS', 'ACTIVE_JOB_TENURE_YEARS',
                                'DISPOSABLE_MONTHLY_CUSHION', 'CAPACITY_VS_BUREAU_RATIO',
                                'EMPLOYMENT_STABILITY_INDEX'] if c in X.columns]

qt_manifold = QuantileTransformer(n_quantiles=min(1000, len(X)), output_distribution='normal',
                                  subsample=100000, random_state=RANDOM_STATE)
X_norm_tr = qt_manifold.fit_transform(X[num_manifold_cols].fillna(X[num_manifold_cols].median()).fillna(0))
X_norm_te = qt_manifold.transform(X_test[num_manifold_cols].fillna(X_test[num_manifold_cols].median()).fillna(0))

svd = TruncatedSVD(n_components=12, random_state=RANDOM_STATE)
S_svd_tr = svd.fit_transform(X_norm_tr)
S_svd_te = svd.transform(X_norm_te)

manifold_names = [f'LATENT_SVD_{i}' for i in range(12)]
df_manifold_tr = pd.DataFrame(S_svd_tr, columns=manifold_names, index=X.index)
df_manifold_te = pd.DataFrame(S_svd_te, columns=manifold_names, index=X_test.index)

X = pd.concat([X, df_manifold_tr], axis=1)
X_test = pd.concat([X_test, df_manifold_te], axis=1)
log(f"Extracted {len(manifold_names)} Continuous Manifold Latents. Total features: {X.shape[1]}")

# ============================================================
# 9. KNN TARGET SPACES & FOLD-SAFE TARGET ENCODING
# ============================================================
knn_mats_tr, knn_mats_te = {}, {}
if USE_KNN:
    knn_cols = [c for c in ['EXT_SOURCE_1_IMP', 'EXT_SOURCE_2_IMP', 'EXT_SOURCE_3_IMP',
                            'PAYMENT_RATE', 'CREDIT_TERM', 'LOG_CREDIT_TO_INCOME', 'AGE_YEARS'] if c in X.columns]
    qt = QuantileTransformer(n_quantiles=min(1000, len(X)), output_distribution='normal',
                             subsample=100000, random_state=RANDOM_STATE)
    M_tr = qt.fit_transform(X[knn_cols].fillna(X[knn_cols].median()).fillna(0))
    M_te = qt.transform(X_test[knn_cols].fillna(X[knn_cols].median()).fillna(0))
    knn_mats_tr['ext_fin'] = M_tr
    knn_mats_te['ext_fin'] = M_te


def target_encode(train_s, target, test_s_list, cat_cols_te, m_smooth=25.0, n_inner=5, seed=RANDOM_STATE):
    y_ser = pd.Series(target, index=train_s.index)
    global_mean = float(y_ser.mean())
    out_tr = pd.DataFrame(index=train_s.index)
    out_te_list = [pd.DataFrame(index=t.index) for t in test_s_list]
    
    inner_kf = KFold(n_splits=n_inner, shuffle=True, random_state=seed)
    inner_splits = list(inner_kf.split(train_s))
    
    for c in cat_cols_te:
        col_name = f'TE_{c}'
        # 1. Double out-of-fold for train_s to ensure absolute zero target leakage
        oof_tr = pd.Series(index=train_s.index, dtype='float32')
        for i_a, i_b in inner_splits:
            tr_sub = train_s.iloc[i_a][c]
            y_sub = y_ser.iloc[i_a]
            counts = tr_sub.value_counts()
            means = y_sub.groupby(tr_sub).mean()
            smooth = (counts * means + m_smooth * global_mean) / (counts + m_smooth)
            oof_tr.iloc[i_b] = train_s.iloc[i_b][c].map(smooth).fillna(global_mean).astype('float32')
        out_tr[col_name] = oof_tr
        
        # 2. Full train_s mapping for validation and test sets
        counts_full = train_s[c].value_counts()
        means_full = y_ser.groupby(train_s[c]).mean()
        smooth_full = (counts_full * means_full + m_smooth * global_mean) / (counts_full + m_smooth)
        for k, t in enumerate(test_s_list):
            out_te_list[k][col_name] = t[c].map(smooth_full).fillna(global_mean).astype('float32')
            
    return out_tr, out_te_list


def _knn_means(Xtr, ytr, Xq, ks, chunk=4096):
    nn = NearestNeighbors(n_neighbors=max(ks), algorithm='brute', metric='euclidean', n_jobs=-1)
    nn.fit(Xtr)
    out = np.zeros((len(Xq), len(ks)), dtype='float32')
    kmax = max(ks)
    for s in range(0, len(Xq), chunk):
        idx = nn.kneighbors(Xq[s:s + chunk], return_distance=False)
        yy = ytr[idx]
        for j, k in enumerate(ks):
            out[s:s + chunk, j] = yy[:, :min(k, kmax)].mean(axis=1)
    return out


def knn_target(tr, va, yy, ks, n_inner=5, seed=RANDOM_STATE):
    inner = list(KFold(n_inner, shuffle=True, random_state=seed).split(tr))
    names, c_tr, c_va, c_te = [], [], [], []
    for name in knn_mats_tr:
        Mtr, ytr = knn_mats_tr[name][tr], yy[tr]
        oof = np.zeros((len(tr), len(ks)))
        for i_a, i_b in inner:
            oof[i_b] = _knn_means(Mtr[i_a], ytr[i_a], Mtr[i_b], ks)
        c_tr.append(oof)
        c_va.append(_knn_means(Mtr, ytr, knn_mats_tr[name][va], ks))
        c_te.append(_knn_means(Mtr, ytr, knn_mats_te[name], ks))
        names += [f'KNN_{name}_{k}' for k in ks]
    mk = lambda arrs: pd.DataFrame(np.hstack(arrs), columns=names)
    return mk(c_tr), mk(c_va), mk(c_te)


# ============================================================
# 10. NESTED FOLD PREPARATION
# ============================================================
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
TE_COLS = list(aux_tr.columns)
SIG = hashlib.md5(repr((
    n_train, len(X_test), list(X.columns), USE_TARGET_ENC, USE_KNN, KNN_KS, N_SPLITS, RANDOM_STATE, TE_COLS,
    int(pd.util.hash_pandas_object(X.iloc[:500].select_dtypes('number'), index=False).sum()),
)).encode()).hexdigest()[:10]
fold_cache = output_dir / f"fold_cache_{SIG}.joblib"

if USE_CACHE and fold_cache.exists():
    fold_data = joblib.load(fold_cache)
    log(f"Loaded nested fold data from cache ({fold_cache.name})")
else:
    log("Building fold data (nested target encoding + kNN) ...")
    fold_data = []
    for fold, (tr, va) in enumerate(skf.split(X, y)):
        Xtr = X.iloc[tr].reset_index(drop=True)
        Xva = X.iloc[va].reset_index(drop=True)
        Xte = X_test.copy()
        if USE_TARGET_ENC:
            te_tr, (te_va, te_te) = target_encode(aux_tr.iloc[tr].reset_index(drop=True), y[tr],
                                                  [aux_tr.iloc[va].reset_index(drop=True), aux_te], TE_COLS)
            Xtr, Xva, Xte = [pd.concat([a, b], axis=1) for a, b in ((Xtr, te_tr), (Xva, te_va), (Xte, te_te))]
        if USE_KNN and knn_mats_tr:
            k_tr, k_va, k_te = knn_target(tr, va, y, KNN_KS)
            Xtr, Xva, Xte = [pd.concat([a, b], axis=1) for a, b in ((Xtr, k_tr), (Xva, k_va), (Xte, k_te))]
        fold_data.append(dict(tr=tr, va=va, Xtr=Xtr, Xva=Xva, Xte=Xte, ytr=y[tr], yva=y[va]))
        log(f"  Fold {fold}: {Xtr.shape[1]} features")
    if USE_CACHE:
        joblib.dump(fold_data, fold_cache)

all_cols = fold_data[0]['Xtr'].columns.tolist()
cat_cols = [c for c in all_cols if str(fold_data[0]['Xtr'][c].dtype) == 'category']
num_only = [c for c in all_cols if c not in cat_cols]

# ============================================================
# 11. OPTUNA TUNING (LightGBM)
# ============================================================
BASE_LGB = dict(objective='binary', metric='auc', boosting_type='gbdt', bagging_freq=1,
                verbosity=-1, n_jobs=-1, force_row_wise=True)

def objective(trial):
    p = dict(
        BASE_LGB, learning_rate=0.05, seed=RANDOM_STATE,
        num_leaves        = trial.suggest_int('num_leaves', 12, 64, log=True),
        max_depth         = trial.suggest_int('max_depth', 3, 8),
        min_child_samples = trial.suggest_int('min_child_samples', 20, 400),
        feature_fraction  = trial.suggest_float('feature_fraction', 0.15, 0.7),
        bagging_fraction  = trial.suggest_float('bagging_fraction', 0.5, 1.0),
        reg_alpha         = trial.suggest_float('reg_alpha', 1e-3, 10.0, log=True),
        reg_lambda        = trial.suggest_float('reg_lambda', 1e-2, 50.0, log=True),
        min_split_gain    = trial.suggest_float('min_split_gain', 0.0, 0.5),
        cat_smooth        = trial.suggest_float('cat_smooth', 5, 100),
        min_data_per_group= trial.suggest_int('min_data_per_group', 20, 200),
    )
    if CLASS_WEIGHT_MODE == 'tune':
        p['scale_pos_weight'] = trial.suggest_float('scale_pos_weight', 1.0, max(POS_RATIO, 1.01), log=True)
    aucs = []
    for fd in fold_data[:min(3, N_SPLITS)]:
        m = lgb.LGBMClassifier(**p, n_estimators=3000)
        m.fit(fd['Xtr'], fd['ytr'], eval_set=[(fd['Xva'], fd['yva'])], eval_metric='auc',
              callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(0)])
        aucs.append(roc_auc_score(fd['yva'], m.predict_proba(fd['Xva'])[:, 1]))
    return float(np.mean(aucs))


param_cache = output_dir / f"optuna_{SIG}_{N_TRIALS}_{CLASS_WEIGHT_MODE}.json"
if USE_CACHE and param_cache.exists():
    best = json.loads(param_cache.read_text())
    log(f"Loaded Optuna params from cache: {best}")
else:
    log(f"Optuna: {N_TRIALS} trials on {len(all_cols)} features ...")
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    best = study.best_params
    log(f"Best tuning AUC: {study.best_value:.5f}  params={best}")
    if USE_CACHE:
        param_cache.write_text(json.dumps(best))

LGB_FINAL = dict(BASE_LGB, **best, learning_rate=0.02)
LGB_ET    = dict(LGB_FINAL, extra_trees=True, learning_rate=0.03)
LGB_GOSS  = dict(LGB_FINAL, boosting_type='goss', bagging_fraction=1.0, bagging_freq=0,
                 top_rate=0.2, other_rate=0.1, learning_rate=0.02)

SPW = float(LGB_FINAL.get('scale_pos_weight', 1.0))
log(f"Class weight in use (scale_pos_weight) = {SPW:.2f}")

# ============================================================
# 12. MODEL FAMILIES (GBDT + DAE)
# ============================================================
def fit_lgb(params, fd, seed, cols=None):
    Xtr = fd['Xtr'][cols] if cols is not None else fd['Xtr']
    Xva = fd['Xva'][cols] if cols is not None else fd['Xva']
    Xte = fd['Xte'][cols] if cols is not None else fd['Xte']
    m = lgb.LGBMClassifier(**params, seed=seed, n_estimators=15000)
    m.fit(Xtr, fd['ytr'], eval_set=[(Xva, fd['yva'])], eval_metric='auc',
          callbacks=[lgb.early_stopping(200, verbose=False), lgb.log_evaluation(0)])
    return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1], m


def fit_xgb(fd, cols=None):
    Xtr = fd['Xtr'][cols] if cols is not None else fd['Xtr']
    Xva = fd['Xva'][cols] if cols is not None else fd['Xva']
    Xte = fd['Xte'][cols] if cols is not None else fd['Xte']
    m = xgb.XGBClassifier(objective='binary:logistic', eval_metric='auc', learning_rate=0.03, max_depth=4,
                          min_child_weight=20, subsample=0.8, colsample_bytree=0.3, reg_alpha=0.1,
                          reg_lambda=10.0, scale_pos_weight=SPW, tree_method='hist', enable_categorical=True,
                          n_estimators=10000, early_stopping_rounds=200, random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)
    m.fit(Xtr, fd['ytr'], eval_set=[(Xva, fd['yva'])], verbose=False)
    return m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]


def _catstr(a, c_cols):
    a = a.copy()
    for c in c_cols:
        a[c] = a[c].astype(str)
    return a


def fit_cat(fd, cols=None):
    Xtr = fd['Xtr'][cols] if cols is not None else fd['Xtr']
    Xva = fd['Xva'][cols] if cols is not None else fd['Xva']
    Xte = fd['Xte'][cols] if cols is not None else fd['Xte']
    c_cols = [c for c in cat_cols if c in Xtr.columns]
    m = CatBoostClassifier(iterations=4000, learning_rate=0.04, depth=6, l2_leaf_reg=5.0, rsm=0.35,
                           eval_metric='AUC', random_seed=RANDOM_STATE, verbose=0,
                           early_stopping_rounds=200, thread_count=-1, scale_pos_weight=SPW, cat_features=c_cols)
    Xva_c = _catstr(Xva, c_cols)
    m.fit(_catstr(Xtr, c_cols), fd['ytr'], eval_set=(Xva_c, fd['yva']), verbose=False)
    return m.predict_proba(Xva_c)[:, 1], m.predict_proba(_catstr(Xte, c_cols))[:, 1]


# ---- Denoising Autoencoder & PyTorch MLP ----
EMB = None
if HAS_TORCH:
    def _predict(model, Xt, bs=8192):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(Xt), bs):
                out.append(torch.sigmoid(model(Xt[i:i + bs].to(DEVICE))).cpu())
        return torch.cat(out).numpy()

    class _MLP(nn.Module):
        def __init__(self, d, hidden=(512, 256), p=0.3):
            super().__init__()
            layers, last = [], d
            for h in hidden:
                layers += [nn.Linear(last, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(p)]
                last = h
            layers.append(nn.Linear(last, 1))
            self.net = nn.Sequential(*layers)

        def forward(self, x):
            return self.net(x).squeeze(1)

    def train_dae(A, seed, epochs=20, noise=0.15, bs=512):
        torch.manual_seed(seed)
        A = torch.tensor(A, dtype=torch.float32)
        n, dim = A.shape
        enc = nn.Sequential(nn.Linear(dim, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(),
                            nn.Linear(256, 128), nn.ReLU()).to(DEVICE)
        dec = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(),
                            nn.Linear(512, dim)).to(DEVICE)
        opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
        cols = torch.arange(dim)
        for ep in range(epochs):
            perm = torch.randperm(n)
            tot = 0.0
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                xb = A[idx]
                swap = A[torch.randint(0, n, xb.shape), cols]
                xn = torch.where(torch.rand_like(xb) < noise, swap, xb)
                loss = ((dec(enc(xn.to(DEVICE))) - xb.to(DEVICE)) ** 2).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                tot += loss.item() * len(idx)
        enc.eval()
        parts = []
        with torch.no_grad():
            for i in range(0, n, 8192):
                h1 = enc[:4](A[i:i + 8192].to(DEVICE))
                h2 = enc[4:](h1)
                parts.append(torch.cat([h1, h2], dim=1).cpu())
        e = torch.cat(parts).numpy()
        return (e - e.mean(0)) / (e.std(0) + 1e-6)

    def fit_torch_mlp(Xtr, ytr, Xva, yva, Xte, seed, epochs=25, bs=512, lr=1e-3, wd=1e-4):
        torch.manual_seed(seed)
        Xt, Xv, Xe = [torch.tensor(a, dtype=torch.float32) for a in (Xtr, Xva, Xte)]
        yt = torch.tensor(ytr, dtype=torch.float32)
        model = _MLP(Xt.shape[1]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(SPW, device=DEVICE))
        best_auc, best_state, bad = -1, None, 0
        for ep in range(epochs):
            model.train()
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), bs):
                idx = perm[i:i + bs]
                if len(idx) < 2: continue
                opt.zero_grad()
                loss_fn(model(Xt[idx].to(DEVICE)), yt[idx].to(DEVICE)).backward()
                opt.step()
            sched.step()
            auc = roc_auc_score(yva, _predict(model, Xv))
            if auc > best_auc:
                best_auc, bad = auc, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= 6: break
        model.load_state_dict(best_state)
        return _predict(model, Xv), _predict(model, Xe)

    if USE_DAE:
        log("Training DAE on full train+test ...")
        base_num = [c for c in X.columns if c not in cat_cols]
        A = pd.concat([X[base_num], X_test[base_num]], axis=0, ignore_index=True)
        A = A.replace([np.inf, -np.inf], np.nan)
        A = A.fillna(A.median()).fillna(0)
        qt_all = QuantileTransformer(n_quantiles=min(1000, len(A)), output_distribution='normal',
                                     subsample=200000, random_state=RANDOM_STATE)
        EMB = train_dae(qt_all.fit_transform(A), RANDOM_STATE, epochs=20)
        EMB_tr, EMB_te = EMB[:n_train], EMB[n_train:]
        del A


def fit_nn(fd, seed=RANDOM_STATE):
    med = fd['Xtr'][num_only].median()
    prep = lambda a: a[num_only].replace([np.inf, -np.inf], np.nan).fillna(med).fillna(0)
    A_tr, A_va, A_te = prep(fd['Xtr']), prep(fd['Xva']), prep(fd['Xte'])
    qt = QuantileTransformer(n_quantiles=min(1000, len(A_tr)), output_distribution='normal',
                             subsample=200000, random_state=seed)
    A_tr, A_va, A_te = qt.fit_transform(A_tr), qt.transform(A_va), qt.transform(A_te)
    if HAS_TORCH:
        if EMB is not None:
            A_tr = np.hstack([A_tr, EMB_tr[fd['tr']]])
            A_va = np.hstack([A_va, EMB_tr[fd['va']]])
            A_te = np.hstack([A_te, EMB_te])
        return fit_torch_mlp(A_tr, fd['ytr'], A_va, fd['yva'], A_te, seed)
    m = MLPClassifier(hidden_layer_sizes=(256, 128, 64), alpha=1e-3, batch_size=512, learning_rate_init=1e-3,
                      max_iter=200, early_stopping=True, n_iter_no_change=15, random_state=seed)
    m.fit(A_tr, fd['ytr'])
    return m.predict_proba(A_va)[:, 1], m.predict_proba(A_te)[:, 1]


# ============================================================
# 13. CREDIT COMMITTEE ENSEMBLE (DOMAIN SPECIALISTS)
# ============================================================
# Define feature domains
stability_cols = [c for c in all_cols if not any(k in c for k in ['EXT_SOURCE', 'EXT_IMP', 'EXT2', 'EXT3', 'ES1', 'ES2', 'ES3', 'EXT_ADJ', 'PERSONAL_SHIFT'])]
cashflow_cols = [c for c in all_cols if any(k in c for k in [
    'AMT_', 'CREDIT', 'ANNUITY', 'INCOME', 'GOODS', 'PAYMENT_RATE', 'OVER_BORROW',
    'DTI', 'LEVERAGE', 'DISPOSABLE', 'TERM', 'FATIGUE', 'BURDEN', 'DOWNPAYMENT',
    'RESCUE', 'DISTRESS', 'SURCHARGE', 'CAPACITY', 'LATENT', 'EXT_SOURCE_2_ADJUSTED',
    'EXT_2_PERSONAL_SHIFT'
])]
peer_cols = [c for c in all_cols if any(k in c for k in ['_grp_', 'AGE_EDU', 'AGE_OCC', 'CAREER_DENSITY', 'YOUNG_'])]

# Discontinuous step-functions and sparse binary flags that dilute CatBoost's symmetric oblivious trees
sparse_discontinuous_flags = {
    'PROTECTIVE_PILLARS_5P', 'RESCUE_QUALIFIED_3P', 'RESCUE_QUALIFIED_4P',
    'INQUIRY_CALM_FLAG', 'DISTRESS_TRIGGERS_5P', 'MUNICIPAL_HOUSING_FLAG',
    'BUREAU_CALM_HISTORY', 'PHONE_CHANGED_DAY_OF_APPLICATION',
    'EXT_POOR_COUNT', 'EXT2_AND_EXT3_POOR', 'EXT3_RISK_CLIFF', 'EXT2_RISK_CLIFF',
    'EXT_SEVERE_DISAGREEMENT', 'PENSIONER_x_POOR_EXT', 'PENSIONER_SEVERE_DISTRESS',
    'YOUNG_LOW_EDU_POOR_EXT3', 'OVER_BORROW_POOR_EXT2', 'OVER_BORROW_POOR_EXT3',
    'YOUNG_DENSE_CAREER', 'ACUTE_IDENTITY_CHURN', 'ACUTE_REGISTRATION_CHURN',
    'SIMULTANEOUS_IDENTITY_CHURN', 'MALE_WIDOWER', 'ELDERLY_WIDOW',
    'SINGLE_FATHER_FLAG', 'SINGLE_MOTHER_FLAG', 'YOUNG_WIDOW_WITH_KIDS',
    'UNMARRIED_MALE_HIGH_DTI', 'RENTER_HIGH_DTI', 'EXACT_GOODS_MATCH',
    'IS_DOWNPAYMENT_PAID', 'IS_EXCESS_BORROWING', 'EXCESS_CASH_OVER_25PCT',
    'POOR_REGION_x_LARGE_LOAN', 'REGION_RATING_1_FLAG', 'REGION_RATING_3_FLAG',
    'DESPERATE_CREDIT_SHOPPING', 'DOUBLE_INSTABILITY_SHOCK', 'EXTREME_OVER_BORROW',
    'BUREAU_IS_THIN_FILE', 'THIN_FILE_YOUNG_BORROWER', 'YOUNG_DRIVER_OLD_CAR',
    'IS_CASH_LOAN', 'IS_HIGH_LEVERAGE', 'IS_HOMEOWNER', 'IS_LOWER_SECONDARY',
    'IS_LOW_INCOME_WORKER', 'IS_METRO_CITY', 'IS_MUNICIPAL_HOUSING',
    'IS_PROBATIONARY_WORKER', 'IS_RENTER', 'IS_SEVERE_BURDEN', 'IS_SHORT_TENURE',
    'IS_TENURED_WORKER', 'IS_TOP_TIER_PROFESSIONAL', 'MALE_YOUTH_RISK',
    'MARRIED_MALE', 'METRO_PRIME_ELITE', 'MGR_IN_PRIME_SECTOR', 'MGR_IN_RISKY_SECTOR',
    'NEW_CAR_AFFLUENCE', 'OCC_EXECUTIVE_PROF', 'OCC_HIGH_RISK_MANUAL',
    'OCC_IS_ACCOUNTANT', 'OCC_IS_DRIVER', 'ORG_HIGH_RISK_SECTOR', 'ORG_STABLE_SECTOR',
    'PHONE_CHANGED_RECENTLY', 'PHONE_CHANGED_x_LARGE_LOAN', 'PHONE_RECENT_1Y',
    'PHONE_STABLE_3Y', 'PRIME_REVOLVING_CREDIT', 'REGISTRATION_RECENT',
    'REGISTRATION_RECENT_1Y', 'REGISTRATION_ROOTED', 'RURAL_IMPOVERISHED_REGION',
    'UNMARRIED_MALE', 'YOUNG_UNMARRIED_MALE', 'INCOME_IS_ROUND_50K', 'FLAG_NO_WORK_PHONE'
}
catboost_cols = [c for c in all_cols if c not in sparse_discontinuous_flags]

MODELS = ['lgb_generalist', 'lgb_stability', 'xgb_cashflow', 'lgb_peers'] + (['cat_generalist'] if RUN_CATBOOST else []) + ['nn_dae']

log(f"Credit Committee Members ({len(MODELS)}): {MODELS}")
log(f"  Stability Specialist: {len(stability_cols)} features (Bureau scores strictly excluded)")
log(f"  Cash-Flow Specialist: {len(cashflow_cols)} features (Debt & payment stress + rescue cashflow)")
log(f"  Peer-Group Specialist: {len(peer_cols)} features (Demographic benchmarks)")
if RUN_CATBOOST:
    log(f"  CatBoost Specialist: {len(catboost_cols)} features (Continuous ratios, Bayesian priors, native categoricals)")

oof   = {n: np.zeros(n_train) for n in MODELS}
oof_r = {n: np.zeros(n_train) for n in MODELS}
tst_r = {n: np.zeros(len(X_test)) for n in MODELS}
fold_auc = {n: [] for n in MODELS}

log(f"Training Credit Committee across {N_SPLITS} folds ...")
for fold, fd in enumerate(fold_data):
    va = fd['va']
    fp = {}

    # 1. Generalist Champion (Multi-seed LightGBM on all features)
    pv_s, pt_s = 0.0, 0.0
    for sd in LGB_SEEDS:
        pv, pt, m = fit_lgb(LGB_FINAL, fd, sd)
        pv_s, pt_s = pv_s + pv / len(LGB_SEEDS), pt_s + pt / len(LGB_SEEDS)
    fp['lgb_generalist'] = (pv_s, pt_s)

    # 2. Employment & Stability Specialist (Bureau-free)
    fp['lgb_stability']  = fit_lgb(LGB_FINAL, fd, RANDOM_STATE, cols=stability_cols)[:2]

    # 3. Cash-Flow & Debt Exposure Specialist
    fp['xgb_cashflow']   = fit_xgb(fd, cols=cashflow_cols)

    # 4. Peer-Group & Demographic Specialist (ExtraTrees)
    fp['lgb_peers']      = fit_lgb(LGB_ET, fd, RANDOM_STATE, cols=peer_cols)[:2]

    # 5. Non-Linear Generalist (CatBoost)
    if RUN_CATBOOST:
        fp['cat_generalist'] = fit_cat(fd, cols=catboost_cols)

    # 6. Neural Latent Specialist (DAE + MLP)
    fp['nn_dae']         = fit_nn(fd)

    for n in MODELS:
        pv, pt = fp[n]
        oof[n][va]   = pv
        oof_r[n][va] = rank01(pv)
        tst_r[n]    += rank01(pt) / N_SPLITS
        fold_auc[n].append(roc_auc_score(fd['yva'], pv))
    log(f"Fold {fold}: " + "  ".join(f"{n}={fold_auc[n][-1]:.5f}" for n in MODELS))

log("===== Mean Fold AUC (Pooled Rank AUC) =====")
for n in MODELS:
    log(f"{n:16s}: {np.mean(fold_auc[n]):.5f} +/- {np.std(fold_auc[n]):.5f}   (pooled: {roc_auc_score(y, oof_r[n]):.5f})")

# ============================================================
# 14. RANK-SPACE ENSEMBLE BLENDING & CALIBRATION
# ============================================================
R  = np.column_stack([oof_r[n] for n in MODELS])
RT = np.column_stack([tst_r[n] for n in MODELS])
Z  = logit(np.clip(R,  1e-4, 1 - 1e-4))
ZT = logit(np.clip(RT, 1e-4, 1 - 1e-4))
all_idx = np.arange(n_train)
va_sets = [fd['va'] for fd in fold_data]


def fit_weights(Rm, yy, maxiter=350, max_rows=100000):
    if len(yy) > max_rows:
        i = np.random.RandomState(0).choice(len(yy), max_rows, replace=False)
        Rm, yy = Rm[i], yy[i]
    
    def loss(w):
        w_norm = np.abs(w) / (np.sum(np.abs(w)) + 1e-9)
        blend = Rm @ w_norm
        return -roc_auc_score(yy, blend)
    
    best_res, best_auc = None, -1.0
    for seed in [42, 100, 2024, 777, 999]:
        np.random.seed(seed)
        init_w = np.random.dirichlet(np.ones(Rm.shape[1]))
        r = minimize(loss, init_w, method='Nelder-Mead',
                     options={'maxiter': maxiter, 'xatol': 1e-3, 'fatol': 1e-7})
        if -r.fun > best_auc:
            best_auc = -r.fun
            best_res = r
    return np.abs(best_res.x) / np.sum(np.abs(best_res.x))


def fit_power_weights(Rm, yy, maxiter=350, max_rows=100000):
    if len(yy) > max_rows:
        i = np.random.RandomState(0).choice(len(yy), max_rows, replace=False)
        Rm, yy = Rm[i], yy[i]
    k = Rm.shape[1]
    
    def loss(p):
        w = np.abs(p[:k])
        w_norm = w / (np.sum(w) + 1e-9)
        gamma = np.clip(p[k:], 0.7, 1.4)
        powered = Rm ** gamma
        blend = powered @ w_norm
        return -roc_auc_score(yy, blend)
    
    best_res, best_auc = None, -1.0
    for seed in [42, 100, 777]:
        np.random.seed(seed)
        init_p = np.concatenate([np.ones(k) / k, np.ones(k)])
        r = minimize(loss, init_p, method='Nelder-Mead',
                     options={'maxiter': maxiter, 'xatol': 1e-3, 'fatol': 1e-7})
        if -r.fun > best_auc:
            best_auc = -r.fun
            best_res = r
    w_final = np.abs(best_res.x[:k]) / (np.sum(np.abs(best_res.x[:k])) + 1e-9)
    gamma_final = np.clip(best_res.x[k:], 0.7, 1.4)
    return w_final, gamma_final


def fit_stack(Zm, yy):
    return LogisticRegression(C=1.0, max_iter=1000).fit(Zm, yy)


cv = {'rank_avg': [], 'weighted': [], 'power_weighted': [], 'stack': []}
blend_oof = {k: np.zeros(n_train) for k in cv}
for va in va_sets:
    tr = np.setdiff1d(all_idx, va)
    blend_oof['rank_avg'][va] = R[va].mean(axis=1)
    blend_oof['weighted'][va] = R[va] @ fit_weights(R[tr], y[tr])
    w_p, g_p = fit_power_weights(R[tr], y[tr])
    blend_oof['power_weighted'][va] = (R[va] ** g_p) @ w_p
    blend_oof['stack'][va]    = fit_stack(Z[tr], y[tr]).predict_proba(Z[va])[:, 1]
    for k in cv:
        cv[k].append(roc_auc_score(y[va], blend_oof[k][va]))

for n in MODELS:
    cv[n] = fold_auc[n]
    blend_oof[n] = oof_r[n]

for k, v in cv.items():
    log(f"  {k:15s} honest CV AUC = {np.mean(v):.5f} +/- {np.std(v):.5f}")

# Champion Ensemble Strategy: Prioritize the Dirichlet convex simplex blend ('weighted'),
# which proved to be our leaderboard peak (rank 59). Only switch if an alternative
# demonstrates a convincing safety margin (> 0.0003) to prevent leaderboard overfitting.
w_cv = np.mean(cv['weighted'])
best_name = 'weighted'
if np.mean(cv['power_weighted']) > w_cv + 0.0003:
    best_name = 'power_weighted'
elif np.mean(cv['stack']) > w_cv + 0.0005:
    best_name = 'stack'

log(f"Champion Ensemble Strategy Selected: {best_name} (CV = {np.mean(cv[best_name]):.5f})")

# Generate test predictions
if best_name == 'rank_avg':
    sub_raw_tst = RT.mean(axis=1)
    sub_raw_oof = blend_oof['rank_avg']
elif best_name == 'weighted':
    w = fit_weights(R, y)
    log("Final ensemble weights across families:")
    for n, wi in zip(MODELS, w):
        log(f"  {n:16s} weight = {wi:.4f} ({wi*100:.1f}%)")
    sub_raw_tst = RT @ w
    sub_raw_oof = blend_oof['weighted']
elif best_name == 'power_weighted':
    w_p, g_p = fit_power_weights(R, y)
    log("Final power ensemble parameters:")
    for n, wi, gi in zip(MODELS, w_p, g_p):
        log(f"  {n:16s} weight = {wi:.4f} ({wi*100:.1f}%), power gamma = {gi:.3f}")
    sub_raw_tst = (RT ** g_p) @ w_p
    sub_raw_oof = blend_oof['power_weighted']
elif best_name == 'stack':
    stk = fit_stack(Z, y)
    sub_raw_tst = stk.predict_proba(ZT)[:, 1]
    sub_raw_oof = blend_oof['stack']
else:
    sub_raw_tst = tst_r[best_name]
    sub_raw_oof = blend_oof[best_name]

# Platt probability calibration
if CALIBRATE:
    log("Calibrating final probabilities via Platt scaling ...")
    calib = LogisticRegression(C=1.0, solver='lbfgs', max_iter=1000)
    z_oof = logit(np.clip(rank01(sub_raw_oof), 1e-4, 1 - 1e-4)).reshape(-1, 1)
    z_tst = logit(np.clip(rank01(sub_raw_tst), 1e-4, 1 - 1e-4)).reshape(-1, 1)
    calib.fit(z_oof, y)
    final_preds = calib.predict_proba(z_tst)[:, 1]
else:
    final_preds = rank01(sub_raw_tst)

log(f"Final predictions summary: mean={final_preds.mean():.4f}, min={final_preds.min():.4f}, max={final_preds.max():.4f}")

# ============================================================
# 15. SUBMISSION GENERATION (Dual-Platform Save)
# ============================================================
sub = pd.DataFrame({
    'SK_ID_CURR': test_ids.astype(int),
    'TARGET': final_preds
})

target_files = [
    output_dir / 'submission.csv',
    Path('submission.csv'),
]
if IN_KAGGLE:
    target_files.append(Path('/kaggle/working/submission.csv'))
if IN_COLAB:
    target_files.append(Path('/content/submission.csv'))

for p in target_files:
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        sub.to_csv(p, index=False)
        log(f"Saved submission to: {p} ({len(sub)} rows)")
    except Exception as e:
        pass

# Save Out-of-Fold Predictions
oof_df = pd.DataFrame({'TARGET_true': y, **{f'oof_{n}': oof_r[n] for n in MODELS}, 'oof_ensemble': sub_raw_oof})
for p in [output_dir / 'oof_predictions.csv', Path('oof_predictions.csv')]:
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        oof_df.to_csv(p, index=False)
        log(f"Saved OOF predictions to: {p}")
    except Exception as e:
        pass

log("SUCCESS! Pipeline execution complete.")
