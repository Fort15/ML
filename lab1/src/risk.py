import numpy as np
import pandas as pd
from .linear import ZScore, MyLinearRegression

CUTS = {
    'CreditScore': (600, 650, 700, 750),
    'AnnualIncome': (30000, 50000, 80000, 120000),
    'CreditCardUtilizationRate': (0.2, 0.4, 0.6),
    'DebtToIncomeRatio': (0.2, 0.3, 0.4, 0.5),
    'LengthOfCreditHistory': (3, 5, 7, 10),
    'NetWorth': (50000, 100000, 250000, 500000, 1000000),
}
CONTEXT = [
    'CreditScore', 'MonthlyIncome', 'TotalDebtToIncomeRatio',
    'LoanAmount', 'InterestRate', 'BankruptcyHistory',
    'PreviousLoanDefaults', 'PaymentHistory', 'LengthOfCreditHistory',
    'NetWorth', 'Age', 'Experience', 'DebtToIncomeRatio',
    'CreditCardUtilizationRate', 'NumberOfCreditInquiries', 'JobTenure'
]


def score_features(frame):
    columns = [np.ones(len(frame))]
    for col, levels in CUTS.items():
        columns += [(frame[col].to_numpy() >= level).astype(float) for level in levels]
    columns += [frame['BankruptcyHistory'].to_numpy(),
                frame['PreviousLoanDefaults'].to_numpy(),
                (frame['EmploymentStatus'] == 'Employed').astype(float).to_numpy()]
    return np.column_stack(columns)


def context_features(frame):
    arrays = [frame[CONTEXT].to_numpy(dtype=float)]
    for status in ('Unemployed', 'Employed', 'Self-Employed'):
        arrays.append(frame['EmploymentStatus'].eq(status).to_numpy(dtype=float)[:, None])
    for status in ('Own', 'Mortgage'):
        arrays.append(frame['HomeOwnershipStatus'].eq(status).to_numpy(dtype=float)[:, None])
    for level in ('Bachelor', 'Master', 'Doctorate'):
        arrays.append(frame['EducationLevel'].eq(level).to_numpy(dtype=float)[:, None])
    for age in (30, 40, 50, 60):
        arrays.append(np.maximum(frame['Age'].to_numpy() - age, 0)[:,None])
    return np.column_stack(arrays)


class RiskRegressor:
    def __init__(self, rounds=20, ridge_alpha=0.5):
        self.rounds = rounds
        self.ridge_alpha = ridge_alpha

    def fit(self, frame):
        y = frame['RiskScore'].to_numpy(dtype=float)
        X = score_features(frame)
        self.scaler_ = ZScore().fit(context_features(frame))
        Z = self.scaler_.transform(context_features(frame))

        high = (y > np.median(y)).astype(float)
        lift = 0.35
        w = np.linalg.lstsq(X * (1 + lift * high)[:, None], y, rcond=None)[0]
        for _ in range(self.rounds):
            base = X @ w
            new_high = (np.abs(y - base*(1 + lift)) < np.abs(y - base)).astype(float)
            if np.array_equal(new_high, high):
                break
            high = new_high
            w = np.linalg.lstsq(X * (1 + lift * high)[:,None], y, rcond=None)[0]
            base = X @ w
            v = high * base
            lift = (v @ (y - base)) / (v @ v + 1e-10)

        gate = MyLinearRegression(l2=self.ridge_alpha / len(Z)).fit(Z, high)
        for _ in range(3):
            p = gate.predict(Z)
            uncertain = (p > 0.1) & (p < 0.9)
            if uncertain.sum() < 100:
                break
            gate = MyLinearRegression(l2=self.ridge_alpha / uncertain.sum()).fit(Z[uncertain], high[uncertain])

        self.weights_, self.lift_, self.gate_ = w, float(lift), gate
        return self

    def predict(self, frame):
        base = score_features(frame) @ self.weights_
        Z = self.scaler_.transform(context_features(frame))
        p = np.clip(self.gate_.predict(Z), 0, 1)
        return base * (1 + self.lift_*p)


def clean_data(raw):
    data = raw.dropna(how='all').drop_duplicates()
    data = data[data.RiskScore.between(0,100)].copy()
    complete = data.dropna().reset_index(drop=True)
    return data, complete
