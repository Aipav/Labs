"""Задачи первой части лабораторной: Pandas и Titanic."""
from __future__ import annotations

import pandas as pd

from grader_contracts.pandas_tasks import TitanicInput, TitanicSummary


def analyze_titanic(data: TitanicInput) -> TitanicSummary:
    df=pd.read_csv(data.csv_path)

    row_count=len(df)
    missing_by_column=df.isna().sum().to_dict()
    adults_over_30_count=(df["Age"]>30).sum()
    mean_age_by_pclass=df.groupby("Pclass")["Age"].mean().to_dict()
    survival_rate_by_pclass=df.groupby("Pclass")["Survived"].mean().to_dict()
    highest_fares=df["Fare"].nlargest(5).to_list()

    return TitanicSummary(row_count,missing_by_column,adults_over_30_count,
                          mean_age_by_pclass,survival_rate_by_pclass,highest_fares)




















if __name__ == "__main__":
    from pathlib import Path

    csv_path = Path(__file__).parent / "titanic.csv"

    data = TitanicInput(csv_path=str(csv_path))
    result = analyze_titanic(data)

    print("Количество строк:", result.row_count)
    print("Пропущенные значения:", result.missing_by_column)
    print("Количество людей старше 30:", result.adults_over_30_count)
    print("Средний возраст по классам:", result.mean_age_by_pclass)
    print("Выживаемость по классам:", result.survival_rate_by_pclass)
    print("Пять самых дорогих билетов:", result.highest_fares)


    assert result.row_count > 0
    assert len(result.missing_by_column) > 0
    assert result.adults_over_30_count >= 0
    assert len(result.mean_age_by_pclass) > 0
    assert len(result.survival_rate_by_pclass) > 0
    assert len(result.highest_fares) == 5
    assert result.highest_fares == sorted(result.highest_fares, reverse=True)

