"""Задачи второй части лабораторной: корреляционный анализ."""
from __future__ import annotations

from grader_contracts.correlation_tasks import BrainCorrelationSummary, BrainDataInput

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def analyze_brain_correlations(data: BrainDataInput) -> BrainCorrelationSummary:

    df=pd.read_csv(data.csv_path,sep="\t",na_values=["NA"])
    men=df[df["Gender"]=="Male"]
    women=df[df["Gender"]=="Female"]
    men_count=len(men)
    women_count=len(women)

    features=["FSIQ","VIQ","PIQ","Weight","Height"]
    men_mri_correlation=men[features+["MRI_Count"]].corr(method="pearson")["MRI_Count"].drop("MRI_Count").to_dict()
    women_mri_correlation=women[features+["MRI_Count"]].corr(method="pearson")["MRI_Count"].drop("MRI_Count").to_dict()

    strongest_mri_feature=""
    strongest_correlation=-1
    for feature in features:
        men_value=abs(men_mri_correlation[feature])
        women_value=abs(women_mri_correlation[feature])

        if men_value>strongest_correlation:
            strongest_mri_feature=feature
            strongest_correlation=men_value
        if women_value>strongest_correlation:
            strongest_mri_feature=feature
            strongest_correlation=women_value

    return BrainCorrelationSummary(men_count,women_count,women_mri_correlation,
                                   men_mri_correlation, strongest_mri_feature)










if __name__ == "__main__":
    csv_path = Path(__file__).parent / "brainsize.txt"
    data = BrainDataInput(csv_path=str(csv_path))
    result = analyze_brain_correlations(data)

    print("Количество мужчин:", result.men_count)
    print("Количество женщин:", result.women_count)

    print("Корреляции мужчин:", result.men_mri_correlation)
    print("Корреляции женщин:", result.women_mri_correlation)

    print("Самая сильная корреляция:", result.strongest_mri_feature)

    assert result.men_count + result.women_count == 40
    assert len(result.men_mri_correlation) == 5
    assert len(result.women_mri_correlation) == 5
    assert result.strongest_mri_feature in ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]



    df = pd.read_csv(csv_path, sep="\t", na_values=["NA"])
    features = ["FSIQ", "VIQ", "PIQ", "Weight", "Height"]

    for feature in features:
        sns.scatterplot(data=df, x=feature, y="MRI_Count", hue="Gender")
        plt.title(feature + " и MRI_Count")
        plt.show()

    sns.heatmap(df[features + ["MRI_Count"]].corr(), annot=True, cmap="coolwarm")
    plt.show()
