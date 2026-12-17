import random
from scipy.stats import chi2


alpha = 0.05
n = 62

with open("../Москва_2021.txt", encoding="utf-8") as file:
    population = [float(line) for line in file if line.strip()]

N = len(population)
general_mean = sum(population) / N
general_variance = sum((x - general_mean) ** 2 for x in population) / N

sample = random.choices(population, k=n)
mean = sum(sample) / n
k = n - 1
s_squared = sum((x - mean) ** 2 for x in sample) / k

chi2_observed = (n - 1) * s_squared / general_variance

print("Лабораторная 3.3. Гипотеза о генеральной дисперсии")
print(f"Нулевая гипотеза H0: D(X) = σ² = {general_variance:.4f}")
print(f"Уровень значимости α = {alpha}")
print(f"Объем выборки n = {n}; число степеней свободы k = {k}")
print(f"Исправленная выборочная дисперсия s² = {s_squared:.4f} лет²")
print(f"chi2_набл = {chi2_observed:.4f}")

print("\nа) Конкурирующая гипотеза H1: D(X) > σ²")
chi2_crit = chi2.ppf(1 - alpha, k)
print(f"Критическая область: chi2 > {chi2_crit:.4f}")
if chi2_observed < chi2_crit:
    print(f"ВЫВОД: нет оснований отвергнуть H0 о равенстве генеральной дисперсии {general_variance:.4f} лет². "
          f"chi2_набл = {chi2_observed:.4f} < chi2_кр = {chi2_crit:.4f}.")
else:
    print(f"ВЫВОД: H0 отвергается в пользу H1: D(X) > {general_variance:.4f} лет². "
          f"chi2_набл = {chi2_observed:.4f} ≥ chi2_кр = {chi2_crit:.4f}.")

print("\nб) Конкурирующая гипотеза H1: D(X) ≠ σ²")
chi2_left = chi2.ppf(alpha / 2, k)
chi2_right = chi2.ppf(1 - alpha / 2, k)
print(f"Критическая область: chi2 < {chi2_left:.4f} или chi2 > {chi2_right:.4f}")
if chi2_left < chi2_observed < chi2_right:
    print(f"ВЫВОД: нет оснований отвергнуть H0 о равенстве генеральной дисперсии {general_variance:.4f} лет². "
          f"chi2_кр1 = {chi2_left:.4f} < chi2_набл = {chi2_observed:.4f} "
          f"< chi2_кр2 = {chi2_right:.4f}.")
else:
    print(f"ВЫВОД: H0 отвергается в пользу H1: D(X) ≠ {general_variance:.4f} лет². "
          f"chi2_набл = {chi2_observed:.4f} вне интервала "
          f"(chi2_кр1 = {chi2_left:.4f}; chi2_кр2 = {chi2_right:.4f}).")

print("\nв) Конкурирующая гипотеза H1: D(X) < σ²")
chi2_crit = chi2.ppf(alpha, k)
print(f"Критическая область: chi2 < {chi2_crit:.4f}")
if chi2_observed > chi2_crit:
    print(f"ВЫВОД: нет оснований отвергнуть H0 о равенстве генеральной дисперсии {general_variance:.4f} лет². "
          f"chi2_набл = {chi2_observed:.4f} > chi2_кр = {chi2_crit:.4f}.")
else:
    print(f"ВЫВОД: H0 отвергается в пользу H1: D(X) < {general_variance:.4f} лет². "
          f"chi2_набл = {chi2_observed:.4f} ≤ chi2_кр = {chi2_crit:.4f}.")
