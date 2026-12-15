import math
import numpy as np
from scipy.stats import f, t


data = [
    (2011, 4922.4, 23369, 1865.9, 24951.2, 12.7, 669.4, 2404.8),
    (2012, 4130.7, 26629, 1807.9, 14648.1, 10.7, 644.1, 2302.2),
    (2013, 4137.4, 29792, 1749.5, 39558.7, 10.8, 668, 2206.2),
    (2014, 3889.4, 32495, 1690, 32365, 11.3, 693.7, 2190.6),
    (2015, 4263.9, 34030, 1577, 46568.8, 13.4, 611.6, 2388.5),
    (2016, 4243.5, 36709, 1444.5, 27929.6, 13.2, 608.3, 2160.1),
    (2017, 3966.5, 39167, 1304.6, 37218.5, 12.9, 611.4, 2058.5),
    (2018, 3657, 43724, 1208.6, 51418.1, 12.6, 583.9, 1991.5),
    (2019, 3461.2, 47867, 1126.7, 116166.5, 12.3, 620.7, 2024.3),
    (2020, 4316, 51344, 1102.8, 126304.8, 12.1, 564.7, 2044.2),
    (2021, 3624.6, 57244, 1077.7, 159875.4, 11, 644.2, 2004.4),
]

# функция МНК
def least_squares(m, x, y):
    y = np.asarray(y, dtype=float).reshape(-1)
    x = np.asarray(x, dtype=float).reshape(len(y), m)
    C = np.ones((len(y), m + 1))
    C[:, 1:] = x
    inverse_matrix = np.linalg.inv(C.T @ C)
    theta = inverse_matrix @ C.T @ y
    return theta.tolist(), inverse_matrix.tolist()

# коэффициенты корреляции Пирсона
def pearson(x, y):
    x_mean = sum(x) / len(x)
    y_mean = sum(y) / len(y)
    x_deviations = [value - x_mean for value in x]
    y_deviations = [value - y_mean for value in y]
    product_sum = sum(a * b for a, b in zip(x_deviations, y_deviations))
    x_squared_sum = sum(value ** 2 for value in x_deviations)
    y_squared_sum = sum(value ** 2 for value in y_deviations)
    return product_sum / math.sqrt(x_squared_sum * y_squared_sum)

# Дисперсионный анализ
def variance_analysis(m, y, y_model):
    n = len(y)
    y_mean = sum(y) / n
    factor_sum = sum((value - y_mean) ** 2 for value in y_model)
    residual_sum = sum((observed - predicted) ** 2 for observed, predicted in zip(y, y_model))
    factor_variance = factor_sum / m
    residual_variance = residual_sum / (n - m - 1)
    f_observed = factor_variance / residual_variance
    p_value = float(f.sf(f_observed, m, n - m - 1))
    return factor_variance, residual_variance, f_observed, p_value

# Анализ статической значимости коэффициентов модели
def coefficient_analysis(theta, inverse_matrix, residual_variance, df_error):
    model_error = math.sqrt(residual_variance)
    results = []

    for j, coefficient in enumerate(theta):
        coefficient_error = model_error * math.sqrt(inverse_matrix[j][j])
        t_observed = coefficient / coefficient_error
        p_value = float(2 * t.sf(abs(t_observed), df_error))
        results.append((coefficient, coefficient_error, t_observed, p_value))

    return results

# Общая оценка качества регрессионной модели
def general_analysis(m, y, y_model, residual_variance):
    n = len(y)
    y_mean = sum(y) / n
    total_sum = sum((value - y_mean) ** 2 for value in y)
    residual_sum = sum((observed - predicted) ** 2 for observed, predicted in zip(y, y_model))
    r_squared = 1 - residual_sum / total_sum
    adjusted_r_squared = 1 - (n - 1) / (n - m - 1) * (1 - r_squared)
    multiple_r = math.sqrt(r_squared)
    model_error = math.sqrt(residual_variance)
    return r_squared, adjusted_r_squared, multiple_r, model_error


def model_equation(theta, names):
    equation = f"ŷ = {theta[0]:.4f}"
    for name, coefficient in zip(names, theta[1:]):
        sign = "+" if coefficient >= 0 else "−"
        equation += f" {sign} {abs(coefficient):.4f}*{name}"
    return equation


x = [list(row[1:-1]) for row in data]
y = [row[-1] for row in data]

factor_names = ["x1", "x2", "x3", "x4", "x5", "x6"]
alpha = 0.1
correlation_limit = 0.5
multicollinearity_limit = 0.7

print("Лабораторная 6.2. Модель множественной регрессии")
print("\nЗадание 1. Линейная модель")
print("θ = (CᵀC)⁻¹Cᵀy")
theta, inverse_matrix = least_squares(len(factor_names), x, y)
print(model_equation(theta, factor_names))

print("\nЗадание 2. Матрица парных корреляций")
columns = list(zip(*x)) + [y]

correlation_matrix = [[pearson(a, b) for b in columns] for a in columns]

column_names = factor_names + ["y"]
print(f"{'':>5}" + "".join(f"{name:>10}" for name in column_names))

for name, row in zip(column_names, correlation_matrix):
    print(f"{name:>5}" + "".join(f"{correlation:>10.4f}" for correlation in row))

correlated_pairs = []
for i in range(len(factor_names)):
    for j in range(i + 1, len(factor_names)):
        if abs(correlation_matrix[i][j]) > multicollinearity_limit:
            correlated_pairs.append(f"{factor_names[i]} и {factor_names[j]}")

if correlated_pairs:
    print(f"\nВЫВОД: есть мультиколлинеарность, |r| > {multicollinearity_limit:.1f} "
          "для пар: " + "; ".join(correlated_pairs) + ".")
else:
    print("\nВЫВОД: мультиколлинеарность по парным корреляциям не выявлена.")

excluded_names = [
    name for j, name in enumerate(factor_names)
    if abs(correlation_matrix[j][-1]) < correlation_limit
]
active_indices = [j for j, name in enumerate(factor_names) if name not in excluded_names]

print(f"Исключены по |r(xj, y)| < {correlation_limit:.1f}: {', '.join(excluded_names)}.")

print("\nЗадания 3–4. Анализ модели и пошаговое исключение факторов")
print(f"α = {alpha:.1f}; p-значения для остановки округляются до десятых.")
step = 1

while True:
    active_names = [factor_names[j] for j in active_indices]
    factors = [[row[j] for j in active_indices] for row in x]

    m = len(active_indices)
    theta, inverse_matrix = least_squares(m, factors, y)
    y_model = [theta[0] + sum(b * value for b, value in zip(theta[1:], row)) for row in factors]

    factor_variance, residual_variance, f_observed, f_p_value = variance_analysis(m, y, y_model)
    coefficient_results = coefficient_analysis(theta, inverse_matrix, residual_variance, len(y) - m - 1)
    r_squared, adjusted_r_squared, multiple_r, model_error = general_analysis(m, y, y_model, residual_variance)

    if step == 1:
        initial_adjusted_r_squared = adjusted_r_squared

    print(f"\nШаг {step}. Факторы: " + ", ".join(active_names))
    print(model_equation(theta, active_names))
    print("\nДисперсионный анализ")
    print(f"s²_факт = {factor_variance:.4f}; s²_ост = {residual_variance:.4f}")
    print(f"F = {f_observed:.4f}; p = {f_p_value:.6f}")

    print("\nЗначимость коэффициентов")
    print(f"{'Параметр':<10} {'θj':>12} {'sj':>12} {'Tj':>10} {'p':>10} {'p (окр.)':>10}")
    for name, (value, error, statistic, p_value) in zip(["θ0"] + active_names, coefficient_results):
        print(f"{name:<10} {value:>12.4f} {error:>12.4f} "
              f"{statistic:>10.4f} {p_value:>10.6f} {p_value:>10.1f}")

    print("\nОбщий анализ")
    print(f"R² = {r_squared:.4f}; R²_adj = {adjusted_r_squared:.4f}")
    print(f"R = {multiple_r:.4f}; s = {model_error:.4f}")

    remove_position = max(range(m), key=lambda position: coefficient_results[position + 1][3])
    largest_p_value = coefficient_results[remove_position + 1][3]

    if round(largest_p_value, 1) <= alpha:
        break

    removed_index = active_indices.pop(remove_position)
    print(f"\nИсключается {factor_names[removed_index]}: p = {largest_p_value:.6f}.")
    step += 1

print(f"\nВЫВОД: после округления до десятых p-значения оставшихся факторов ≤ {alpha:.1f}. "
      f"При пошаговом исключении R²_adj вырос с {initial_adjusted_r_squared:.4f} "
      f"до {adjusted_r_squared:.4f}.")
print("Уравнение регрессии статистически " +
      ("значимо." if f_p_value <= alpha else "незначимо."))

print("\nСтандартизированное уравнение итоговой модели")
n = len(y)
y_mean = sum(y) / n
y_std = math.sqrt(sum((value - y_mean) ** 2 for value in y) / n)

standardized_coefficients = []
for position, j in enumerate(active_indices):
    factor_mean = sum(columns[j]) / n
    factor_std = math.sqrt(sum((value - factor_mean) ** 2 for value in columns[j]) / n)
    standardized_coefficients.append(theta[position + 1] * factor_std / y_std)

standardized_equation = f"g_y = {standardized_coefficients[0]:.4f}*g_{active_names[0]}"
for name, coefficient in zip(active_names[1:], standardized_coefficients[1:]):
    sign = "+" if coefficient >= 0 else "−"
    standardized_equation += f" {sign} {abs(coefficient):.4f}*g_{name}"
print(standardized_equation)

strongest_name, strongest_coefficient = max(zip(active_names, standardized_coefficients),
                                         key=lambda item: abs(item[1]))
print(f"\nВЫВОД: в итоговой модели сильнее влияет {strongest_name}, "
      f"так как у него наибольший модуль стандартизированного коэффициента: "
      f"|φ| = {abs(strongest_coefficient):.4f}.")
