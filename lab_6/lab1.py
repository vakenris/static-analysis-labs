import numpy as np
import matplotlib.pyplot as plt


discrete_series = [
    (14, 49), (15, 53), (16, 236), (17, 126), (18, 806), (19, 971),
    (20, 910), (21, 716), (22, 944), (23, 1071), (24, 810), (25, 1050),
    (26, 980), (27, 1263), (28, 1113), (29, 1340), (30, 734), (31, 1115),
    (32, 796), (33, 758), (34, 869), (35, 676), (36, 1198), (37, 522),
    (38, 1006), (39, 695), (40, 723), (41, 837), (42, 978), (43, 820),
    (44, 1032), (45, 690), (46, 677), (47, 831), (48, 1026), (49, 1060),
    (50, 150), (51, 188), (52, 193), (53, 47), (54, 26), (55, 62),
    (56, 76), (57, 136), (58, 262), (59, 74), (60, 266), (61, 226),
    (62, 139), (63, 183), (64, 189), (65, 79), (66, 188), (67, 128),
    (69, 202), (70, 26), (71, 85), (73, 17),
]


def least_squares(m, x, y):
    y = np.asarray(y, dtype=float).reshape(-1)
    x = np.asarray(x, dtype=float).reshape(len(y), m)
    C = np.ones((len(y), m + 1))
    C[:, 1:] = x
    theta = np.linalg.inv(C.T @ C) @ C.T @ y
    return theta.tolist()


x, y = zip(*discrete_series)
y_mean = sum(y) / len(y)

squared_deviations = []
for value in y:
    deviation = value - y_mean
    squared_deviations.append(deviation ** 2)
total_sum = sum(squared_deviations)

results = []

print("Лабораторная 6.1. Метод наименьших квадратов")
print("\nЗадание 1. Универсальная функция МНК")
print("θ = (CᵀC)⁻¹Cᵀy")

print("\nЗадание 2. Полиномиальные модели")

plt.figure(figsize=(10, 4))
plt.scatter(x, y, color="blue", label="Исходные данные")

for degree, color in [(5, "red"), (3, "green")]:
    factors = []
    for age in x:
        row = []
        for power in range(1, degree + 1):
            row.append(age ** power)
        factors.append(row)

    theta = least_squares(degree, factors, y)

    y_model = []
    for age in x:
        model_terms = []
        for power, coefficient in enumerate(theta):
            term = coefficient * age ** power
            model_terms.append(term)
        predicted = sum(model_terms)
        y_model.append(predicted)

    residual_squares = []
    for observed, predicted in zip(y, y_model):
        residual = observed - predicted
        residual_squares.append(residual ** 2)
    residual_sum = sum(residual_squares)

    r_squared = 1 - residual_sum / total_sum
    results.append((degree, r_squared))

    equation = f"ŷ = {theta[0]:.10g}"
    for power, coefficient in enumerate(theta[1:], 1):
        sign = "+" if coefficient >= 0 else "−"
        term = "x" if power == 1 else f"x^{power}"
        equation += f" {sign} {abs(coefficient):.10g}*{term}"

    print(f"\nПолином {degree}-й степени")
    linearization = []
    for power in range(1, degree + 1):
        if power == 1:
            linearization.append("x1 = x")
        else:
            linearization.append(f"x{power} = x^{power}")
    print("Линеаризация: " + ", ".join(linearization))
    print(equation)
    print(f"R² = {r_squared:.4f}")

    plt.plot(x, y_model, color=color,
             label=f"Полином {degree}-й степени, R² = {r_squared:.4f}")

best_degree, best_r_squared = max(results, key=lambda result: result[1])
print(f"\nВЫВОД: полином {best_degree}-й степени лучше по R² = {best_r_squared:.6f}.")

plt.xticks(x, rotation=90, fontsize=8)
plt.xlabel("Возраст, лет")
plt.ylabel("Частота")
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
