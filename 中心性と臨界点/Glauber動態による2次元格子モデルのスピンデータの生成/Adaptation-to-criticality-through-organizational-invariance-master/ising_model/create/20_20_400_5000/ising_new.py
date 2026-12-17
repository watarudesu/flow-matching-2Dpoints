
import os
import csv
import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# 1. シミュレーション設定
# ============================================================

L = 20                      # 格子の一辺
N = L * L                   # 全スピン数

J = 1.0                     # 最近接相互作用の強さ
H = 0.0                     # 外部磁場

T_MIN = 1.00            # 温度の下限
T_MAX = 6.00                # 温度の上限
T_STEP = 0.05               # 温度の刻み幅

BURN_IN = 2000              # 初期緩和ステップ数
N_SAMPLES = 5000            # 保存する時系列のステップ数

RANDOM_SEED = 42

OUTPUT_DIR = "ising_temperature_results"

# 乱数の初期化
np.random.seed(RANDOM_SEED)


# ============================================================
# 2. 2次元イジングモデル
# ============================================================

class IsingModel:

    def __init__(self, L, J=1.0, H=0.0):

        self.L = L
        self.N = L * L
        self.J = J
        self.H = H

        # スピンをランダムに初期化（+1 または -1）
        self.s = np.random.choice([-1, 1], size=(L, L))

    # --------------------------------------------------------
    # Glauber dynamicsによる1スピンの更新
    # --------------------------------------------------------

    def glauber_step(self, beta):

        # 更新するスピンの順番をランダムにする
        indices = np.random.permutation(self.N)

        for index in indices:

            i = index // self.L
            j = index % self.L

            # 周期境界条件を適用した最近接スピン
            neighbors = (
                self.s[(i - 1) % self.L, j]
                + self.s[(i + 1) % self.L, j]
                + self.s[i, (j - 1) % self.L]
                + self.s[i, (j + 1) % self.L]
            )

            # スピン反転によるエネルギー差
            delta_E = 2.0 * self.s[i, j] * (
                self.J * neighbors + self.H
            )

            # Glauber反転確率
            p_flip = 1.0 / (1.0 + np.exp(beta * delta_E))

            # 確率に従ってスピンを反転
            if np.random.rand() < p_flip:
                self.s[i, j] *= -1

    # --------------------------------------------------------
    # 1ステップ（全スピンを1回ずつ更新）
    # --------------------------------------------------------

    def sweep(self, beta):

        self.glauber_step(beta)

    # --------------------------------------------------------
    # 磁化
    # --------------------------------------------------------

    def magnetization(self):

        return np.sum(self.s) / self.N

    # --------------------------------------------------------
    # 時系列データの生成
    # --------------------------------------------------------

    def generate_timeseries(self, temperature,
                            burn_in, n_samples):

        beta = 1.0 / temperature

        # 初期緩和
        for _ in range(burn_in):
            self.sweep(beta)

        # 時系列の保存
        # shape = (時間ステップ数, 全スピン数)
        spin_data = np.zeros(
            (n_samples, self.N),
            dtype=np.int8
        )

        magnetization_data = np.zeros(n_samples)

        for t in range(n_samples):

            self.sweep(beta)

            # 全スピンの状態を保存
            spin_data[t] = self.s.flatten().copy()

            # 磁化を保存
            magnetization_data[t] = self.magnetization()

        return spin_data, magnetization_data


# ============================================================
# 3. 磁化率の計算
# ============================================================

def calculate_susceptibility(magnetization_data, temperature):

    beta = 1.0 / temperature

    mean_m = np.mean(magnetization_data)
    mean_m2 = np.mean(magnetization_data ** 2)

    susceptibility = beta * N * (mean_m2 - mean_m ** 2)

    return susceptibility


# ============================================================
# 4. 温度ごとのシミュレーション
# ============================================================

def main():

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    temperatures = np.round(
        np.arange(
            T_MIN,
            T_MAX + T_STEP * 0.5,
            T_STEP
        ),
        8
    )

    results = []

    print("====================================")
    print(" Ising model: Glauber dynamics")
    print("====================================")
    print(f"Lattice size : {L} x {L}")
    print(f"Number of spins : {N}")
    print(f"Temperature range : {T_MIN} - {T_MAX}")
    print(f"Temperature interval : {T_STEP}")
    print(f"Burn-in : {BURN_IN}")
    print(f"Samples : {N_SAMPLES}")
    print("====================================")

    for k, temperature in enumerate(temperatures):

        print(
            f"[{k + 1}/{len(temperatures)}] "
            f"Temperature = {temperature:.2f}"
        )

        # 温度ごとにモデルを初期化
        model = IsingModel(L, J, H)

        # 時系列データを生成
        spin_data, magnetization_data = (
            model.generate_timeseries(
                temperature,
                BURN_IN,
                N_SAMPLES
            )
        )

        # 磁化率を計算
        susceptibility = calculate_susceptibility(
            magnetization_data,
            temperature
        )

        mean_m = np.mean(magnetization_data)
        mean_abs_m = np.mean(np.abs(magnetization_data))

        # ----------------------------------------------------
        # 時系列データを保存
        # ----------------------------------------------------

        filename = (
            f"spins_T_{temperature:.2f}.npz"
        )

        filepath = os.path.join(
            OUTPUT_DIR,
            filename
        )

        np.savez_compressed(
            filepath,
            spins=spin_data,
            magnetization=magnetization_data,
            temperature=temperature,
            lattice_size=L,
            number_of_spins=N,
            J=J,
            H=H,
            burn_in=BURN_IN
        )

        # 結果を記録
        results.append([
            temperature,
            mean_m,
            mean_abs_m,
            susceptibility
        ])

        print(
            f"  Mean magnetization = {mean_m:.5f}"
        )
        print(
            f"  Susceptibility = {susceptibility:.5f}"
        )
        print(
            f"  Saved: {filepath}"
        )

    # ========================================================
    # 5. 磁化率の結果をCSVに保存
    # ========================================================

    csv_path = os.path.join(
        OUTPUT_DIR,
        "susceptibility_results.csv"
    )

    with open(
        csv_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as f:

        writer = csv.writer(f)

        writer.writerow([
            "Temperature",
            "Mean_Magnetization",
            "Mean_Absolute_Magnetization",
            "Susceptibility"
        ])

        writer.writerows(results)

    # ========================================================
    # 6. 温度と磁化率のグラフ
    # ========================================================

    results = np.array(results)

    temp_values = results[:, 0]
    susceptibility_values = results[:, 3]

    plt.figure(figsize=(9, 6))

    plt.plot(
        temp_values,
        susceptibility_values,
        marker="o",
        markersize=4,
        linewidth=1.5
    )

    plt.axvline(
        x=2.269,
        linestyle="--",
        label=r"Theoretical $T_c \approx 2.269$"
    )

    plt.xlabel("Temperature (T)", fontsize=13)
    plt.ylabel("Magnetic Susceptibility", fontsize=13)

    plt.title(
        "Magnetic Susceptibility vs Temperature",
        fontsize=14
    )

    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()

    graph_path = os.path.join(
        OUTPUT_DIR,
        "susceptibility_vs_temperature.png"
    )

    plt.savefig(
        graph_path,
        dpi=300
    )

    plt.show()

    print("\n====================================")
    print("Simulation completed.")
    print(f"Results directory: {OUTPUT_DIR}")
    print(f"CSV: {csv_path}")
    print(f"Graph: {graph_path}")
    print("====================================")


if __name__ == "__main__":
    main()
