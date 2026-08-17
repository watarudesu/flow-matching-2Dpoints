#%%
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from matplotlib.animation import FuncAnimation
from IPython.display import HTML


# ============================================================
# 1. Flow Matchingモデル
# ============================================================

class FlowModel(nn.Module):
    def __init__(self, hidden_dim=128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(3, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, 2)
        )

    def forward(self, x, t):
        # x: [batch, 2]
        # t: [batch, 1]

        input_data = torch.cat([x, t], dim=-1)

        return self.net(input_data)


# ============================================================
# 2. 学習1ステップ
# ============================================================

def train_step(model, optimizer, x0, x1):

    optimizer.zero_grad()

    batch_size = x0.shape[0]

    # ランダムな時刻 t
    t = torch.rand(batch_size, 1)

    # x0 → x1 の途中の位置
    x_t = (1 - t) * x0 + t * x1

    # 正解となる速度
    v_target = x1 - x0

    # モデルの予測速度
    v_pred = model(x_t, t)

    # 損失
    loss = nn.functional.mse_loss(
        v_pred,
        v_target
    )

    # 学習
    loss.backward()
    optimizer.step()

    return loss.item()


# ============================================================
# 3. チェッカーボード上の点を生成
# ============================================================

def sample_checkerboard_points(num_points):

    points = []

    while len(points) < num_points:

        # [-2, 2] の範囲からランダムに点を作る
        x = torch.rand(1).item() * 4 - 2
        y = torch.rand(1).item() * 4 - 2

        # マスの大きさ
        cell_size = 1.0

        # どのマスに入っているか
        ix = int(
            torch.floor(
                torch.tensor(x / cell_size)
            ).item()
        )

        iy = int(
            torch.floor(
                torch.tensor(y / cell_size)
            ).item()
        )

        # 黒マスだけ採用
        if (ix + iy) % 2 == 0:
            points.append([x, y])

    return torch.tensor(
        points,
        dtype=torch.float32
    )


# ============================================================
# 4. アニメーション用の生成
# ============================================================

def generate_trajectory(
    model,
    num_steps=100,
    num_points=2000
):

    # --------------------------------------------------------
    # 最初はランダムな点
    # --------------------------------------------------------

    x = torch.randn(
        num_points,
        2
    )

    # 時間刻み
    dt = 1.0 / num_steps

    # --------------------------------------------------------
    # 各時刻の点群を保存する
    # --------------------------------------------------------

    trajectory = [x.clone()]

    # --------------------------------------------------------
    # ODEをEuler法で解く
    # --------------------------------------------------------

    for step in range(num_steps):

        # 現在の時刻
        t = torch.full(
            (num_points, 1),
            step * dt
        )

        # 速度を予測
        with torch.no_grad():

            v = model(
                x,
                t
            )

        # 点を移動
        x = x + v * dt

        # 現在の位置を保存
        trajectory.append(
            x.clone()
        )

    return trajectory


# ============================================================
# 5. モデルとOptimizer
# ============================================================

model = FlowModel()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=1e-3
)


# ============================================================
# 6. 学習
# ============================================================

for epoch in range(10000):

    # --------------------------------------------------------
    # 初期分布
    # --------------------------------------------------------

    x0 = torch.randn(
        128,
        2
    )

    # --------------------------------------------------------
    # 目標分布
    # --------------------------------------------------------

    x1 = sample_checkerboard_points(
        128
    )

    # --------------------------------------------------------
    # 学習
    # --------------------------------------------------------

    loss = train_step(
        model,
        optimizer,
        x0,
        x1
    )

    # --------------------------------------------------------
    # 損失を表示
    # --------------------------------------------------------

    if epoch % 1000 == 0:

        print(
            f"Epoch {epoch}, "
            f"Loss: {loss:.4f}"
        )


# ============================================================
# 7. 2000個の点を生成
# ============================================================

trajectory = generate_trajectory(
    model,
    num_steps=100,
    num_points=2000
)


# ============================================================
# 8. アニメーション表示
# ============================================================

fig, ax = plt.subplots(
    figsize=(6, 6)
)


# ------------------------------------------------------------
# グラフの範囲
# ------------------------------------------------------------

ax.set_xlim(
    -2,
    2
)

ax.set_ylim(
    -2,
    2
)

ax.set_aspect(
    "equal"
)


# ------------------------------------------------------------
# 最初の点群
# ------------------------------------------------------------

initial_points = trajectory[0]

scatter = ax.scatter(
    initial_points[:, 0].numpy(),
    initial_points[:, 1].numpy(),
    s=10
)


# ------------------------------------------------------------
# アニメーション更新関数
# ------------------------------------------------------------

def update(frame):

    points = trajectory[frame]

    # 点の位置を更新
    scatter.set_offsets(
        points.numpy()
    )

    # 時刻を表示
    t = frame / 100

    ax.set_title(
        f"Flow Matching    t = {t:.2f}"
    )

    return scatter,


# ============================================================
# 9. アニメーション作成
# ============================================================

animation = FuncAnimation(
    fig,
    update,
    frames=len(trajectory),
    interval=50,
    blit=True
)


# ============================================================
# 10. Jupyter / VS Codeで表示
# ============================================================

HTML(
    animation.to_jshtml()
)