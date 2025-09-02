import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter
from scipy.spatial.transform import Rotation as R
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# ===== データ読み込み =====
move = pd.read_csv("movelog_00070830_164657.csv", sep=",")
rotate = pd.read_csv("rotatelog_00070830_164657.csv", sep=",")

# timestamp を float に
move["timestamp"] = move["timestamp"].astype(float)
rotate["timestamp"] = rotate["timestamp"].astype(float)

# マージ
df = pd.merge_asof(move.sort_values("timestamp"),
                   rotate.sort_values("timestamp"),
                   on="timestamp")

# Δt
df["dt"] = df["timestamp"].diff().fillna(0.01)

# ===== 位置推定 =====
velocity = np.zeros((len(df), 3))
position = np.zeros((len(df), 3))
for i in range(1, len(df)):
    dt = df["dt"].iloc[i]
    acc = df[["ax", "ay", "az"]].iloc[i].values
    velocity[i] = velocity[i-1] + acc * dt
    position[i] = position[i-1] + velocity[i] * dt
df[["x", "y", "z"]] = position

# ===== 姿勢推定 =====
angles = np.zeros((len(df), 3))  # roll, pitch, yaw
for i in range(1, len(df)):
    dt = df["dt"].iloc[i]
    gyro = df[["roll", "pitch", "yaw"]].iloc[i].values  # 角速度
    angles[i] = angles[i-1] + gyro * dt
df[["roll", "pitch", "yaw"]] = angles

# ===== 可視化準備 =====
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")

ax.set_xlim(np.min(position[:,0])-1, np.max(position[:,0])+1)
ax.set_ylim(np.min(position[:,1])-1, np.max(position[:,1])+1)
ax.set_zlim(np.min(position[:,2])-1, np.max(position[:,2])+1)
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")

# 軌跡
traj_line, = ax.plot([], [], [], 'k-', lw=1)

# スマホ軸 (赤x, 緑y, 青z)
axis_lines = [ax.plot([], [], [], c)[0] for c in ['r', 'g', 'b']]

# スマホの板（Poly3DCollection）
phone_poly = Poly3DCollection([], alpha=0.9)
ax.add_collection3d(phone_poly)

# ===== スマホの形（縦画面 長方形, 原点中心） =====
w, h = 0.3, 0.6  # 横幅, 縦長
phone_vertices = np.array([
    [-w/2, -h/2, 0], [ w/2, -h/2, 0],
    [ w/2,  h/2, 0], [-w/2,  h/2, 0]
])

def update(frame):
    # 軌跡更新
    traj_line.set_data(position[:frame,0], position[:frame,1])
    traj_line.set_3d_properties(position[:frame,2])

    # 姿勢
    roll, pitch, yaw = df[["roll","pitch","yaw"]].iloc[frame]
    Rmat = R.from_euler('xyz', [roll, pitch, yaw]).as_matrix()

    # スマホ座標を回転
    rotated = (Rmat @ phone_vertices.T).T + position[frame]

    # グラデーション色（y座標で変える）
    facecolor_front = [(0,0,0, 0.7)]  # 黒
    facecolor_back  = [(1,0.5,0, 0.7)]  # オレンジ

    # 表と裏（2枚ポリゴンを描く）
    polys = [
        [rotated[0], rotated[1], rotated[2], rotated[3]], # front
        [rotated[3], rotated[2], rotated[1], rotated[0]]  # back
    ]
    phone_poly.set_verts(polys)
    phone_poly.set_facecolors([facecolor_front[0], facecolor_back[0]])

    # 軸矢印
    axes = np.array([[1,0,0],[0,1,0],[0,0,1]])
    rotated_axes = Rmat @ (axes.T*0.5)  # 矢印長さ=0.5
    origin = position[frame]
    for line, vec in zip(axis_lines, rotated_axes.T):
        line.set_data([origin[0], origin[0]+vec[0]],
                      [origin[1], origin[1]+vec[1]])
        line.set_3d_properties([origin[2], origin[2]+vec[2]])

    return traj_line, phone_poly, *axis_lines

ani = FuncAnimation(fig, update, frames=len(df), interval=50, blit=False)

'''# ===== 動画として保存 =====
writer = FFMpegWriter(fps=20, bitrate=1800)
ani.save("iphone_motion.mp4", writer=writer)'''

plt.show()