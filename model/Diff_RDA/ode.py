import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, Circle
from scipy.stats import norm

fig, ax = plt.subplots(figsize=(8, 5.5))
ax.axis('off')
ax.set_xlim(0, 11.8)
ax.set_ylim(-7, 7)

# ========= 定义左边双峰分布 & 右边高斯噪声 =========
w1, mu1, sigma1 = 0.7, -2.0, 0.5
w2, mu2, sigma2 = 0.3,  2.0, 0.8
prior_mu, prior_sigma = 0.0, 3.0

ys = np.linspace(-3.5, 3.5, 400)

def pdf_mix(y):
    return (w1 * norm.pdf(y, loc=mu1, scale=sigma1) +
            w2 * norm.pdf(y, loc=mu2, scale=sigma2))

def pdf_prior(y):
    return norm.pdf(y, loc=prior_mu, scale=prior_sigma)

scale = 2.5
x_left0 = 0.8
x_right0 = 9.0

def left_x(y):
    p = pdf_mix(y)
    p = p / pdf_mix(ys).max()
    return x_left0 + scale * p

def right_x(y):
    p = pdf_prior(y)
    p = p / pdf_prior(ys).max()
    return x_right0 + scale * p

# ========= 左右分布曲线 =========
def draw_vertical_curve(x_func, color_map):
    points = np.array([x_func(ys), ys]).T
    for i in range(len(points) - 1):
        p0, p1 = points[i], points[i+1]
        seg = FancyArrowPatch(
            posA=p0, posB=p1,
            arrowstyle='-',
            linewidth=3,
            color=color_map(i / len(points))
        )
        ax.add_patch(seg)

draw_vertical_curve(left_x, plt.cm.viridis)
draw_vertical_curve(right_x, plt.cm.viridis)

ax.text(0.2, 6.0, "Data", fontsize=16, ha='left', va='center')
ax.text(11.6, 6.0, "Noise", fontsize=16, ha='right', va='center')

# ========= ODE trajectories =========
ode_color = "#C1D68A"
y_big = -2.0
y_small = 2.0

y_starts_raw = [y_big - 0.3, y_big, y_big + 0.3, y_small - 0.25, y_small + 0.25]
y_center = [-0.5, 0.0, 0.5]
y_sides = [-2.0, 2.0]
y_ends_raw = y_center + y_sides

y_starts = sorted(y_starts_raw)
y_ends   = sorted(y_ends_raw)

starts = [(left_x(y), y) for y in y_starts]
ends   = [(right_x(y), y) for y in y_ends]

for (xs, ys_), (xe, ye) in zip(starts, ends):
    arrow = FancyArrowPatch((xs, ys_), (xe, ye),
                            arrowstyle='-|>',
                            mutation_scale=12,
                            linewidth=2,
                            color=ode_color)
    ax.add_patch(arrow)

ax.text(5.5, 6.3, "ODE trajectories", color=ode_color, fontsize=14, ha='center')

# ========= 在中间 ODE 轨迹上标点 =========
start_special = np.array(starts[2])
end_special   = np.array(ends[2])

ts = [0.0, 0.33, 0.66, 1.0]
labels = [r"$(x_0,0)$", r"$(x_t,t)$", r"$(x_{t'},t')$", r"$(x_T,T)$"]
offsets = [(-0.4, -0.4), (-0.4, -0.8), (0.0, -0.9), (0.2, 0.4)]

red = "#C73C46"
points_on_traj = []

for t, lab, off in zip(ts, labels, offsets):
    pt = (1 - t) * start_special + t * end_special
    circle = Circle(pt, 0.08, color=red)
    ax.add_patch(circle)
    ax.text(pt[0] + off[0], pt[1] + off[1], lab, fontsize=11)
    points_on_traj.append(pt)

# ========= 拱形红色箭头，从各个 x_t 弯回 x_0 =========
x0_point = points_on_traj[0]
curved_sources = points_on_traj[1:]  # x_t, x_{t'}, x_T

rads = [0.3, -0.4, 0.5]
arc_labels = [r"$f_\theta(x_t,t)$",
              r"$f_\theta(x_{t'},t')$",
              r"$f_\theta(x_T,T)$"]

for i, (pt, rad, lab) in enumerate(zip(curved_sources, rads, arc_labels)):
    arrow_back = FancyArrowPatch(
        posA=(pt[0], pt[1]),
        posB=(x0_point[0], x0_point[1]),
        arrowstyle='-|>',
        mutation_scale=12,
        linewidth=2,
        color=red,
        alpha=0.95,
        connectionstyle=f"arc3,rad={rad}"
    )
    ax.add_patch(arrow_back)
    
    # 调整文字位置和大小
    mid = 0.5 * (pt + x0_point)
    if i == 0:      # f(x_t,t)
        y_offset = 1.0
    elif i == 1:    # f(x_{t'},t')
        y_offset = -2.8
    else:           # f(x_T,T)
        y_offset = 3.2
    ax.text(mid[0] + 0.2, mid[1] + y_offset, lab,
            color=red, fontsize=14, ha='center', fontweight='bold')

plt.tight_layout()
plt.savefig('ode_trajectory_diagram.png', dpi=300, bbox_inches='tight')
plt.show()

print("图片已保存为 ode_trajectory_diagram.png")