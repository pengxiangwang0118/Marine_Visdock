"""面向 IEEE T-RO / Ocean Engineering / Nature 标准的统一科研出版绘图规范模块。

设计准则：
  1. 纯白纸面画布 (#FFFFFF) 与高分辨率 16:9 导出 (2400×1350, 150 DPI)，禁止灰底仪表盘与营销式总标题；
  2. 克制的 Nature / Okabe-Ito 学术配色体系（深海青、藏青、钢蓝、暗砖红、暖赭、灰紫、炭灰），拒绝荧光高饱和网游色；
  3. 中文无衬线标题/坐标标签 + STIX LaTeX 数学斜体符号 ($H_s, T_p, \\varphi, \\theta, \\psi, \\Delta GM_T, \\eta_{s,y}$)；
  4. 去除多余右/上边框，采用向内刻度 (direction='in') 与次刻度线、细浅实线网格与无框/细框图例；
  5. 港区平面图采用工程图纸风格（剖面线混凝土码头、克制护舷色块、十字准星泊位中心与真实尺度双体船廓线）；
  6. 蒙特卡洛统计指标内置 Wilson 95% 置信区间误差棒，确保统计严谨性。
"""

from __future__ import annotations

import matplotlib
import matplotlib.colors as mcolors
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import numpy as np

# 真实 Nature (NPG) / Science Robotics / Okabe-Ito 顶刊学术色板（高明度区分、色盲友好、零 AI 泥青/蛋黄感）
PUB_COLORS: dict[str, str] = {
    "primary": "#1B5E9E",    # 本文核心方法 AP-PPO（Science 深钴蓝）
    "teal": "#1B5E9E",       # 兼容旧键别名，统一映射至深钴蓝主色
    "viridian": "#2A9D8F",   # PPO (Standard)（Nature NPG 翡翠海绿）
    "taupe": "#9C755F",      # PPO (Calm)（Nature NPG 温润褐灰）
    "navy": "#26466D",       # 经典深藏青（保留给历史海试基准脚本）
    "steel": "#4A86B8",      # 清透钢蓝（辅助流场/对比参考）
    "crimson": "#D65A47",    # AP-PPO (w/o Aux)（Nature NPG 珊瑚朱红）
    "ochre": "#DF9A2B",      # AP-PPO (w/o Hist.) / 180 N 轻触线（Okabe-Ito 暖金琥珀）
    "plum": "#7D69A8",       # AP-PPO (w/o DR)（Paul Tol 柔紫罗兰）
    "slate": "#7F8C99",      # ILOS-PID（中性冷灰参考基线）
    "danger": "#C43E38",     # 顶刊克制深红（400 N 红线 / OOD 标注）
    "ood_bg": "#FAF1F0",     # 极淡瓷粉底纹（OOD / >400 N 警戒区）
    "muted": "#8C96A0",      # 中浅灰（辅助虚线）
    "grid": "#E6E9EE",       # 极浅实线网格
    "spine": "#2B303A",      # 坐标轴深炭色
    "sea_bg": "#F7FAFD",     # 港池海图极浅底色
    "concrete": "#E3E7EE",   # 混凝土码头建筑灰
    "concrete_ec": "#64748B",
    "fender": "#C68B4B",     # 橡胶护舷克制暖木棕
    "fender_ec": "#7A4E1D",
}


def apply_pub_style() -> None:
    """应用全局顶刊 Matplotlib rcParams 配置。"""
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "savefig.facecolor": "#FFFFFF",
            "savefig.edgecolor": "none",
            "font.family": "sans-serif",
            "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
            "axes.unicode_minus": False,
            "mathtext.fontset": "stix",
            "axes.edgecolor": PUB_COLORS["spine"],
            "axes.linewidth": 0.85,
            "axes.labelcolor": "#1F2937",
            "axes.labelsize": 10.2,
            "axes.labelpad": 5.0,
            "xtick.color": "#374151",
            "ytick.color": "#374151",
            "xtick.labelsize": 9.2,
            "ytick.labelsize": 9.2,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 4.0,
            "ytick.major.size": 4.0,
            "xtick.minor.size": 2.0,
            "ytick.minor.size": 2.0,
            "xtick.major.width": 0.85,
            "ytick.major.width": 0.85,
            "xtick.minor.width": 0.60,
            "ytick.minor.width": 0.60,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#D8DEE6",
            "legend.framealpha": 0.90,
            "legend.fontsize": 8.6,
            "legend.borderpad": 0.42,
            "legend.handlelength": 2.0,
            "grid.color": PUB_COLORS["grid"],
            "grid.linestyle": "-",
            "grid.linewidth": 0.65,
            "grid.alpha": 0.90,
            "lines.solid_capstyle": "round",
            "hatch.linewidth": 0.55,
        }
    )


def style_ax(
    ax: plt.Axes,
    *,
    twin_right: bool = False,
    grid_axis: str | None = "both",
    minor_x: bool = True,
    minor_y: bool = True,
    box: bool = False,
) -> None:
    """统一修饰单幅科研子图坐标轴（去顶/右多余边框、向内刻度、次刻度与底层细网格）。"""
    ax.set_axisbelow(True)
    if not box:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(bool(twin_right))
    else:
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(True)
            ax.spines[side].set_linewidth(0.85)
            ax.spines[side].set_color(PUB_COLORS["spine"])

    ax.tick_params(axis="both", which="both", direction="in", top=box, right=(box or twin_right))
    if minor_x:
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if minor_y:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    if grid_axis is not None:
        ax.grid(True, which="major", axis=grid_axis, color=PUB_COLORS["grid"], ls="-", lw=0.65)
    else:
        ax.grid(False)


def style_twin_ax(ax_r: plt.Axes, color: str, *, minor_y: bool = True) -> None:
    """克制修饰右侧双纵轴（仅在物理强耦合双量不可拆时使用）。"""
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    ax_r.spines["bottom"].set_visible(False)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_linewidth(0.85)
    ax_r.spines["right"].set_color(color)
    ax_r.tick_params(axis="y", which="both", direction="in", colors=color)
    ax_r.yaxis.label.set_color(color)
    if minor_y:
        ax_r.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax_r.grid(False)


def set_panel_title(ax: plt.Axes, tag: str, title: str, *, pad: float = 8.0) -> None:
    """左对齐期刊规范子图标题：粗体编号 (a) + 克制客观学术标题。"""
    ax.set_title(
        f"{tag}  {title}",
        loc="left",
        fontsize=10.8,
        fontweight="bold",
        color="#111827",
        pad=pad,
    )


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float, float]:
    """计算二项分布比例的 Wilson 95% 置信区间，返回 (p_hat, err_low, err_high)（均在 [0, 1]）。"""
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    lo = max(0.0, center - half)
    hi = min(1.0, center + half)
    return float(p), float(max(0.0, p - lo)), float(max(0.0, hi - p))


def safety_heat_cmap() -> mcolors.LinearSegmentedColormap:
    """构造无黄调的顶刊单色系碰撞率顺序色谱（瓷白 -> 淡粉雾 -> NPG 珊瑚 -> 深酒红）。"""
    return mcolors.LinearSegmentedColormap.from_list(
        "safety_coral_seq",
        [
            (0.00, "#F8FAFC"),
            (0.22, "#F3E5E3"),
            (0.48, "#E4B2AA"),
            (0.76, "#CC6B5E"),
            (1.00, "#9C2E2B"),
        ],
    )


def marine_wave_cmap() -> mcolors.LinearSegmentedColormap:
    """构造感知均衡的海洋波面高程发散色谱（深海蓝 -> 极淡海白 -> 暖赤陶）。"""
    return mcolors.LinearSegmentedColormap.from_list(
        "marine_wave_div",
        [
            (0.00, "#153E5C"),
            (0.25, "#3E7BA3"),
            (0.50, "#F7F9FB"),
            (0.75, "#D17A63"),
            (1.00, "#8E2B25"),
        ],
    )


def draw_harbor_plan(ax: plt.Axes, *, show_origin_label: bool = False) -> None:
    """以工程海图/建筑平面图风格绘制 U 型混凝土码头、弹性橡胶护舷与目标泊位包络。"""
    ax.set_facecolor(PUB_COLORS["sea_bg"])
    # 混凝土三面码头（工程斜向剖面线）
    quay_kw = dict(
        facecolor=PUB_COLORS["concrete"],
        edgecolor=PUB_COLORS["concrete_ec"],
        hatch="////",
        lw=0.95,
        zorder=2,
    )
    ax.add_patch(patches.Rectangle((1.60, -2.45), 0.90, 4.90, **quay_kw))
    ax.add_patch(patches.Rectangle((-1.60, 1.25), 3.20, 1.20, **quay_kw))
    ax.add_patch(patches.Rectangle((-1.60, -2.45), 3.20, 1.20, **quay_kw))

    # 弹性橡胶护舷条（精准米制坐标对齐 usv_berthing.xml）
    fender_kw = dict(
        facecolor=PUB_COLORS["fender"],
        edgecolor=PUB_COLORS["fender_ec"],
        lw=0.80,
        zorder=3,
    )
    ax.add_patch(
        patches.FancyBboxPatch(
            (1.40, -1.10), 0.24, 2.20, boxstyle="round,pad=0.01,rounding_size=0.08", **fender_kw
        )
    )
    ax.add_patch(
        patches.FancyBboxPatch(
            (-1.45, 1.06), 2.83, 0.24, boxstyle="round,pad=0.01,rounding_size=0.08", **fender_kw
        )
    )
    ax.add_patch(
        patches.FancyBboxPatch(
            (-1.45, -1.30), 2.83, 0.24, boxstyle="round,pad=0.01,rounding_size=0.08", **fender_kw
        )
    )
    for sy in (1.26, -1.26):
        ax.add_patch(patches.Circle((-1.58, sy), 0.145, **fender_kw))

    # 目标泊位包络 (2.40 m × 1.60 m) 与精密十字准星中心
    ax.add_patch(
        patches.Rectangle(
            (-1.20, -0.80),
            2.40,
            1.60,
            facecolor=PUB_COLORS["primary"],
            alpha=0.08,
            edgecolor=PUB_COLORS["primary"],
            lw=1.15,
            ls="--",
            zorder=1,
        )
    )
    ax.plot([-0.26, 0.26], [0.0, 0.0], color=PUB_COLORS["primary"], lw=1.0, zorder=5)
    ax.plot([0.0, 0.0], [-0.26, 0.26], color=PUB_COLORS["primary"], lw=1.0, zorder=5)
    ax.scatter(
        [0.0],
        [0.0],
        s=26,
        facecolor="#FFFFFF",
        edgecolor=PUB_COLORS["primary"],
        lw=1.2,
        zorder=6,
        label="目标泊位中心 (0, 0)" if show_origin_label else None,
    )


def draw_catamaran_hull(
    ax: plt.Axes,
    x: float,
    y: float,
    yaw: float,
    color: str,
    *,
    alpha: float = 0.30,
    edgecolor: str = "#1F2937",
    lw: float = 0.85,
    zorder: int = 5,
    show_bow_marker: bool = True,
) -> None:
    """按真实 2.00 m × 1.08 m 几何比例绘制双体清洁船平面俯视廓线（双浮筒 + 收集口）。"""
    pts_local = np.array(
        [
            [-1.00, -0.54],
            [0.65, -0.54],
            [1.00, -0.40],
            [1.00, -0.25],
            [0.65, -0.25],
            [0.65, 0.25],
            [1.00, 0.25],
            [1.00, 0.40],
            [0.65, 0.54],
            [-1.00, 0.54],
        ],
        dtype=np.float64,
    )
    c, s = np.cos(yaw), np.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    pts_w = (pts_local @ rot.T) + np.array([x, y])
    ax.add_patch(
        patches.Polygon(
            pts_w,
            closed=True,
            facecolor=color,
            edgecolor=edgecolor,
            alpha=alpha,
            lw=lw,
            zorder=zorder,
        )
    )
    if show_bow_marker:
        # 细中轴线指向船首方向
        p0 = np.array([x, y]) + rot @ np.array([-0.35, 0.0])
        p1 = np.array([x, y]) + rot @ np.array([0.75, 0.0])
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=edgecolor, lw=lw * 0.9, alpha=min(1.0, alpha + 0.35), zorder=zorder + 1)


def add_wave_vector_inset(
    ax: plt.Axes,
    x0: float,
    y0: float,
    angle_deg: float,
    caption: str,
    *,
    length: float = 1.35,
    color: str = PUB_COLORS["steel"],
) -> None:
    """在海图空白角落绘制克制的工程波/流方向矢量罗盘标注（无花哨底框）。"""
    rad = np.deg2rad(angle_deg)
    dx, dy = length * np.cos(rad), length * np.sin(rad)
    # 细罗盘基准圆
    r_circ = 0.24
    ax.add_patch(
        patches.Circle(
            (x0, y0), r_circ, facecolor="none", edgecolor=PUB_COLORS["muted"], lw=0.75, ls=":", zorder=6
        )
    )
    ax.annotate(
        "",
        xy=(x0 + dx, y0 + dy),
        xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", color=color, lw=1.6),
        zorder=7,
    )
    ax.text(
        x0 + dx + 0.14,
        y0 + dy - 0.06,
        caption,
        fontsize=8.3,
        color="#1F2937",
        va="top",
        ha="left",
        zorder=7,
    )
