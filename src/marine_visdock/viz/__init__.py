"""顶刊科研可视化与 3D 动态海面渲染模块。"""

from marine_visdock.viz.dynamic_wave_renderer import (
    DynamicWaveSceneRenderer,
    EpisodeReplay,
    SmoothChaseCamera,
    evaluate_wave_surface_and_grad,
    make_berth_closeup_camera,
    make_harbor_overview_camera,
    rollout_episode_replay,
)
from marine_visdock.viz.media_composer import (
    FFmpegVideoWriter,
    VideoArtifactInfo,
    render_dual_view_showcase_video,
    render_keyframe_sequence_figure,
    render_method_comparison_figure,
    render_quad_comparison_video,
)
from marine_visdock.viz.pub_style import (
    PUB_COLORS,
    add_wave_vector_inset,
    apply_pub_style,
    draw_catamaran_hull,
    draw_harbor_plan,
    marine_wave_cmap,
    safety_heat_cmap,
    set_panel_title,
    style_ax,
    style_twin_ax,
    wilson_ci,
)

__all__ = [
    "DynamicWaveSceneRenderer",
    "EpisodeReplay",
    "FFmpegVideoWriter",
    "PUB_COLORS",
    "SmoothChaseCamera",
    "VideoArtifactInfo",
    "add_wave_vector_inset",
    "apply_pub_style",
    "draw_catamaran_hull",
    "draw_harbor_plan",
    "evaluate_wave_surface_and_grad",
    "make_berth_closeup_camera",
    "make_harbor_overview_camera",
    "marine_wave_cmap",
    "render_dual_view_showcase_video",
    "render_keyframe_sequence_figure",
    "render_method_comparison_figure",
    "render_quad_comparison_video",
    "rollout_episode_replay",
    "safety_heat_cmap",
    "set_panel_title",
    "style_ax",
    "style_twin_ax",
    "wilson_ci",
]
