"""Display recorded motion without modifying Sionna's physical scene."""

import numpy as np
from matplotlib.lines import Line2D


def motion_tracks(uav, users):
    import matplotlib.pyplot as plt

    tracks = [("UAV", uav, ["uav_x", "uav_y", "uav_z"], (1.0, 0.15, 0.05))]
    for i, (uid, track) in enumerate(users.groupby("user_id", sort=True)):
        tracks.append(
            (
                f"U{uid}",
                track.sort_values("time_s"),
                ["user_x", "user_y", "user_z"],
                plt.get_cmap("tab10")(i % 10)[:3],
            )
        )
    return tracks


def add_render_routes(
    fig,
    tracks,
    time_s,
    camera_position,
    look_at,
    resolution,
    fov=45,
    ax=None,
    show_legend=True,
    user_frame=None,
):
    """Project routes onto the rendered image; overlays intentionally ignore occlusion."""
    position = np.asarray(camera_position, dtype=float)
    forward = np.asarray(look_at, dtype=float) - position
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    width, height = resolution
    focal = width / (2 * np.tan(np.deg2rad(fov) / 2))

    def project(points):
        relative = points - position
        depth = relative @ forward
        valid = depth > 0
        x = np.full(len(points), np.nan)
        y = x.copy()
        x[valid] = width / 2 - 0.5 + focal * (relative[valid] @ right) / depth[valid]
        y[valid] = height / 2 - 0.5 - focal * (relative[valid] @ up) / depth[valid]
        return x, y

    ax = fig.axes[0] if ax is None else ax
    handles = []
    for name, track, columns, color in tracks:
        points = track[columns].to_numpy(dtype=float)
        times = track.time_s.to_numpy()
        x, y = project(points)
        before = times <= time_s
        after = times >= time_s
        ax.plot(x[before], y[before], color=color, linewidth=1.8)
        ax.plot(
            x[after], y[after], color=color, linewidth=1.8, linestyle="--", alpha=0.85
        )
        ax.scatter(x[0], y[0], color=color, marker="x", s=30)
        ax.scatter(
            x[-1], y[-1], facecolors="none", edgecolors=[color], marker="s", s=30
        )
        index = int(np.argmin(abs(times - time_s)))
        if name == "UAV":
            ax.scatter(
                x[index],
                y[index],
                color=color,
                marker="*",
                s=100,
                edgecolors="black",
                linewidths=0.5,
                zorder=8,
            )
        elif user_frame is not None:
            value = float(
                user_frame.loc[
                    user_frame.user_id.eq(int(name[1:])), "satisfaction"
                ].iloc[0]
            )
            ax.scatter(
                x[index],
                y[index],
                c=[100 * value],
                cmap="viridis",
                vmin=0,
                vmax=100,
                s=30,
                edgecolors="black",
                linewidths=0.4,
                zorder=7,
            )
        if name != "UAV":
            offset = {"U3": (-40, 24), "U4": (10, 36), "U5": (20, -16)}.get(
                name, (5, 7)
            )
            ax.annotate(
                name,
                (x[index], y[index]),
                xytext=offset,
                textcoords="offset points",
                arrowprops=dict(arrowstyle="-", color=color, linewidth=0.7),
                fontsize=8,
                color="black",
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"),
            )
        handles.append(Line2D([], [], color=color, label=name))
    handles.extend(
        [
            Line2D([], [], color="black", label="Past", linestyle="-"),
            Line2D([], [], color="black", label="Recorded future", linestyle="--"),
        ]
    )
    if show_legend:
        ax.legend(handles=handles, loc="upper left", fontsize=8, ncol=3)
    ax.set_xlim(-0.5, width - 0.5)
    ax.set_ylim(height - 0.5, -0.5)


def render_controller_comparison(
    root,
    results_dir,
    controllers,
    keys,
    labels,
    paths,
    users,
    time_s,
    title,
    output,
    show_user_trails=True,
):
    """Render recorded controller snapshots; pass output=None to skip saving."""
    import matplotlib.pyplot as plt
    import yaml
    from sionna.rt import Camera
    from visualize_evaluation import create_scene

    configs = {
        key: yaml.safe_load(
            (results_dir / controllers[key][1] / "config.yaml").read_text()
        )
        for key in keys
    }
    first = keys[0]
    if any(configs[key]["scene"] != configs[first]["scene"] for key in keys):
        raise ValueError("Controllers use different scene configurations.")
    initial = users[first][users[first].step.eq(users[first].step.min())].sort_values(
        "user_id"
    )
    scene = create_scene(
        configs[first], initial[["user_x", "user_y", "user_z"]].to_numpy()
    )
    scene.uav.color = (1.0, 0.15, 0.05)
    scene.uav.display_radius = 8.0
    for receiver in scene.users:
        receiver.display_radius = 4.0
    xy = np.vstack(
        [users[first][["user_x", "user_y"]].to_numpy()]
        + [paths[key][["uav_x", "uav_y"]].to_numpy() for key in keys]
    )
    center = ((xy.min(axis=0) + xy.max(axis=0)) / 2).tolist()
    span = max(float(np.ptp(xy, axis=0).max()), 150.0)
    position = [center[0], center[1] - 0.75 * span, 1.5 * span]
    target = [center[0], center[1], 30.0]
    camera = Camera(position=position, look_at=target)
    resolution = (1800, 1700)

    fig, axes = plt.subplots(
        1,
        len(keys),
        figsize=(8 * len(keys), 8.5),
        layout="constrained",
    )

    fig.get_layout_engine().set(
        w_pad=0.03,
        h_pad=0.03,
        wspace=0.02,
        hspace=0.02,
    )
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, keys):
        row = paths[key][paths[key].time_s.eq(time_s)].iloc[0]
        frame = users[key][users[key].time_s.eq(time_s)].sort_values("user_id")
        if len(frame) != len(scene.users):
            raise ValueError(f"Incomplete user frame: {key}")
        scene.uav.position = (
            row[["uav_x", "uav_y", "uav_z"]].to_numpy(dtype=float).tolist()
        )
        scene.set_user_positions(frame[["user_x", "user_y", "user_z"]].to_numpy())
        for receiver, value in zip(scene.users, frame.satisfaction):
            receiver.color = tuple(
                float(v) for v in plt.get_cmap("viridis")(float(value))[:3]
            )
        rendered = scene.scene.render(
            camera=camera,
            resolution=resolution,
            num_samples=32,
            fov=45,
            show_devices=True,
            show_orientations=False,
        )
        pixels = np.asarray(rendered.axes[0].images[0].get_array()).copy()
        plt.close(rendered)
        ax.imshow(pixels)
        tracks = motion_tracks(paths[key], users[key])
        if not show_user_trails:
            tracks = tracks[:1]
        add_render_routes(
            fig,
            tracks,
            time_s,
            position,
            target,
            resolution,
            ax=ax,
            show_legend=False,
            user_frame=frame,
        )
        for text in ax.texts:
            text.set_fontsize(12)

        for line in ax.lines:
            line.set_linewidth(2.2)
        ax.set_title(
            f"{labels[key]}\nUAV altitude: {row.uav_z:.0f} m | satisfaction: "
            f"{100*row.mean_satisfaction:.1f}%",
            fontsize=16,
        )
        ax.axis("off")
    fig.suptitle(
        title
        + "\nSolid: past routes • dashed: recorded future • ×: starts • squares: ends\n"
        "Route overlays are visible through buildings; they are not radio paths.",
        fontsize=13,
    )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=150, bbox_inches="tight")
    return fig


def add_preview_routes(scene, tracks, time_s):
    """Adapter to the installed Sionna 2.x previewer's internal line API."""
    widget = getattr(scene, "_preview_widget", None)
    if widget is None or not hasattr(widget, "_plot_lines"):
        raise RuntimeError(
            "This Sionna preview version does not support trajectory overlays."
        )
    for _, track, columns, color in tracks:
        points = track[columns].to_numpy(dtype=float)
        times = track.time_s.to_numpy()
        if len(points) < 2:
            continue
        indices = np.arange(len(points) - 1)
        past = times[1:] <= time_s
        # Dashed future: alternating recorded segments (exact coordinates retained).
        future = ~past & (indices % 2 == 0)
        for mask, width in [(past, 3.0), (future, 2.0)]:
            if mask.any():
                widget._plot_lines(
                    points[:-1][mask],
                    points[1:][mask],
                    np.tile(color, (int(mask.sum()), 1)),
                    width,
                )
