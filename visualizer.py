import plotly.graph_objects as go
import numpy as np


def render_point_cloud(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    probs: np.ndarray,
    phases: np.ndarray,
    title: str = "Quantum State",
    color_by: str = "density",  # "density" or "phase"
):
    if color_by == "phase":
        color_vals = phases
        colorscale = "HSV"
        c_title = "Phase (rad)"
    else:
        # Log-scale helps faint outer shells stay visible
        color_vals = np.log10(probs + 1e-12)
        colorscale = "Plasma"
        c_title = "log10(|ψ|²)"

    fig = go.Figure(
        data=[
            go.Scatter3d(
                x=x,
                y=y,
                z=z,
                mode="markers",
                marker=dict(
                    size=2.0,
                    color=color_vals,
                    colorscale=colorscale,
                    opacity=0.65,
                    colorbar=dict(title=c_title),
                ),
            )
        ]
    )

    fig.update_layout(
        title=title,
        template="plotly_dark",
        scene=dict(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            zaxis=dict(visible=False),
            aspectmode="data",
        ),
        margin=dict(l=0, r=0, b=0, t=40),
    )
    fig.show()
