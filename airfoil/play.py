"""Interactive design explorer: web sliders for every design variable, a live
planform drawing, and the model's metrics + constraint violations.

    uv run python -m airfoil.play

Same Plotly/Dash pattern as linkage/app.py.  The envelope stability checks
(env_pitch / env_lat) take a couple of seconds, so sliders fire on mouse-up.
"""

import numpy as np
import jax.numpy as jnp
import plotly.graph_objects as go
from dash import Dash, Input, Output, callback, dcc, html

import airfoil.airfoil_model as am
import airfoil.optimize as ao

BASELINE = np.asarray(am.BASELINE, float)

PARAMS = [
    {"id": name.replace("_", "-"), "name": name,
     "min": float(ao.BOUNDS[name][0]), "max": float(ao.BOUNDS[name][1]),
     "step": (float(ao.BOUNDS[name][1]) - float(ao.BOUNDS[name][0])) / 200.0,
     "value": float(BASELINE[k])}
    for k, name in enumerate(am.DESIGN_VARS)
]


def _slider(p):
    return html.Div(
        [
            html.Label(f"{p['name']}  ({p['value']:.3g})",
                       style={"fontSize": "11px"}),
            dcc.Slider(
                id=p["id"], min=p["min"], max=p["max"], step=p["step"],
                value=p["value"],
                tooltip={"placement": "bottom", "always_visible": False},
                updatemode="mouseup",
            ),
        ],
        style={"padding": "2px 10px"},
    )


app = Dash(__name__)
app.layout = html.Div(
    [
        html.H3("wing design explorer", style={"margin": "6px"}),
        html.Div(
            [_slider(p) for p in PARAMS],
            style={"display": "grid", "gridTemplateColumns": "1fr 1fr 1fr",
                   "gap": "2px"},
        ),
        html.Div(
            [
                dcc.Graph(id="planform",
                          style={"flex": "1 1 45%", "height": "62vh"}),
                html.Pre(id="metrics",
                         style={"flex": "1 1 50%", "fontSize": "13px",
                                "fontFamily": "monospace", "padding": "10px",
                                "whiteSpace": "pre-wrap"}),
            ],
            style={"display": "flex"},
        ),
    ]
)


def evaluate_design(v):
    p = jnp.asarray(v)
    r = am.evaluate(p)
    l = am.lateral_evaluate(p, r)
    c = am.constraints(p, _r=r, _lat=l)
    g = am.unpack(p)
    return g, r, l, c


def planform_fig(g, r):
    pf = am.planform_of(g)
    fr = np.linspace(0.0, 1.0, 80)
    le = np.array([float(am.pf_at(pf, f)[2]) for f in fr])
    ch = np.array([float(am.pf_at(pf, f)[0]) for f in fr])
    y = fr * float(g["span"]) * 0.5
    fig = go.Figure()
    kw = dict(line=dict(color="black", width=1.5), showlegend=False,
              hoverinfo="skip")
    fig.add_trace(go.Scatter(x=np.concatenate([y, y[::-1]]),
                             y=np.concatenate([le, (le + ch)[::-1]]),
                             fill="toself", fillcolor="rgba(150,180,220,0.3)",
                             mode="lines", **kw))
    fig.add_trace(go.Scatter(x=-np.concatenate([y, y[::-1]]),
                             y=np.concatenate([le, (le + ch)[::-1]]),
                             fill="toself", fillcolor="rgba(150,180,220,0.3)",
                             mode="lines", **kw))
    cg, ac = float(r["cg_station"]), float(r["ac_station"])
    half = float(g["span"]) * 0.5
    fig.add_shape(type="line", x0=-half, x1=half, y0=cg, y1=cg,
                  line=dict(color="red", dash="dash"))
    fig.add_shape(type="line", x0=-half, x1=half, y0=ac, y1=ac,
                  line=dict(color="blue", dash="dot"))
    # motor discs
    my = float(g["motor_y"])
    for sgn in (1, -1):
        fig.add_shape(type="circle",
                      x0=sgn * my - am.PROP_DIAMETER / 2,
                      x1=sgn * my + am.PROP_DIAMETER / 2,
                      y0=-am.PROP_DIAMETER / 2, y1=am.PROP_DIAMETER / 2,
                      line=dict(color="green", width=1))
    fig.update_yaxes(scaleanchor="x", title="m aft of nose", autorange="reversed")
    fig.update_xaxes(title="span, m")
    fig.update_layout(margin=dict(l=40, r=10, t=30, b=40),
                      title="planform (red --- CG, blue ... AC)",
                      uirevision="fixed")
    return fig


def metrics_text(g, r, l, c):
    viol = {k: float(v) for k, v in c.items() if float(v) > 1e-3}
    vio = ", ".join("%s %.2f" % kv for kv in
                    sorted(viol.items(), key=lambda kv: -kv[1])) or "none"
    return "\n".join([
        f"static margin   {float(r['static_margin']):+.3f}",
        f"stall speed     {float(r['v_stall']):.1f} m/s",
        f"mass            {float(r['mass']) * 1e3:.0f} g",
        "",
        f"env_pitch mass  {float(l['env_pitch_mass']):.3f}   (floor "
        f"{am.lateral.ENV_PITCH_MASS_REF:.2f})   straight-flight-at-speed",
        f"env_lat   mass  {float(l['env_lat_mass']):.3f}   (floor "
        f"{am.lateral.ENV_LAT_MASS_REF:.2f})   yaw-stick flip",
        f"cruise: lat margin {float(l['cl_lat_margin']):+.2f}   "
        f"pitch pm {float(l['cl_pole_margin']):+.2f}   "
        f"damping {float(l['cl_damping']):.3f}",
        "",
        f"violations: {vio}",
    ])


@callback(
    Output("planform", "figure"),
    Output("metrics", "children"),
    [Input(p["id"], "value") for p in PARAMS],
)
def update(*vals):
    x = np.asarray(vals, float)
    g, r, l, c = evaluate_design(x)
    return planform_fig(g, r), metrics_text(g, r, l, c)


if __name__ == "__main__":
    # Warm the jit before serving: the first evaluation compiles the whole
    # envelope check (~30-60 s) -- do it at startup, not on the first render.
    print("compiling (one-time, ~30-60 s) ...", flush=True)
    evaluate_design(np.asarray(BASELINE))
    print("ready -- http://127.0.0.1:8050", flush=True)
    app.run(debug=False)
