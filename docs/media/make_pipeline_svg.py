"""Draw docs/media/pipeline_{light,dark}.svg: one brick's path through the system, and how the policy was made.

    python docs/media/make_pipeline_svg.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
THEMES = {
    "light": dict(bg="#ffffff", box="#f4f4f4", line="#b8b8b8", text="#191919", text2="#666666",
                  accent="#257de0", accent_text="#ffffff", accent_soft="#e3effc"),
    "dark": dict(bg="#191919", box="#262626", line="#5c5c5c", text="#efefef", text2="#9c9c9c",
                 accent="#338ced", accent_text="#ffffff", accent_soft="#1d2d40"),
}
W, H = 980, 330
BW, BH, GAP = 128, 74, 22
ROW1_Y, ROW2_Y = 70, 230

# one brick, left to right: (title, line 2, line 3, learned?)
ROW1 = [("Build order", "layer by layer,", "fingers kept clear", False),
        ("Pick", "cuRobo MoveJ +", "Cartesian MoveL", False),
        ("Carry", "cuRobo, brick", "orientation held", False),
        ("Approach", "ACT policy: cameras", "+ joints -> chunks", True),
        ("Press", "force-guided,", "until the snap", False),
        ("Check", "connected, level,", "right cells", False)]
# how the policy was made
ROW2 = [("Scripted teacher", "controller + noise", "+ 2 targeted retries"),
        ("Dataset", "1,629 episodes", "LeRobot v3, 3 cameras"),
        ("Training", "ACT, relative actions", "H100, 1.05 M steps")]


def box(x, y, w, h, t, title, l2, l3, learned=False):
    fill = t["accent"] if learned else t["box"]
    stroke = t["accent"] if learned else t["line"]
    c1 = t["accent_text"] if learned else t["text"]
    c2 = t["accent_text"] if learned else t["text2"]
    cx = x + w / 2
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{stroke}" stroke-width="1.5"/>'
            f'<text x="{cx}" y="{y + 25}" text-anchor="middle" font-size="14" font-weight="600" fill="{c1}">{title}</text>'
            f'<text x="{cx}" y="{y + 45}" text-anchor="middle" font-size="11.5" fill="{c2}">{l2}</text>'
            f'<text x="{cx}" y="{y + 61}" text-anchor="middle" font-size="11.5" fill="{c2}">{l3}</text>')


def arrow(x1, y1, x2, y2, t, color=None):
    c = color or t["line"]
    return f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{c}" stroke-width="2" marker-end="url(#a_{c[1:]})"/>'


for mode, t in THEMES.items():
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
             f'font-family="-apple-system, Segoe UI, Helvetica, Arial, sans-serif">',
             "<defs>" + "".join(
                 f'<marker id="a_{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
                 f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                 for c in (t["line"], t["accent"])) + "</defs>",
             f'<rect width="{W}" height="{H}" rx="12" fill="{t["bg"]}"/>',
             f'<text x="24" y="36" font-size="15" font-weight="600" fill="{t["text"]}">For every brick of the structure</text>',
             f'<text x="24" y="{ROW2_Y - 22}" font-size="15" font-weight="600" fill="{t["text"]}">How the policy was made</text>']
    x0 = 24
    xs = [x0 + i * (BW + GAP) for i in range(len(ROW1))]
    for i, (a, b, c, learned) in enumerate(ROW1):
        parts.append(box(xs[i], ROW1_Y, BW, BH, t, a, b, c, learned))
        if i:
            parts.append(arrow(xs[i - 1] + BW + 2, ROW1_Y + BH / 2, xs[i] - 3, ROW1_Y + BH / 2, t))
    # next brick: from Check back over the top
    xl, xr = xs[0] + BW / 2, xs[-1] + BW / 2
    parts.append(f'<path d="M{xr},{ROW1_Y - 2} V{ROW1_Y - 14} H{xl} V{ROW1_Y - 4}" fill="none" stroke="{t["line"]}" '
                 f'stroke-width="1.5" stroke-dasharray="4 4" marker-end="url(#a_{t["line"][1:]})"/>')
    parts.append(f'<text x="{(xl + xr) / 2}" y="{ROW1_Y - 19}" text-anchor="middle" font-size="11.5" '
                 f'fill="{t["text2"]}">next brick (a brick whose support failed is skipped)</text>')
    # row 2: teacher -> dataset -> training -> the Approach box
    w2 = 170
    xs2 = [x0 + i * (w2 + 34) for i in range(len(ROW2))]
    for i, (a, b, c) in enumerate(ROW2):
        parts.append(box(xs2[i], ROW2_Y, w2, BH, t, a, b, c))
        if i:
            parts.append(arrow(xs2[i - 1] + w2 + 2, ROW2_Y + BH / 2, xs2[i] - 3, ROW2_Y + BH / 2, t))
    ax = xs[3] + BW / 2                     # the Approach box's centre: Training lies right under it
    assert xs2[-1] < ax < xs2[-1] + w2
    parts.append(arrow(ax, ROW2_Y - 2, ax, ROW1_Y + BH + 4, t, t["accent"]))
    parts.append(f'<text x="{ax + 8}" y="{(ROW1_Y + BH + ROW2_Y) / 2 + 4}" font-size="11.5" '
                 f'fill="{t["text2"]}">the trained policy</text>')
    parts.append(f'<rect x="{xs[4]}" y="{ROW2_Y}" width="{xs[-1] + BW - xs[4]}" height="{BH}" rx="10" fill="{t["accent_soft"]}"/>')
    parts.append(f'<text x="{xs[4] + 14}" y="{ROW2_Y + 28}" font-size="12.5" font-weight="600" fill="{t["text"]}">Result on 5 held-out structures</text>')
    parts.append(f'<text x="{xs[4] + 14}" y="{ROW2_Y + 50}" font-size="12" fill="{t["text"]}">81.5 % of bricks placed (30 runs)</text>')
    parts.append(f'<text x="{xs[4] + 14}" y="{ROW2_Y + 66}" font-size="12" fill="{t["text2"]}">the teacher it learned from: 84 %</text>')
    parts.append("</svg>")
    open(os.path.join(HERE, f"pipeline_{mode}.svg"), "w", encoding="utf-8", newline="\n").write("".join(parts))
    print("wrote", f"pipeline_{mode}.svg")
