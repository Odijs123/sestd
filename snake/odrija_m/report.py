"""Generate the visual experiment report using only inline SVG and HTML."""

from __future__ import annotations

import html
from pathlib import Path
from typing import List, Sequence

COLORS = ("#2563eb", "#ea580c", "#16a34a", "#9333ea", "#0891b2", "#db2777")
DEATH_COLORS = {
    "siena": "#64748b",
    "kermenis": "#dc2626",
    "rinkosana": "#f59e0b",
}


def _write_svg(path: Path, content: str, width: int, height: int) -> None:
    path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="{}" height="{}" '
        'viewBox="0 0 {} {}">{}</svg>'.format(width, height, width, height, content),
        encoding="utf-8",
    )


def _text(x: float, y: float, value: str, size: int = 13, color: str = "#1f2937") -> str:
    return '<text x="{:.1f}" y="{:.1f}" font-size="{}" fill="{}">{}</text>'.format(
        x, y, size, color, html.escape(str(value))
    )


def _learning_chart(experiments: Sequence[dict], path: Path) -> None:
    width, height = 1120, 500
    left, top, right, bottom = 65, 30, 25, 65
    plot_width, plot_height = width - left - right, height - top - bottom
    max_games = max(len(item["scores"]) for item in experiments)
    max_score = max(5, max(max(item["scores"], default=0) for item in experiments))
    max_score = max(10, int(max_score / 5 + 1) * 5)
    parts = ['<rect width="100%" height="100%" fill="white"/>']
    for tick in range(0, max_score + 1, max(1, max_score // 5)):
        y = top + plot_height * (1 - tick / max_score)
        parts.append('<path d="M{} {:.1f}H{}" stroke="#e5e7eb"/>'.format(left, y, width - right))
        parts.append(_text(20, y + 4, tick, 11, "#64748b"))
    parts.append(_text(left, 18, "Āboli spēlē (slīdošais vidējais, logs 50)", 13))
    parts.append(_text(left + plot_width / 2 - 30, height - 14, "Treniņa spēle", 12))

    for index, experiment in enumerate(experiments):
        scores = experiment["scores"]
        window = min(50, max(1, len(scores)))
        means: List[float] = []
        rolling = 0.0
        for position, score in enumerate(scores):
            rolling += score
            if position >= window:
                rolling -= scores[position - window]
            means.append(rolling / min(position + 1, window))
        stride = max(1, len(means) // 500)
        points = []
        for position in range(0, len(means), stride):
            x = left + plot_width * position / max(1, max_games - 1)
            y = top + plot_height * (1 - means[position] / max_score)
            points.append("{:.1f},{:.1f}".format(x, y))
        if means and (len(means) - 1) % stride:
            x = left + plot_width * (len(means) - 1) / max(1, max_games - 1)
            y = top + plot_height * (1 - means[-1] / max_score)
            points.append("{:.1f},{:.1f}".format(x, y))
        color = COLORS[index % len(COLORS)]
        parts.append(
            '<polyline fill="none" stroke="{}" stroke-width="2" points="{}"/>'.format(
                color, " ".join(points)
            )
        )
        legend_x = left + (index % 3) * 330
        legend_y = height - 40 + (index // 3) * 18
        parts.append('<path d="M{} {}h24" stroke="{}" stroke-width="3"/>'.format(
            legend_x, legend_y - 4, color
        ))
        parts.append(_text(legend_x + 30, legend_y, experiment["id"] + " " + experiment["name"], 11))
    parts.append('<path d="M{} {}V{}H{}" fill="none" stroke="#475569"/>'.format(
        left, top, height - bottom, width - right
    ))
    _write_svg(path, "".join(parts), width, height)


def _draw_board(parts: List[str], view: dict, origin_x: int, origin_y: int, cell_size: int) -> None:
    width, height = view["width"], view["height"]
    parts.append(_text(origin_x, origin_y - 10, "{} × {}".format(width, height), 12))
    parts.append('<rect x="{}" y="{}" width="{}" height="{}" fill="#f8fafc" stroke="#94a3b8"/>'.format(
        origin_x, origin_y, width * cell_size, height * cell_size
    ))
    for row, col in view["walls"]:
        parts.append('<rect x="{}" y="{}" width="{}" height="{}" fill="#334155"/>'.format(
            origin_x + col * cell_size, origin_y + row * cell_size, cell_size, cell_size
        ))
    food = view.get("food")
    if food is not None:
        row, col = food
        parts.append('<rect x="{}" y="{}" width="{}" height="{}" fill="#ef4444"/>'.format(
            origin_x + col * cell_size + 2, origin_y + row * cell_size + 2,
            cell_size - 4, cell_size - 4
        ))
    for index, (row, col) in enumerate(view["snake"]):
        color = "#14532d" if index == 0 else "#22c55e"
        parts.append('<rect x="{}" y="{}" width="{}" height="{}" fill="{}" stroke="white" stroke-width="1"/>'.format(
            origin_x + col * cell_size, origin_y + row * cell_size,
            cell_size, cell_size, color
        ))


def _snapshot_chart(snapshots: dict, path: Path) -> None:
    width, height = 1120, 370
    parts = ['<rect width="100%" height="100%" fill="white"/>']
    positions = (70, 425, 780)
    for position, generation in zip(positions, ("10", "100", "1000")):
        view = snapshots.get(generation)
        if view:
            _text(position, 26, "Pēc {} treniņa spēlēm".format(generation), 15)
            _draw_board(parts, view, position, 55, 16)
    _text(70, 350, "Redzams viena novērtēšanas raunda pēdējais stāvoklis kartē karte_1.", 12, "#475569")
    _write_svg(path, "".join(parts), width, height)


def _comparison_chart(evaluation: dict, maps: Sequence[str], path: Path) -> None:
    width, height = 1120, 500
    left, top, right, bottom = 70, 35, 25, 105
    plot_width, plot_height = width - left - right, height - top - bottom
    agents = list(evaluation)
    maximum = max(
        result[map_name]["mean_apples"]
        for result in evaluation.values()
        for map_name in maps
    )
    maximum = max(5, int(maximum / 5 + 1) * 5)
    parts = ['<rect width="100%" height="100%" fill="white"/>']
    for tick in range(0, maximum + 1, max(1, maximum // 5)):
        y = top + plot_height * (1 - tick / maximum)
        parts.append('<path d="M{} {:.1f}H{}" stroke="#e5e7eb"/>'.format(left, y, width - right))
        parts.append(_text(20, y + 4, tick, 11, "#64748b"))
    group_width = plot_width / max(1, len(maps))
    bar_width = min(24, group_width / (len(agents) + 1))
    for map_index, map_name in enumerate(maps):
        center = left + group_width * (map_index + 0.5)
        parts.append(_text(center - 36, top + plot_height + 22, map_name, 11))
        for agent_index, agent in enumerate(agents):
            value = evaluation[agent][map_name]["mean_apples"]
            x = center - (len(agents) * bar_width) / 2 + agent_index * bar_width
            bar_height = value / maximum * plot_height
            y = top + plot_height - bar_height
            parts.append('<rect x="{:.1f}" y="{:.1f}" width="{:.1f}" height="{:.1f}" fill="{}"/>'.format(
                x, y, bar_width - 2, bar_height, COLORS[agent_index % len(COLORS)]
            ))
    for index, agent in enumerate(agents):
        x = left + index * 330
        y = height - 35
        parts.append('<rect x="{}" y="{}" width="12" height="12" fill="{}"/>'.format(
            x, y - 10, COLORS[index % len(COLORS)]
        ))
        parts.append(_text(x + 18, y, agent, 11))
    _write_svg(path, "".join(parts), width, height)


def _death_chart(evaluation: dict, maps: Sequence[str], path: Path) -> None:
    width, height = 1120, 530
    left, top, right, bottom = 85, 30, 25, 100
    plot_width, plot_height = width - left - right, height - top - bottom
    agents = list(evaluation)
    group_width = plot_width / max(1, len(maps))
    parts = ['<rect width="100%" height="100%" fill="white"/>']
    parts.append(_text(left, 18, "Nāves iemesli (% no 20 spēlēm)", 13))
    for map_index, map_name in enumerate(maps):
        group_center = left + group_width * (map_index + 0.5)
        parts.append(_text(group_center - 28, top + plot_height + 20, map_name, 11))
        for agent_index, agent in enumerate(agents):
            x = group_center - len(agents) * 22 + agent_index * 22
            baseline = top + plot_height
            total_height = 0.0
            for reason in ("siena", "kermenis", "rinkosana"):
                total = evaluation[agent][map_name]["reasons"].get(reason, 0)
                segment_height = total / 20 * plot_height
                y = baseline - total_height - segment_height
                if total:
                    parts.append('<rect x="{:.1f}" y="{:.1f}" width="18" height="{:.1f}" fill="{}"/>'.format(
                        x, y, segment_height, DEATH_COLORS[reason]
                    ))
                total_height += segment_height
            parts.append(_text(x - 2, top + plot_height + 38, "ABC"[agent_index], 10, COLORS[agent_index]))
    legend = (("siena", "Siena / mala"), ("kermenis", "Ķermenis"), ("rinkosana", "Riņķošana / bads"))
    for index, (reason, label) in enumerate(legend):
        x = left + index * 220
        y = height - 28
        parts.append('<rect x="{}" y="{}" width="12" height="12" fill="{}"/>'.format(
            x, y - 10, DEATH_COLORS[reason]
        ))
        parts.append(_text(x + 18, y, label, 11))
    for index, agent in enumerate(agents):
        parts.append(_text(width - 285, height - 28 + index * 15, "{}: {}".format("ABC"[index], agent), 10))
    _write_svg(path, "".join(parts), width, height)


def _heatmap_chart(evaluation: dict, layouts: dict, path: Path) -> None:
    width, height = 1120, 610
    parts = ['<rect width="100%" height="100%" fill="white"/>']
    best_agent = next(
        agent for agent in evaluation if agent.startswith("Labākais Q")
    )
    names = list(layouts)
    cell_size = 12
    panel_width, panel_height = 350, 270
    for index, map_name in enumerate(names):
        column, row = index % 3, index // 3
        origin_x = 35 + column * panel_width
        origin_y = 35 + row * panel_height
        layout = layouts[map_name]
        heat = evaluation[best_agent][map_name]["heat"]
        max_deaths = max(heat.values(), default=1)
        _text(origin_x, origin_y, "{} — nāves vietas".format(map_name), 14)
        for r in range(layout["height"]):
            for c in range(layout["width"]):
                if [r, c] in layout["walls"]:
                    color = "#334155"
                else:
                    amount = heat.get("{},{}".format(r, c), 0)
                    shade = int(255 - 175 * amount / max_deaths) if amount else 248
                    color = "#ff{:02x}{:02x}".format(shade, shade)
                parts.append('<rect x="{}" y="{}" width="{}" height="{}" fill="{}" stroke="#cbd5e1" stroke-width="0.5"/>'.format(
                    origin_x + c * cell_size,
                    origin_y + 18 + r * cell_size,
                    cell_size,
                    cell_size,
                    color,
                ))
    _write_svg(path, "".join(parts), width, height)


def _evaluation_table(evaluation: dict, maps: Sequence[str]) -> str:
    summary = "<table><thead><tr><th>Aģents</th>" + "".join(
        "<th>{}</th>".format(html.escape(name)) for name in maps
    ) + "</tr></thead><tbody>"
    for name, results in evaluation.items():
        summary += "<tr><th>{}</th>{}</tr>".format(
            html.escape(name),
            "".join(
                "<td>{:.2f}</td>".format(results[map_name]["mean_apples"])
                for map_name in maps
            ),
        )
    summary += "</tbody></table>"
    return summary


def generate_report(data: dict, report_dir: Path) -> Path:
    report_dir = Path(report_dir)
    images = report_dir / "images"
    images.mkdir(parents=True, exist_ok=True)
    experiments = data["experiments"]
    evaluation = data["evaluation"]
    maps = list(data["map_layouts"])

    _learning_chart(experiments, images / "01_learning.svg")
    _snapshot_chart(data["snapshots"], images / "02_snapshots.svg")
    _comparison_chart(evaluation, maps, images / "03_comparison.svg")
    _death_chart(evaluation, maps, images / "04_deaths.svg")
    _heatmap_chart(evaluation, data["map_layouts"], images / "05_heatmap.svg")

    experiment_rows = []
    for experiment in experiments:
        curve = experiment["scores"]
        window = min(100, max(1, len(curve)))
        recent_mean = sum(curve[-window:]) / window
        experiment_rows.append(
            "<tr><th>{}</th><td>{}</td><td>{}</td><td>{}</td><td>{:.2f}</td><td>{:.2f}</td><td>{:.2f}</td></tr>".format(
                html.escape(experiment["id"]),
                html.escape(experiment["name"]),
                html.escape(", ".join(experiment["config"]["maps"])),
                experiment.get("games", data["games_per_experiment"]),
                experiment["best_validation"],
                recent_mean,
                data["selection_scores"][experiment["id"]],
            )
        )

    evaluation_table = _evaluation_table(evaluation, maps)
    html_content = """<!doctype html>
<html lang="lv">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Q-learning čūskas eksperimentu atskaite</title>
<style>
body{{font:16px/1.55 system-ui,sans-serif;max-width:1180px;margin:2rem auto;padding:0 1rem;color:#172033}}
h1,h2{{line-height:1.2}} figure{{margin:1rem 0 2.5rem}} img{{max-width:100%;height:auto;border:1px solid #d5dce5}}
figcaption{{margin-top:.6rem}} table{{border-collapse:collapse;width:100%;margin:1rem 0 2rem}}
td,th{{border:1px solid #d5dce5;padding:.45rem;text-align:right}}th:first-child,td:first-child{{text-align:left}}
thead{{background:#eef2f7}} .note{{background:#f1f5f9;padding:1rem;border-left:4px solid #2563eb}}
</style>
</head>
<body>
<h1>Čūska, kas mācās — Q-learning eksperimenti</h1>
<p>Treniņa spēļu skaits katram eksperimentam redzams tabulā. Treniņa vides sēklas sākas no {train_seed}; Q vērtību atjaunošanai izmantotas tikai treniņa sēklas, nevis turnīra sēklas 42–61.</p>
<div class="note"><strong>Galvenais rezultāts.</strong> Turnīram izvēlēts {best}: vidēji {selected_score:.2f} āboli, vienādi sverot karte_1–karte_3 un izmantojot turnīra sēklas 42–61.</div>
<h2>Eksperimentu rezultāti</h2>
<table><thead><tr><th>ID</th><th>Izmaiņa</th><th>Treniņa kartes</th><th>Spēles</th><th>Labākā validācija</th><th>Pēdējo 100 spēļu vid.</th><th>Turnīra vidējais (karte_1–karte_3)</th></tr></thead><tbody>{experiment_rows}</tbody></table>
<h2>Gala salīdzinājums (vidējie apēstie āboli)</h2>
{evaluation_table}
<h2>1. Mācīšanās līkne</h2>
<p>Slīdošais vidējais mazina atsevišķu nejaušu spēļu svārstības; līknes ļauj salīdzināt, kā katrs atsevišķais uzlabojums mainīja progresu (skat. <a href="#fig1">1. attēlu</a>).</p>
<figure id="fig1"><img src="images/01_learning.svg" alt="Mācīšanās līkne katram eksperimentam"><figcaption><strong>1. attēls.</strong> Āboli spēlē un 50 spēļu slīdošais vidējais katram Q-learning eksperimentam.</figcaption></figure>
<h2>2. Čūska pēc 10, 100 un 1000 spēlēm</h2>
<p>Katrs panelis rāda izvēlētās tabulas stāvokli pēc norādītā treniņa apjoma, novērtējot to atsevišķā raundā kartē karte_1 (skat. <a href="#fig2">2. attēlu</a>).</p>
<figure id="fig2"><img src="images/02_snapshots.svg" alt="Čūskas stāvoklis pēc 10, 100 un 1000 spēlēm"><figcaption><strong>2. attēls.</strong> Čūska, sienas un ābols pēc dažādiem apmācības kontrolpunktiem.</figcaption></figure>
<h2>3. Nejaušais, bāzes un labākais aģents</h2>
<p>Vidējie rezultāti parādīti visās piecās kopīgajās kartēs un arī paša veidotajā kartē, kurā modelis netika trenēts (skat. <a href="#fig3">3. attēlu</a>).</p>
<figure id="fig3"><img src="images/03_comparison.svg" alt="Aģentu vidējie rezultāti dažādās kartēs"><figcaption><strong>3. attēls.</strong> Atskaites punkta, `basic_features` bāzes Q tabulas un turnīra kartēs izvēlētā modeļa vidējais ābolu skaits.</figcaption></figure>
<h2>4. Nāves iemesli</h2>
<p>Diagramma nošķir sadursmi ar sienu vai kartes malu, sadursmi ar ķermeni un riņķošanu/bada nāvi; katras kartes rezultāti ir sadalīti pa trim aģentiem (skat. <a href="#fig4">4. attēlu</a>).</p>
<figure id="fig4"><img src="images/04_deaths.svg" alt="Nāves iemesli katrai kartei un aģentam"><figcaption><strong>4. attēls.</strong> Nāves iemesli kā daļa no 20 novērtēšanas spēlēm katrā kartē.</figcaption></figure>
<h2>5. Nāves vietu siltumkarte</h2>
<p>Siltākas šūnas norāda biežākās labākā Q aģenta nāves vietas; sienas ir attēlotas tumši pelēkas (skat. <a href="#fig5">5. attēlu</a>).</p>
<figure id="fig5"><img src="images/05_heatmap.svg" alt="Nāves vietu siltumkarte dažādās kartēs"><figcaption><strong>5. attēls.</strong> Nāves pozīciju biežums uz katras kartes laukuma.</figcaption></figure>
<h2>Ko rāda eksperimenti</h2>
<ul>
<li>E1 ir bāzes Q tabula ar 11 `basic_features` pazīmēm un tikai karte_1 apmācību; E2 maina tikai ε grafiku.</li>
<li>E3 pievieno ābola novietojumu attiecībā pret čūskas virzienu; E4 pievieno lokālu attālumu līdz šķērslim, neveicot ceļa meklēšanu.</li>
<li>E5 trenē tās pašas pazīmes kartēs 1–3; E6 salīdzina mazāku α un lielāku γ.</li>
<li>E7 atsevišķi pārbauda `basic_features` bāzi, trenējot to visās trīs kartēs ilgāk.</li>
<li>karte_4, karte_5 un paša veidotā karte nav izmantotas E5–E7 treniņā. Rezultāts tajās mēra pazīmju pārnesi, nevis iegaumētu maršrutu.</li>
</ul>
<p class="note">Nāves iemesli ir noteikti pēc gājiena, kas pabeidz spēli. Laika limita vai apļa pārtraukums tiek ieskaitīts riņķošanas kategorijā.</p>
</body>
</html>""".format(
        train_seed=data["training_seed_start"],
        best=html.escape(data["best_experiment"]),
        selected_score=data["selection_scores"][data["best_experiment"]],
        experiment_rows="".join(experiment_rows),
        evaluation_table=evaluation_table,
    )
    destination = report_dir / "report.html"
    destination.write_text(html_content, encoding="utf-8")
    return destination


if __name__ == "__main__":
    import json

    source = Path(__file__).resolve().parent / "report" / "results.json"
    if not source.exists():
        raise SystemExit("Vispirms palaid train.py, lai izveidotu report/results.json.")
    generate_report(json.loads(source.read_text(encoding="utf-8")), source.parent)
