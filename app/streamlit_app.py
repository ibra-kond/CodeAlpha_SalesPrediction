"""Streamlit application. Works alone: it loads the model directly, without the API."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sales_prediction.config import CHANNELS, REPORTS_DIR  # noqa: E402
from sales_prediction.data import SchemaError, read_csv  # noqa: E402
from sales_prediction.monitoring import log_prediction  # noqa: E402
from sales_prediction.optimizer import BudgetError  # noqa: E402
from sales_prediction.predict import ModelUnavailableError, Predictor  # noqa: E402

MAX_ROWS = 10_000
EXAMPLE = {"TV": 150.0, "Radio": 20.0, "Newspaper": 25.0}
COLOURS = ["#257de0", "#f47230", "#00b894"]

TEXT = {
    "en": {
        "lang": "en",
        "title": "Sales forecast and advertising budget",
        "demo": "**Educational model** trained on 160 markets. It shows **associations, not proof "
        "of cause**. Do not move a real budget on this basis alone.",
        "tabs": ["Prediction", "Batch CSV", "Model & limits"],
        "TV": "TV",
        "Radio": "Radio",
        "Newspaper": "Newspaper",
        "budget": "Budget",
        "inputs": "Current budget (thousand USD)",
        "forecast": "Expected sales",
        "unit": "thousand units",
        "money": "thousand USD",
        "range": "80% range",
        "range_help": "In the test, this range contained {cov:.0%} of the real sales.",
        "hint": "Units are assumed (the source does not state them).",
        "log": "Save this forecast",
        "logged": "Forecast saved.",
        "why": "What drives this forecast",
        "col_channel": "Channel",
        "col_value": "Budget",
        "col_ref": "Median market",
        "col_effect": "Effect on sales",
        "col_next": "Effect of 1 more (thousand USD)",
        "curves": "Forecast when one budget changes",
        "opt": "Budget allocation",
        "opt_help": "Shares a total budget between channels to get the highest forecast, within "
        "your limits and within the budgets observed in the data.",
        "total": "Total budget to allocate (thousand USD)",
        "limits_box": "Limits per channel",
        "limits_lab": "{c}: minimum and maximum",
        "now": "Current",
        "new": "Recommended",
        "gain": "Expected difference",
        "gain_ci": "95% interval: {lo:+.2f} to {hi:+.2f} {unit}",
        "clear": "The model expects more sales with this allocation, uncertainty included.",
        "unclear": "The uncertainty includes zero: no reason to change the allocation.",
        "corner": "At its limit: {c}. The search stops at your limits and at the observed budgets.",
        "ab": "**Before acting, run a geographic A/B test**: pick comparable areas, apply the new "
        "allocation to half of them at random, keep the others unchanged, and compare sales over "
        "several weeks. The observed gain is often smaller than the calculated one.",
        "batch_help": "Upload a CSV with the columns `TV`, `Radio`, `Newspaper`.",
        "template": "Download an example file",
        "upload": "CSV file",
        "too_many": "The file has more than {n} rows. Please split it.",
        "batch_ok": "{ok} row(s) forecast, {bad} row(s) with an error.",
        "errors": "Rows to correct",
        "line": "Line",
        "problem": "Problem",
        "export": "Download the results",
        "perf": "Performance on {n} markets never seen in training",
        "mae": "Average error (MAE)",
        "ape": "Median relative error",
        "cov": "Real sales inside the 80% range",
        "ci": "95% interval of the average error: {lo:.2f} to {hi:.2f} {unit}.",
        "cv": "Cross-validated comparison",
        "cv_note": "A more complex model is kept only if it wins by more than one standard "
        "deviation.",
        "figs": {
            "test_predictions": "Test forecasts with their 80% range. On the dashed line, the "
            "forecast is exact.",
            "model_comparison": "Error of each candidate. Lower is better.",
            "response_curves": "Forecast when one budget changes, the others at their median.",
            "permutation_importance": "Error increase when a channel is shuffled.",
        },
        "limits": "Limits",
        "limits_text": """
- 200 markets, one product, no date: this is not a forecast over time.
- Associations only. Markets with a large budget may differ in other ways.
- The effect of newspapers is not distinguishable from zero in these data. That does not prove
  that newspapers never work.
- The range covers fewer real values than announced, above all for small budgets.
- No price, season, competition or margin: more sales does not mean more profit.

**Before any real use**: recent local data with the same columns, enough volume, retraining,
validation on the target market, a geographic A/B test, then a pilot phase.""",
        "missing": "The model is not available. Train it with `make train`.",
    },
    "fr": {
        "lang": "fr",
        "title": "Prévision des ventes et budget publicitaire",
        "demo": "**Modèle pédagogique** entraîné sur 160 marchés. Il montre des **associations, "
        "pas des preuves de cause**. Ne déplacez pas un vrai budget sur cette seule base.",
        "tabs": ["Prédiction", "Fichier CSV", "Modèle et limites"],
        "TV": "TV",
        "Radio": "Radio",
        "Newspaper": "Presse",
        "budget": "Budget",
        "inputs": "Budget actuel (milliers USD)",
        "forecast": "Ventes attendues",
        "unit": "milliers d'unités",
        "money": "milliers USD",
        "range": "Fourchette à 80 % ",
        "range_help": "Sur le test, cette fourchette contenait {cov:.0%} des ventes réelles.",
        "hint": "Les unités sont supposées (la source ne les précise pas).",
        "log": "Enregistrer cette prévision",
        "logged": "Prévision enregistrée.",
        "why": "Ce qui explique cette prévision",
        "col_channel": "Canal",
        "col_value": "Budget",
        "col_ref": "Marché médian",
        "col_effect": "Effet sur les ventes",
        "col_next": "Effet de 1 de plus (millier USD)",
        "curves": "Prévision quand un budget change",
        "opt": "Répartition du budget",
        "opt_help": "Répartit un budget total entre les canaux pour obtenir la prévision la plus "
        "haute, dans vos limites et dans les budgets observés dans les données.",
        "total": "Budget total à répartir (milliers USD)",
        "limits_box": "Limites par canal",
        "limits_lab": "{c} : minimum et maximum",
        "now": "Actuel",
        "new": "Recommandé",
        "gain": "Différence attendue",
        "gain_ci": "Intervalle à 95 % : {lo:+.2f} à {hi:+.2f} {unit}",
        "clear": "Le modèle attend plus de ventes avec cette répartition, incertitude comprise.",
        "unclear": "L'incertitude contient zéro : aucune raison de changer la répartition.",
        "corner": "À sa limite : {c}. La recherche s'arrête à vos limites et aux budgets observés.",
        "ab": "**Avant d'agir, menez un test A/B géographique** : choisissez des zones "
        "comparables, appliquez la nouvelle répartition à la moitié d'entre elles, tirées au "
        "sort, laissez les autres inchangées et comparez les ventes sur plusieurs semaines. Le "
        "gain observé est souvent plus petit que le gain calculé.",
        "batch_help": "Importez un CSV avec les colonnes `TV`, `Radio`, `Newspaper`.",
        "template": "Télécharger un fichier d'exemple",
        "upload": "Fichier CSV",
        "too_many": "Le fichier dépasse {n} lignes. Merci de le découper.",
        "batch_ok": "{ok} ligne(s) prévue(s), {bad} ligne(s) en erreur.",
        "errors": "Lignes à corriger",
        "line": "Ligne",
        "problem": "Problème",
        "export": "Télécharger les résultats",
        "perf": "Performance sur {n} marchés jamais vus à l'entraînement",
        "mae": "Erreur moyenne (MAE)",
        "ape": "Erreur relative médiane",
        "cov": "Ventes réelles dans la fourchette à 80 %",
        "ci": "Intervalle à 95 % de l'erreur moyenne : {lo:.2f} à {hi:.2f} {unit}.",
        "cv": "Comparaison en validation croisée",
        "cv_note": "Un modèle plus complexe n'est gardé que s'il gagne de plus d'un écart-type.",
        "figs": {
            "test_predictions": "Prévisions sur le test avec leur fourchette à 80 %. Sur la "
            "ligne pointillée, la prévision est exacte.",
            "model_comparison": "Erreur de chaque candidat. Plus bas est meilleur.",
            "response_curves": "Prévision quand un budget change, les autres à leur médiane.",
            "permutation_importance": "Hausse de l'erreur quand un canal est mélangé.",
        },
        "limits": "Limites",
        "limits_text": """
- 200 marchés, un seul produit, aucune date : ce n'est pas une prévision dans le temps.
- Des associations seulement. Les marchés à gros budget peuvent différer sur d'autres points.
- L'effet de la presse ne se distingue pas de zéro dans ces données. Cela ne prouve pas que la
  presse ne fonctionne jamais.
- La fourchette couvre moins de valeurs réelles qu'annoncé, surtout pour les petits budgets.
- Ni prix, ni saison, ni concurrence, ni marge : vendre plus n'est pas toujours gagner plus.

**Avant un usage réel** : des données locales et récentes aux mêmes colonnes, un volume suffisant,
un réentraînement, une validation sur le marché visé, un test A/B géographique, puis un pilote.""",
        "missing": "Le modèle n'est pas disponible. Entraînez-le avec `make train`.",
    },
}


@st.cache_resource
def load_predictor() -> Predictor:
    return Predictor.load()


@st.cache_data
def load_metrics() -> dict:
    return json.loads((REPORTS_DIR / "metrics.json").read_text(encoding="utf-8"))


def channel_scale(t: dict) -> alt.Scale:
    return alt.Scale(domain=[t[c] for c in CHANNELS], range=COLOURS)


def forecast_section(t: dict, predictor: Predictor) -> dict[str, float]:
    left, right = st.columns(2)
    with left:
        st.subheader(t["inputs"])
        record = {
            c: st.number_input(t[c], 0.0, 100_000.0, EXAMPLE[c], step=5.0, key=f"budget_{c}")
            for c in CHANNELS
        }
    result = predictor.predict_one(record, t["lang"])
    with right:
        st.metric(t["forecast"], f"{result.estimate:.1f} {t['unit']}", help=t["hint"])
        st.markdown(
            f"**{t['range']}: {result.lower:.1f} – {result.upper:.1f} {t['unit']}**",
            help=t["range_help"].format(cov=predictor.metadata["test_metrics"]["coverage"]),
        )
        st.caption(t["hint"])
        for text in result.warnings:
            st.warning(text)
        if st.button(t["log"], key="save"):
            log_prediction(record, result)
            st.toast(t["logged"])
    return record


def explanation_section(t: dict, predictor: Predictor, record: dict) -> None:
    left, right = st.columns(2)
    with left:
        st.subheader(t["why"])
        rows = [
            {
                t["col_channel"]: t[f.channel],
                t["col_value"]: round(f.value, 1),
                t["col_ref"]: round(f.reference, 1),
                t["col_effect"]: round(f.effect, 2),
                t["col_next"]: round(f.next_unit, 3),
            }
            for f in predictor.explain(record)
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    with right:
        st.subheader(t["curves"])
        curves = predictor.response_curves(record)
        curves["channel"] = curves["channel"].map(t.get)
        chart = (
            alt.Chart(curves)
            .mark_line(strokeWidth=2)
            .encode(
                x=alt.X("budget:Q", title=f"{t['budget']} ({t['money']})"),
                y=alt.Y("sales:Q", title=f"{t['forecast']} ({t['unit']})"),
                color=alt.Color("channel:N", title=None, scale=channel_scale(t)),
                tooltip=[
                    alt.Tooltip("channel:N"),
                    alt.Tooltip("budget:Q", format=".1f"),
                    alt.Tooltip("sales:Q", format=".2f"),
                ],
            )
        )
        st.altair_chart(chart, width="stretch")


def optimiser_section(t: dict, predictor: Predictor, record: dict) -> None:
    st.header(t["opt"])
    st.markdown(t["opt_help"])
    left, right = st.columns(2)
    with left:
        same = st.session_state.get("total_source") == record
        if not same:  # follow the current budget until the user picks another total
            st.session_state["total"] = float(round(sum(record.values()), 1))
            st.session_state["total_source"] = dict(record)
        total = st.number_input(t["total"], 0.0, 300_000.0, step=5.0, key="total")
        with st.expander(t["limits_box"]):
            limits = {}
            for channel, (low, high) in predictor.ranges.items():
                label = t["limits_lab"].format(c=t[channel])
                limits[channel] = st.slider(
                    label, low, high, (low, high), step=0.1, key=f"limits_{channel}"
                )
    try:
        plan = predictor.optimise_budget(record, total, limits, t["lang"])
    except BudgetError as exc:
        right.error(str(exc))
        return
    with left:
        rows = [
            {"channel": t[c], "plan": name, "budget": values[c]}
            for name, values in ((t["now"], plan.current), (t["new"], plan.recommended))
            for c in CHANNELS
        ]
        chart = (
            alt.Chart(pd.DataFrame(rows))
            .mark_bar(cornerRadiusEnd=4)
            .encode(
                y=alt.Y("channel:N", title=None, sort=[t[c] for c in CHANNELS]),
                yOffset=alt.YOffset("plan:N", sort=[t["now"], t["new"]]),
                x=alt.X("budget:Q", title=t["money"]),
                color=alt.Color(
                    "plan:N",
                    title=None,
                    scale=alt.Scale(domain=[t["now"], t["new"]], range=["#9c9c9c", "#257de0"]),
                    legend=alt.Legend(orient="top"),
                ),
                tooltip=["channel:N", "plan:N", alt.Tooltip("budget:Q", format=".1f")],
            )
            .properties(height=220)
        )
        st.altair_chart(chart, width="stretch")
    with right:
        st.metric(t["gain"], f"{plan.gain:+.2f} {t['unit']}")
        st.caption(t["gain_ci"].format(lo=plan.gain_low, hi=plan.gain_high, unit=t["unit"]))
        table = pd.DataFrame(
            {
                t["col_channel"]: [t[c] for c in CHANNELS] + [t["forecast"], t["range"].strip()],
                t["now"]: [f"{plan.current[c]:.1f}" for c in CHANNELS]
                + [f"{plan.current_forecast.estimate:.1f}", _range(plan.current_forecast)],
                t["new"]: [f"{plan.recommended[c]:.1f}" for c in CHANNELS]
                + [f"{plan.recommended_forecast.estimate:.1f}", _range(plan.recommended_forecast)],
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")
        if plan.clear_gain:
            st.success(t["clear"])
        else:
            st.info(t["unclear"])
        stuck = [
            t[c] for c in CHANNELS if min(abs(plan.recommended[c] - v) for v in limits[c]) < 0.05
        ]
        if stuck:
            st.info(t["corner"].format(c=", ".join(stuck)))
        for text in plan.recommended_forecast.warnings:
            st.warning(text)
    st.warning(t["ab"])


def _range(forecast) -> str:
    return f"{forecast.lower:.1f} – {forecast.upper:.1f}"


def batch_tab(t: dict, predictor: Predictor) -> None:
    st.markdown(t["batch_help"])
    template = pd.DataFrame([EXAMPLE]).to_csv(index=False)
    st.download_button(t["template"], template, "example.csv", "text/csv")
    upload = st.file_uploader(t["upload"], type="csv", key="upload")
    if upload is None:
        return
    try:
        raw = read_csv(io.BytesIO(upload.getvalue()))
        if len(raw) > MAX_ROWS:
            st.error(t["too_many"].format(n=MAX_ROWS))
            return
        result = predictor.predict_table(raw, t["lang"])
    except SchemaError as exc:
        st.error(str(exc))
        return
    failed = result["error"] != ""
    st.success(t["batch_ok"].format(ok=int((~failed).sum()), bad=int(failed.sum())))
    st.dataframe(result, hide_index=True, width="stretch")
    if failed.any():
        st.subheader(t["errors"])
        errors = pd.DataFrame(
            {t["line"]: result.index[failed] + 2, t["problem"]: result.loc[failed, "error"]}
        )
        st.dataframe(errors, hide_index=True, width="stretch")
    st.download_button(t["export"], result.to_csv(index=False), "forecasts.csv", "text/csv")


def model_tab(t: dict, predictor: Predictor) -> None:
    metrics = load_metrics()
    test, name = metrics["test"], metrics["selected_model"]
    scores = test["models"][name]
    st.subheader(t["perf"].format(n=test["rows"]))
    a, b, c = st.columns(3)
    a.metric(f"{t['mae']}, {t['unit']}", f"{scores['mae']:.2f}")
    b.metric(t["ape"], f"{scores['median_ape']:.1%}")
    c.metric(t["cov"], f"{test['coverage']:.0%}")
    low, high = test["ci95"]["mae"]
    st.caption(t["ci"].format(lo=low, hi=high, unit=t["unit"]))
    st.subheader(t["cv"])
    st.markdown(t["cv_note"])
    table = pd.DataFrame(metrics["cv"]).T[["mae_mean", "mae_std"]].astype(float)
    st.dataframe(table.sort_values("mae_mean").round(3), width="stretch")
    columns = st.columns(2)
    for i, (figure, caption) in enumerate(t["figs"].items()):
        columns[i % 2].image(REPORTS_DIR / "figures" / f"{figure}.png", caption=caption)
    st.subheader(t["limits"])
    st.markdown(t["limits_text"])
    st.caption(f"{name} · {predictor.version}")


def main() -> None:
    st.set_page_config(page_title="Sales prediction", page_icon="📈", layout="wide")
    choice = st.sidebar.radio("Language / Langue", ["English", "Français"], key="language")
    t = TEXT["en" if choice == "English" else "fr"]
    st.title(t["title"])
    st.info(t["demo"])
    try:
        predictor = load_predictor()
    except ModelUnavailableError:
        st.error(t["missing"])
        return
    first, second, third = st.tabs(t["tabs"], key="tabs", on_change="rerun")
    with first:
        record = forecast_section(t, predictor)
        explanation_section(t, predictor, record)
        optimiser_section(t, predictor, record)
    with second:
        batch_tab(t, predictor)
    with third:
        model_tab(t, predictor)


main()
