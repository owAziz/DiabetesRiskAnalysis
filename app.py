"""Diabetes risk interface (Streamlit).

Run from the project root:
  streamlit run app.py
"""
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
LOGO = ROOT / "assets" / "tuwaiq_club_logo.svg"
THIN_TABLE = ROOT / "data" / "processed" / "brfss2024_thin.parquet"

sys.path.insert(0, str(ROOT / "src"))
from diabetes_risk.describe import (  # noqa: E402
    AGE_BANDS, AGE_LABELS, BMI_BANDS, BMI_LABELS, CLASS_ORDER, build_clean_table, weighted_distribution,
)
from diabetes_risk.serve import load_model, predict_scores  # noqa: E402

# Option values are what the model was trained on (src/diabetes_risk/clean.py).
# Labels for each language live in TEXT below.
SMOKER_VALUES = ["never", "former", "current_some_days", "current_every_day"]
SMOKELESS_VALUES = ["not_at_all", "some_days", "every_day"]
ECIG_VALUES = ["never", "former", "some_days", "every_day"]
SEX_VALUES = ["male", "female"]
# sugar_drinks is times per day. Each choice maps to a typical value inside its range.
SODA_VALUES = [0.0, 2 / 30, 2 / 7, 5 / 7, 1.0, 2.0]
CLASSES = ["no_diabetes", "prediabetes", "diabetes"]
# Almost all training BMIs fall inside this range; outside it the model would only be guessing.
BMI_RANGE = (12, 70)

# Mean random-forest score per class over the 8,000 validation rows. The model is trained
# with balanced class weights, so these are much higher than the real shares in the sample
# (14.1% diabetes, 2.4% prediabetes). A score is only meaningful next to this average.
MODEL_AVERAGE = {"no_diabetes": 0.454, "prediabetes": 0.239, "diabetes": 0.306}

TEXT = {
    "en": {
        "title": "Diabetes risk estimator",
        "lede": "Answer ten questions about your body and habits. A model trained on 40,000 CDC "
                "survey interviews estimates which diabetes status you are most likely to report.",
        "dark": "Dark mode",
        "age": "Age", "age_help": "Use 80 for 80 or older",
        "sex": "Sex", "male": "Male", "female": "Female",
        "height": "Height (cm)", "weight": "Weight (kg)",
        "exercise": "Exercise in the past 30 days", "exercise_help": "Any exercise outside your regular job",
        "yes": "Yes", "no": "No",
        "soda": "Sugary soda", "soda_help": "Regular soda, not diet",
        "soda_opts": ["Never", "Less than once a week", "1 to 3 times a week", "4 to 6 times a week",
                      "Once a day", "More than once a day"],
        "smoker": "Cigarette smoking",
        "smoker_opts": ["Never smoked", "Former smoker", "Smokes some days", "Smokes every day"],
        "ecig": "E-cigarettes or vaping",
        "ecig_opts": ["Never used", "Used in the past", "Some days", "Every day"],
        "smokeless": "Chewing tobacco, snuff, or snus",
        "smokeless_opts": ["Not at all", "Some days", "Every day"],
        "drinking": "Heavy drinking",
        "drinking_help": "More than 14 drinks a week for men, more than 7 for women",
        "submit": "Estimate",
        "estimate": "Estimate", "placeholder": "Fill in the questions and press Estimate.",
        "most_likely": "Most likely",
        "classes": {"no_diabetes": "No diabetes", "prediabetes": "Prediabetes", "diabetes": "Diabetes"},
        "average": "Survey average {}",
        "group_body": "Body", "group_habits": "Habits",
        "typical": "Average person in the survey",
        "typical_note": "Fill in the questions and press Estimate to compare yourself with this average.",
        "loading": "Estimating...",
        "bmi": "Your BMI: {}",
        "bmi_out": "Your height and weight give a BMI of {}. That is outside the range the model learned "
                   "from (12 to 70), so check the numbers and try again.",
        "fineprint": "This is not a diagnosis. The percentages are model scores, not your real chance. "
                     "Compare each one with the survey average: the average person in the survey scores "
                     "{} for diabetes.",
        "survey": "What the survey shows",
        "tabs": ["Age", "BMI", "Diabetes type"],
        "age_caption": "People who report diabetes are older. Their mean age is 60.5, against 47.1 for "
                       "people without it.",
        "bmi_caption": "Higher BMI goes with diabetes. 52.5% of the diabetes group has a BMI of 30 or more, "
                       "against 29.8% without it.",
        "type_caption": "Among people with diabetes who were asked the type question, 84% report type 2.",
        "type_labels": {1: "Type 1", 2: "Type 2", 7: "Don't know", 9: "Refused"},
        "type_axis": "Weighted percent",
        "share_axis": "Share of the group (weighted %)",
        "age_axis": "Age band (years)", "bmi_axis": "BMI group (kg/m²)",
        "bmi_under": "under 18.5",
        "built": "How the model was built",
        "steps": [
            ("Data.", "The CDC phone survey of 457,670 U.S. adults in 2024. We kept 40,000 people who "
                      "answered the soda question."),
            ("Cleaning.", "Survey codes for \"don't know\" and \"refused\" became missing values. "
                          "Pregnancy-only diabetes was left out."),
            ("Split.", "60% to train, 20% to compare models, 20% kept aside for one final test."),
            ("Model.", "Logistic regression and a random forest were compared with a model that always "
                       "guesses \"no diabetes\"."),
        ],
        "table_head": ["Model", "Macro F1", "Finds diabetes", "Accuracy"],
        "models": {"random_forest": "Random forest", "logistic_regression": "Logistic regression",
                   "majority_class": "Always \"no diabetes\""},
        "table_note": "Always guessing \"no diabetes\" is right 84% of the time and still finds no one with "
                      "diabetes. That is why the models are ranked by macro F1, which weighs the three groups "
                      "equally. The random forest, highlighted, is the model this page uses.",
        "source": 'Data: <a href="https://www.cdc.gov/brfss/annual_data/annual_2024.html">CDC Behavioral '
                  "Risk Factor Surveillance System, 2024</a>. Diabetes risk analysis, Tuwaiq Club, "
                  "King Saud University.",
    },
    "ar": {
        "title": "مقدّر خطر السكري",
        "lede": "أجب عن عشرة أسئلة عن جسمك وعاداتك. نموذج تدرّب على 40,000 مقابلة من مسح CDC "
                "يقدّر أي حالة سكري يُرجَّح أن تذكرها.",
        "dark": "الوضع الداكن",
        "age": "العمر", "age_help": "اكتب 80 إذا كان عمرك 80 أو أكثر",
        "sex": "الجنس", "male": "ذكر", "female": "أنثى",
        "height": "الطول (سم)", "weight": "الوزن (كجم)",
        "exercise": "رياضة خلال آخر 30 يومًا", "exercise_help": "أي رياضة خارج عملك المعتاد",
        "yes": "نعم", "no": "لا",
        "soda": "المشروبات الغازية المحلّاة", "soda_help": "العادية، وليست الدايت",
        "soda_opts": ["أبدًا", "أقل من مرة في الأسبوع", "1 إلى 3 مرات في الأسبوع", "4 إلى 6 مرات في الأسبوع",
                      "مرة في اليوم", "أكثر من مرة في اليوم"],
        "smoker": "تدخين السجائر",
        "smoker_opts": ["لم أدخن أبدًا", "مدخن سابق", "أدخن بعض الأيام", "أدخن يوميًا"],
        "ecig": "السجائر الإلكترونية",
        "ecig_opts": ["لم أستخدمها أبدًا", "استخدمتها سابقًا", "بعض الأيام", "يوميًا"],
        "smokeless": "التبغ غير المدخَّن (مضغ أو سعوط)",
        "smokeless_opts": ["لا أستخدمه", "بعض الأيام", "يوميًا"],
        "drinking": "شرب الكحول بكثرة",
        "drinking_help": "أكثر من 14 مشروبًا في الأسبوع للرجال، وأكثر من 7 للنساء",
        "submit": "احسب",
        "estimate": "النتيجة", "placeholder": "أجب عن الأسئلة واضغط احسب.",
        "most_likely": "الأرجح",
        "classes": {"no_diabetes": "لا سكري", "prediabetes": "ما قبل السكري", "diabetes": "سكري"},
        "average": "متوسط المسح {}",
        "group_body": "الجسم", "group_habits": "العادات",
        "typical": "الشخص العادي في المسح",
        "typical_note": "أجب عن الأسئلة واضغط احسب لتقارن نفسك بهذا المتوسط.",
        "loading": "جارٍ الحساب...",
        "bmi": "مؤشر كتلة جسمك: {}",
        "bmi_out": "طولك ووزنك يعطيان مؤشر كتلة جسم {}، وهذا خارج النطاق الذي تعلّم منه النموذج "
                   "(من 12 إلى 70). راجع الأرقام وحاول مرة أخرى.",
        "fineprint": "هذا ليس تشخيصًا. النسب درجات من النموذج وليست احتمالك الحقيقي. قارن كل نسبة "
                     "بمتوسط المسح: الشخص العادي في المسح يحصل على {} للسكري.",
        "survey": "ماذا يُظهر المسح",
        "tabs": ["العمر", "مؤشر كتلة الجسم", "نوع السكري"],
        "age_caption": "من يذكرون السكري أكبر سنًا. متوسط أعمارهم 60.5 سنة، مقابل 47.1 لمن ليس لديهم سكري.",
        "bmi_caption": "ارتفاع مؤشر كتلة الجسم يرتبط بالسكري. 52.5% من فئة السكري مؤشرهم 30 أو أكثر، "
                       "مقابل 29.8% لمن ليس لديهم سكري.",
        "type_caption": "من بين المصابين بالسكري الذين سُئلوا عن نوعه، 84% ذكروا النوع الثاني.",
        "type_labels": {1: "النوع الأول", 2: "النوع الثاني", 7: "لا أعرف", 9: "رفض"},
        "type_axis": "النسبة الموزونة",
        "share_axis": "النسبة داخل الفئة (موزونة %)",
        "age_axis": "الفئة العمرية (سنة)", "bmi_axis": "فئة مؤشر كتلة الجسم (كجم/م²)",
        "bmi_under": "أقل من 18.5",
        "built": "كيف بُني النموذج",
        "steps": [
            ("البيانات.", "مسح هاتفي من CDC شمل 457,670 بالغًا أمريكيًا في 2024. أخذنا منه 40,000 شخص "
                          "أجابوا عن سؤال المشروبات الغازية."),
            ("التنظيف.", "إجابات «لا أعرف» و«رفض» صارت قيمًا ناقصة، واستُبعد سكري الحمل."),
            ("التقسيم.", "60% للتدريب، و20% لمقارنة النماذج، و20% محفوظة لاختبار نهائي واحد."),
            ("النموذج.", "قارنّا الانحدار اللوجستي والغابة العشوائية بنموذج يخمّن «لا سكري» دائمًا."),
        ],
        "table_head": ["النموذج", "Macro F1", "يكتشف السكري", "الدقة"],
        "models": {"random_forest": "الغابة العشوائية", "logistic_regression": "الانحدار اللوجستي",
                   "majority_class": "يخمّن «لا سكري» دائمًا"},
        "table_note": "تخمين «لا سكري» دائمًا يصيب في 84% من الحالات، لكنه لا يكتشف أي مصاب بالسكري. "
                      "لذلك رتّبنا النماذج بمقياس Macro F1 الذي يعطي الفئات الثلاث الوزن نفسه. "
                      "الغابة العشوائية، المميّزة باللون، هي النموذج المستخدم في هذه الصفحة.",
        "source": 'البيانات: <a href="https://www.cdc.gov/brfss/annual_data/annual_2024.html">نظام مراقبة '
                  "عوامل الخطر السلوكية من CDC، 2024</a>. مشروع تحليل خطر السكري، نادي طويق، جامعة الملك سعود.",
    },
}

PALETTE = {
    "light": {"bg": "#FAFAF9", "surface": "#F0F0EE", "text": "#1C1C1A", "body": "#3A3A36",
              "muted": "#6B6B66", "faint": "#8A8A84", "line": "#E2E2DF", "bar": "#C9C9C4",
              "accent": "#4F29B7", "on_accent": "#FFFFFF",
              "classes": {"no_diabetes": "#8A8A84", "prediabetes": "#C47F1F", "diabetes": "#4F29B7"}},
    "dark": {"bg": "#141413", "surface": "#1F1F1D", "text": "#ECECE8", "body": "#CFCFC9",
             "muted": "#A3A39C", "faint": "#85857F", "line": "#2F2F2C", "bar": "#4A4A46",
             "accent": "#9C86F0", "on_accent": "#140C33",
             "classes": {"no_diabetes": "#A3A39C", "prediabetes": "#E3A64B", "diabetes": "#9C86F0"}},
}


@st.cache_resource
def cached_model():
    return load_model()


def predict(inputs):
    """Score one answer set with the saved random forest (models/random_forest.joblib)."""
    return predict_scores(inputs, cached_model())


@st.cache_data
def band_shares():
    """Weighted share of each age band and BMI group within each class, as in notebooks/02_relationships."""
    df = build_clean_table(pd.read_parquet(THIN_TABLE))
    df["age_band"] = pd.cut(df["age"], AGE_BANDS, labels=AGE_LABELS, right=False)
    df["bmi_band"] = pd.cut(df["bmi"], BMI_BANDS, labels=BMI_LABELS, right=False)
    out = {}
    for band in ["age_band", "bmi_band"]:
        rows = []
        for cls in CLASS_ORDER:
            g = df[df["target"] == cls]
            share = 100 * weighted_distribution(g[band], g["survey_weight"])
            rows += [{"band": str(k), "cls": cls, "share": round(v, 1)} for k, v in share.items()]
        out[band] = pd.DataFrame(rows)
    return out


def band_chart(data, order, x_title, t, c):
    data = data.assign(name=data["cls"].map(t["classes"]))
    names = [t["classes"][k] for k in CLASS_ORDER]
    color = alt.Color("name:N", scale=alt.Scale(domain=names, range=[c["classes"][k] for k in CLASS_ORDER]),
                      legend=None)
    x = alt.X("band:N", sort=order, title=x_title, axis=alt.Axis(labelAngle=0))
    y = alt.Y("share:Q", title=t["share_axis"])
    base = alt.Chart(data).encode(x=x, y=y, color=color)
    lines = base.mark_line(strokeWidth=2.2) + base.mark_point(filled=True, size=45, opacity=1).encode(
        tooltip=[alt.Tooltip("name:N", title=""), alt.Tooltip("band:N", title=x_title),
                 alt.Tooltip("share:Q", title=t["share_axis"], format=".1f")]
    )
    # End labels, nudged apart so close lines never overlap (same rule as the notebook).
    last = data[data["band"] == order[-1]].sort_values("share").copy()
    gap = (data["share"].max() - data["share"].min()) * 0.07
    placed = []
    for share in last["share"]:
        placed.append(max(share, placed[-1] + gap) if placed else share)
    last["label_y"] = placed
    ends = alt.Chart(last).mark_text(align="left", dx=8, fontSize=12, fontWeight=500).encode(
        x=x, y=alt.Y("label_y:Q"), text="name:N", color=color
    )
    return (
        (lines + ends)
        .properties(height=300, width=620)
        .configure(background="transparent", padding={"left": 5, "right": 110, "top": 10, "bottom": 5})
        .configure_axis(labelColor=c["muted"], titleColor=c["muted"], gridColor=c["line"], domainColor=c["line"],
                        tickColor=c["line"], labelFontSize=12, titleFontWeight="normal", labelLimit=220)
        .configure_view(stroke=None)
    )


if "lang" not in st.session_state:
    st.session_state["lang"] = "en"
st.set_page_config(page_title=TEXT[st.session_state["lang"]]["title"], page_icon=str(LOGO), layout="wide")
st.logo(str(LOGO), size="large")


def switch_language():
    st.session_state["lang"] = "ar" if st.session_state["lang"] == "en" else "en"


lang = st.session_state["lang"]
t = TEXT[lang]
top_space, lang_col, mode_col = st.columns([1, 0.14, 0.24], vertical_alignment="center")
lang_col.button("العربية" if lang == "en" else "English", key="lang_button", type="tertiary",
                on_click=switch_language)
dark = mode_col.toggle(t["dark"], key="dark")
c = PALETTE["dark" if dark else "light"]

rtl_css = """
[data-testid="stMainBlockContainer"] { direction: rtl; text-align: right; }
[data-testid="stMainBlockContainer"] *:not([data-testid="stIconMaterial"]):not(code) {
  font-family: "IBM Plex Sans Arabic", "Geist", sans-serif;
}
h1 { letter-spacing: 0; }
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p { text-align: start !important; }
[data-testid="stMainBlockContainer"] h1, [data-testid="stMainBlockContainer"] h2, [data-testid="stMainBlockContainer"] h3 { text-align: right !important; }
""" if lang == "ar" else ""

dark_css = f"""
.stApp, [data-testid="stHeader"] {{ background: {c['bg']}; }}
.stApp, .stApp p, .stApp li, .stApp label, .stApp h1, .stApp h2, .stApp h3,
[data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] {{ color: {c['text']}; }}
[data-testid="stSelectbox"] [role="group"], [data-testid="stNumberInputContainer"],
[data-testid="stNumberInputContainer"] > div {{
  background: {c['surface']} !important; border-color: {c['line']} !important;
}}
[data-testid="stSelectbox"] input, [data-testid="stNumberInputField"] {{
  color: {c['text']} !important; -webkit-text-fill-color: {c['text']} !important; background: transparent !important;
}}
[data-testid="stNumberInputStepUp"], [data-testid="stNumberInputStepDown"] {{
  background: {c['surface']} !important; color: {c['text']} !important;
}}
[data-testid="stSelectbox"] svg, [data-testid="stTooltipIcon"] svg {{ fill: {c['muted']}; color: {c['muted']}; }}
[role="listbox"], [role="listbox"] > div, [data-baseweb="popover"] > div {{ background: {c['surface']} !important; }}
[role="option"] {{ color: {c['text']} !important; background: {c['surface']} !important; }}
[role="option"]:hover, [role="option"][aria-selected="true"] {{ background: {c['line']} !important; }}
[data-baseweb="tab"] {{ color: {c['muted']}; }}
[data-baseweb="tab"][aria-selected="true"] {{ color: {c['accent']}; }}
[data-baseweb="tab-highlight"] {{ background: {c['accent']}; }}
[data-baseweb="tab-border"] {{ background: {c['line']}; }}
hr {{ border-color: {c['line']} !important; }}
[data-testid="stBaseButton-primaryFormSubmit"] {{
  background: {c['accent']}; border-color: {c['accent']}; color: {c['on_accent']};
}}
[data-testid="stHeaderLogo"] {{ filter: brightness(0) invert(0.92); }}
[data-testid="stTooltipContent"] {{
  background: {c['surface']} !important; color: {c['text']} !important; border: 1px solid {c['line']};
}}
[data-testid="stTooltipContent"] * {{ color: {c['text']} !important; }}
[data-testid="stCheckbox"] label > div:not([data-testid]) {{ background: {c['bar']} !important; }}
[data-testid="stCheckbox"] label:has(input:checked) > div:not([data-testid]) {{ background: {c['accent']} !important; }}
[data-testid="stCheckbox"] label > div:not([data-testid]) > div {{ background: {c['text']} !important; }}
""" if dark else ""

st.markdown(
    f"""
<style>
@import url("https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+Arabic:wght@400;500;600;700&display=swap");
.block-container {{ max-width: 1080px; padding-top: 4rem; padding-bottom: 4rem; }}
h1 {{ font-weight: 600; letter-spacing: -0.02em; font-size: 2.4rem; line-height: 1.2; }}
.lede {{ color: {c['muted']}; font-size: 1.05rem; max-width: 60ch; margin: .2rem 0 2.2rem 0; }}
h1 {{ padding-top: 0 !important; }}
.label {{ color: {c['muted']}; font-size: .85rem; margin-bottom: .2rem; }}
.verdict {{ font-size: 2.1rem; font-weight: 600; letter-spacing: -0.02em; line-height: 1.2; margin-bottom: 1.4rem; color: {c['text']}; }}
.row {{ display: grid; grid-template-columns: 1fr auto; align-items: baseline; padding: .55rem 0; }}
.row + .row {{ border-top: 1px solid {c['line']}; }}
.row .name {{ font-size: 1rem; color: {c['text']}; }}
.row .pct {{ font-family: "Geist Mono", monospace; font-size: 1rem; color: {c['text']}; }}
.row.top .name, .row.top .pct {{ font-weight: 600; color: {c['accent']}; }}
.track {{ grid-column: 1 / -1; position: relative; height: 13px; margin-top: .3rem; }}
.fill {{ position: absolute; inset-inline-start: 0; top: 5px; height: 3px; border-radius: 2px; background: {c['bar']}; }}
.row.top .fill {{ background: {c['accent']}; }}
.mark {{ position: absolute; top: 0; width: 2px; height: 13px; margin-inline-start: -1px; border-radius: 1px; background: {c['text']}; }}
.row.typical .name, .row.typical .pct {{ color: {c['muted']}; }}
#result {{ scroll-margin-top: 5.5rem; }}
.group {{ color: {c['text']}; font-weight: 600; font-size: .95rem; margin: .4rem 0 .1rem 0; }}
.group ~ .group {{ margin-top: 1rem; }}
.row .avg {{ grid-column: 1 / -1; color: {c['faint']}; font-size: .8rem; margin-top: .3rem; }}
.bmi {{ color: {c['muted']}; font-size: .85rem; margin-top: 1rem; }}
.placeholder {{ color: {c['faint']}; padding: 1rem 0; }}
.warning {{ color: {c['text']}; padding: .8rem 0; border-top: 2px solid {c['classes']['prediabetes']}; margin-top: .4rem; line-height: 1.6; }}
.fineprint {{ color: {c['muted']}; font-size: .85rem; line-height: 1.6; margin-top: 1.4rem; max-width: 46ch; }}
.source {{ color: {c['faint']}; font-size: .85rem; padding-top: 1.2rem; margin-top: 3rem; border-top: 1px solid {c['line']}; }}
.source a {{ color: {c['muted']}; }}
[data-testid="InputInstructions"] {{ display: none; }}
[data-testid="stVegaLiteChart"] {{ direction: ltr; }}
[data-testid="stElementToolbar"] {{ display: none !important; }}
[data-testid="stCheckbox"] label > div:not([data-testid]) {{ direction: ltr; }}
[data-testid="stBaseButton-primaryFormSubmit"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:focus,
[data-testid="stBaseButton-primaryFormSubmit"]:active {{
  background: {c['accent']} !important; border-color: {c['accent']} !important; color: {c['on_accent']} !important;
  filter: brightness(1.12);
}}
[data-testid="stBaseButton-primaryFormSubmit"] [data-testid="stMarkdownContainer"],
[data-testid="stBaseButton-primaryFormSubmit"] p {{ color: {c['on_accent']} !important; }}
[data-testid="stBaseButton-tertiary"] {{ color: {c['muted']}; font-size: .9rem; padding: 0; min-height: 0; }}
[data-testid="stBaseButton-tertiary"]:hover {{ color: {c['text']}; text-decoration: underline; text-underline-offset: 3px; }}
[data-testid="stBaseButton-tertiary"] p {{ font-family: "IBM Plex Sans Arabic", "Geist", sans-serif; }}
.steps {{ padding-inline-start: 1.2rem; margin: 0; }}
.steps li {{ margin-bottom: .9rem; line-height: 1.6; color: {c['body']}; }}
.steps b {{ color: {c['text']}; font-weight: 600; }}
.metrics {{ width: 100%; border-collapse: collapse; font-size: .95rem; color: {c['text']}; }}
.metrics th {{ text-align: start; font-weight: 500; color: {c['muted']}; font-size: .82rem; padding: 0 0 .6rem 0; border-bottom: 1px solid {c['line']}; }}
.metrics th, .metrics td {{ border: 0 !important; background: transparent !important; }}
.metrics th {{ border-bottom: 1px solid {c['line']} !important; }}
.metrics td {{ padding: .7rem 0; }}
.metrics td + td, .metrics th + th {{ text-align: end; padding-inline-start: 1.4rem; white-space: nowrap; }}
.metrics td + td {{ font-family: "Geist Mono", monospace; }}
.metrics tr.chosen td {{ font-weight: 600; color: {c['accent']}; }}
[data-testid="stHeaderLogo"] {{ height: 56px; width: auto; max-width: none; }}
[data-testid="stHeaderLogoContainer"] {{ margin-top: .6rem; }}
{dark_css}
{rtl_css}
</style>
""",
    unsafe_allow_html=True,
)

st.title(t["title"], anchor=False)
st.markdown(f'<p class="lede">{t["lede"]}</p>', unsafe_allow_html=True)

form_col, gap, result_col = st.columns([1.25, 0.12, 1])


def labeled(values, labels):
    mapping = dict(zip(values, labels))
    return lambda v: mapping[v]


with form_col:
    with st.form("inputs", border=False):
        # One st.columns call per row, so phones stack the questions in reading order.
        st.markdown(f'<div class="group">{t["group_body"]}</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        age = c1.number_input(t["age"], min_value=18, max_value=80, value=45, help=t["age_help"])
        sex = c2.selectbox(t["sex"], SEX_VALUES, format_func=labeled(SEX_VALUES, [t["male"], t["female"]]))
        c1, c2 = st.columns(2)
        height_cm = c1.number_input(t["height"], min_value=120, max_value=220, value=170)
        weight_kg = c2.number_input(t["weight"], min_value=30, max_value=250, value=75)
        st.markdown(f'<div class="group">{t["group_habits"]}</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        any_exercise = c1.selectbox(
            t["exercise"], [True, False], format_func=labeled([True, False], [t["yes"], t["no"]]),
            help=t["exercise_help"],
        )
        soda = c2.selectbox(t["soda"], SODA_VALUES, format_func=labeled(SODA_VALUES, t["soda_opts"]),
                            help=t["soda_help"])
        c1, c2 = st.columns(2)
        smoker = c1.selectbox(t["smoker"], SMOKER_VALUES, format_func=labeled(SMOKER_VALUES, t["smoker_opts"]))
        ecig = c2.selectbox(t["ecig"], ECIG_VALUES, format_func=labeled(ECIG_VALUES, t["ecig_opts"]))
        c1, c2 = st.columns(2)
        smokeless = c1.selectbox(t["smokeless"], SMOKELESS_VALUES,
                                 format_func=labeled(SMOKELESS_VALUES, t["smokeless_opts"]))
        heavy_drinker = c2.selectbox(
            t["drinking"], [False, True], format_func=labeled([False, True], [t["no"], t["yes"]]),
            help=t["drinking_help"],
        )
        st.write("")
        submitted = st.form_submit_button(t["submit"], type="primary")

if submitted:
    bmi = round(weight_kg / (height_cm / 100) ** 2, 1)
    st.session_state["bmi"] = bmi
    st.session_state["result"] = None
if submitted and BMI_RANGE[0] <= bmi <= BMI_RANGE[1]:
    inputs = {
        "age": age,
        "bmi": bmi,
        "sugar_drinks": soda,
        "any_exercise": any_exercise,
        "heavy_drinker": heavy_drinker,
        "smoker_status": smoker,
        "smokeless_tobacco": smokeless,
        "ecigarette": ecig,
        "sex": sex,
    }
    with st.spinner(t["loading"]):
        st.session_state["result"] = predict(inputs)

with result_col:
    result = st.session_state.get("result")
    bmi_now = st.session_state.get("bmi")
    if result is None and bmi_now is not None and not BMI_RANGE[0] <= bmi_now <= BMI_RANGE[1]:
        st.markdown(f'<div class="label">{t["estimate"]}</div>', unsafe_allow_html=True)
        st.markdown(f'<div class="warning">{t["bmi_out"].format(bmi_now)}</div>', unsafe_allow_html=True)
    elif result is None:
        # Before the first estimate, show the survey average so the column is not empty.
        rows = "".join(
            f'<div class="row typical"><span class="name">{t["classes"][key]}</span>'
            f'<span class="pct">{MODEL_AVERAGE[key]:.0%}</span>'
            f'<span class="track"><span class="fill" style="width:{MODEL_AVERAGE[key] * 100:.1f}%"></span></span></div>'
            for key in CLASSES
        )
        st.markdown(
            f'<div class="label">{t["typical"]}</div>{rows}<p class="bmi">{t["typical_note"]}</p>',
            unsafe_allow_html=True,
        )
    else:
        top = max(result, key=result.get)
        rows = "".join(
            f'<div class="row {"top" if key == top else ""}">'
            f'<span class="name">{t["classes"][key]}</span><span class="pct">{result[key]:.0%}</span>'
            f'<span class="track"><span class="fill" style="width:{result[key] * 100:.1f}%"></span>'
            f'<span class="mark" style="inset-inline-start:{MODEL_AVERAGE[key] * 100:.1f}%"></span></span>'
            f'<span class="avg">{t["average"].format(f"{MODEL_AVERAGE[key]:.0%}")}</span></div>'
            for key in CLASSES
        )
        st.markdown(
            f'<div id="result" class="label">{t["most_likely"]}</div>'
            f'<div class="verdict">{t["classes"][top]}</div>{rows}'
            f'<p class="bmi">{t["bmi"].format(st.session_state["bmi"])}</p>',
            unsafe_allow_html=True,
        )
        if submitted:
            # On phones the result sits below the form, so bring it into view after Estimate.
            # The counter makes each script unique; Streamlit skips a component whose HTML is unchanged.
            st.session_state["estimates"] = st.session_state.get("estimates", 0) + 1
            components.html(
                f"<!-- {st.session_state['estimates']} --><script>const p = window.parent;"
                "if (p.innerWidth < 768) { const r = p.document.getElementById('result');"
                "if (r) r.scrollIntoView({behavior: 'smooth', block: 'start'}); }</script>",
                height=0,
            )
    diabetes_average = f"{MODEL_AVERAGE['diabetes']:.0%}"
    st.markdown(f'<p class="fineprint">{t["fineprint"].format(diabetes_average)}</p>', unsafe_allow_html=True)

st.divider()
st.subheader(t["survey"], anchor=False)
tab_age, tab_bmi, tab_type = st.tabs(t["tabs"])
with tab_age:
    st.write(t["age_caption"])
    st.altair_chart(band_chart(band_shares()["age_band"], AGE_LABELS, t["age_axis"], t, c), theme=None)
with tab_bmi:
    st.write(t["bmi_caption"])
    bmi_order = [t["bmi_under"]] + BMI_LABELS[1:]
    bmi_data = band_shares()["bmi_band"].replace({"band": {BMI_LABELS[0]: t["bmi_under"]}})
    st.altair_chart(band_chart(bmi_data, bmi_order, t["bmi_axis"], t, c), theme=None)
with tab_type:
    st.write(t["type_caption"])
    types = pd.read_csv(REPORTS / "diabetes_type.csv")
    types["label"] = types["code"].map(t["type_labels"])
    chart = (
        alt.Chart(types)
        .mark_bar(color=c["accent"], cornerRadiusEnd=3)
        .encode(
            x=alt.X("weighted_percent:Q", title=t["type_axis"]),
            y=alt.Y("label:N", sort=list(types["label"]), title=None),
            tooltip=[alt.Tooltip("label:N", title=""), alt.Tooltip("weighted_percent:Q", title=t["type_axis"])],
        )
        .properties(height=220, width=680)
        .configure(background="transparent")
        .configure_axis(labelColor=c["muted"], titleColor=c["muted"], gridColor=c["line"], domainColor=c["line"],
                        labelFontSize=12, labelLimit=220)
        .configure_view(stroke=None)
    )
    st.altair_chart(chart, theme=None)

st.divider()
st.subheader(t["built"], anchor=False)
steps_col, gap2, table_col = st.columns([1, 0.12, 1.1])
with steps_col:
    items = "".join(f"<li><b>{head}</b> {body}</li>" for head, body in t["steps"])
    st.markdown(f'<ol class="steps">{items}</ol>', unsafe_allow_html=True)
with table_col:
    metrics = pd.read_csv(REPORTS / "metrics_validation.csv").set_index("model")
    head = "".join(f"<th>{h}</th>" for h in t["table_head"])
    rows = "".join(
        f'<tr class="{"chosen" if name == "random_forest" else ""}"><td>{label}</td>'
        f'<td>{metrics.loc[name, "macro_f1"]:.2f}</td>'
        f'<td>{metrics.loc[name, "recall_diabetes"]:.0%}</td>'
        f'<td>{metrics.loc[name, "accuracy"]:.0%}</td></tr>'
        for name, label in t["models"].items()
    )
    st.markdown(
        f'<table class="metrics"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>'
        f'<p class="fineprint">{t["table_note"]}</p>',
        unsafe_allow_html=True,
    )

st.markdown(f'<p class="source">{t["source"]}</p>', unsafe_allow_html=True)
