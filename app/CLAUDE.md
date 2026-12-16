# CLAUDE.md: UI guidelines for the readmission risk app

These rules apply to everything in `app/`. Modelling rules in the project `CLAUDE.md` still apply.

---

## 1. Project context

- **Project:** 30-day readmission risk: a web page that predicts whether a diabetic inpatient is likely to be readmitted within 30 days, and explains why.
- **Users:** doctors and discharge planners. Clinically expert, not data scientists, busy, often on a shared ward computer.
- **Primary job of the UI:** Upload an Excel file of a patient's earlier visits → fill in the new visit → **Predict readmission risk** → see the % chance, band, trust note and reasons, where the risk uses the earlier visits automatically. Visits can also be edited or deleted for the session; downloading the updated file is optional. **Quick check** handles one admission without a file (key in one encounter → **Predict readmission risk** → % chance, band (Low / Medium / High), how much to trust it, reasons).

## 2. Tech stack

- **Framework:** Streamlit (Python). Two pages via `st.navigation(position='top')`: **Patient records** (default, `views/patients.py`) and **Quick check** (`views/quick_check.py`). `app/app.py` only sets up the page, the style block, the script and the navigation
- **Components:** Streamlit's built-in widgets first (`st.columns`, `st.selectbox`, `st.number_input`, `st.expander`, `st.metric`, alerts, `st.dialog`). Build custom only when nothing fits
- **Icons:** Streamlit Material icons only (`":material/warning:"`). No emoji, don't mix icon sets
- **Charts:** Altair. Reasons: red `#c0392b` = raises risk, blue `#2471a3` = lowers risk. Bands: Low green `#1b7a42`, Medium dark amber `#9c640c`, High red `#c0392b` (all ≥ 4.5:1 with white and on their tinted alerts, so band names on the scale and alert text stay readable). Same everywhere. Band scale: solid colours (no opacity), white band names, this patient marked by a dark downward triangle above the bar (never on top of a band name). Reasons chart: a grey zero line, red bars to its right, blue to its left
- **Styling:** no custom CSS, no `unsafe_allow_html`, no `<br>`/spacer hacks. Layout comes from containers, columns, expanders, tabs and dialogs. Band-coloured text for a band word in a table cell via pandas `Styler.map` (the word is always shown); no other table styling. **Exception:** the single `PAGE_STYLE` block in `ui/common.py` (included once by `app.py`), which may only (1) trim Streamlit's page padding so the page fits the screen and (2) style the form scroll panel (`key='form_panel'`): tinted background, always-visible scrollbar, bottom fade, (3) hide the −/+ step buttons on number boxes (doctors type values), (4) hide the hover toolbar on tables and charts (`stElementToolbar`: columns, download, copy, fullscreen), (5) blur the page behind pop-ups (`stDialog` backdrop), and (6) show the earlier-admission detail groups (`key='history_all'`, `key='history_prev'`, wrappers included so no gap is left) only while "Yes" is checked in the `in_prior_admissions` radio (done with CSS `:has()`, so the reveal is instant and needs no rerun). Don't add other rules or style anything else. **Scripts:** only the single `DIGITS_ONLY` block (`st.html(..., unsafe_allow_javascript=True)`), which makes number boxes accept digits only (one decimal point where the field's step allows decimals) by blocking other keys, pastes and drops, and stops the down arrow below the minimum, so values are never negative; the user asked for this because browsers let "e", "+" and "-" into number boxes. No other scripts
- **Theme:** `.streamlit/config.toml` in the project folder: `redColor` / `orangeColor` / `greenColor` **and** `redTextColor` / `orangeTextColor` / `greenTextColor` (+ `yellowTextColor`, used by `st.warning` = the Medium alert) set to the band colours (Streamlit otherwise darkens `:red[]` etc. text, so the big % wouldn't match the scale); `blueTextColor` = the "lowers risk" blue `#2471a3` (section icons, *Lowering risk*, pop-up colour key); primary colour clinical blue `#1d5fa8` (red is reserved for "High risk" and "raises risk"); `secondaryBackgroundColor` white so input boxes stand out on the tinted form panel; developer toolbar hidden. Restart the server after changing it
- **Report:** `python-docx`, for the downloadable Word report (`report.py`). Also covers a patient-record visit (record number, visit number, admission date, earlier visits used)
- **Model:** final XGBoost pipeline + `calibration.json` (calibration + band cut-offs) from `processed_data/`, made by notebook 02. Trust numbers from `test_band_results.csv` (notebook 03). Feature rules in `features.py`

## 3. Commands

```bash
streamlit run app/app.py          # run the page (http://localhost:8501)
python3 app/check_features.py     # app features == notebook 01 features (run after touching features.py)
python3 app/test_app.py           # headless smoke test of Quick check (run before finishing a task)
python3 app/check_records.py      # patient records give exactly notebook 01's features and the same risk
python3 app/test_records.py       # upload checks, visit order, history, edits, speed (records.py)
python3 app/test_ui_records.py    # headless test of the Patient records page (run before finishing a task)
```

## 4. File structure

```
app/
  app.py              # entry point: page set-up, PAGE_STYLE + DIGITS_ONLY, top navigation
  views/
    patients.py       # Patient records page (open file, patient list, patient, edit visit)
    quick_check.py    # Quick check page (one admission typed in)
  ui/
    common.py         # PAGE_STYLE, DIGITS_ONLY, section(), req(), header(), model loader (st.cache_resource)
    labels.py         # wording: LABELS, describe_value(), band colours, dates
    visit_form.py     # the visit form shared by both pages, missing-field message, CARRY_FIELDS
    result.py         # compute_result(), result_panel(), report_content(), report_button()
  schema.py           # code lists, form fields, required fields, ICD-9 normalising, values_to_raw()
  model.py            # loading the model, scoring, calibration, bands, SHAP (no Streamlit)
  records.py          # uploaded visits: checks, visit order, earlier-visit history, scoring, edits, export
  features.py         # raw encounter (+ earlier admissions) -> 60 model features (same rules as notebook 01)
  report.py           # layout of the downloadable Word report (no logic: content comes from ui/result.py)
  check_features.py   # proves features.py matches the saved data
  check_records.py    # proves records.py gives notebook 01's features and the same risk
  test_app.py         # headless test of Quick check
  test_records.py     # tests of records.py
  test_ui_records.py  # headless test of Patient records
  requirements.txt
```

Keep page code small functions (`form()`, `compute_result()`, `result_panel()`, `report_content()`, helpers). Feature logic lives only in `features.py`; upload checks, visit ordering and history assembly only in `records.py`; code lists in `schema.py`; scoring in `model.py`. No logic in `views/`: they only lay out screens and call these modules. `report.py` only lays out the document.

---

## 5. Design principles (non-negotiable)

| Law | Apply by… |
|---|---|
| Aesthetic-Usability | Consistent containers, headings and spacing so the form feels easy |
| Hick's Law | Show only the inputs that matter most; rare medications and payer are collapsed |
| Jakob's Law | Order inputs like a clinical record: patient → admission → diagnoses → history → diabetes |
| Fitts's Law | One full-width primary button at the end of the form (**Predict readmission risk**, or **Save changes** when editing an earlier visit); helper actions (download report, reset, open another file) at the top |
| Law of Proximity | Each logical group sits under its own icon heading (`section()`); no cards or frames around the form |
| Law of Similarity | All alerts, reasons, chart colours and value wording look the same everywhere |
| Miller's Law | Max ~7 inputs visible per container |
| Goal-Gradient | The answer (% + band + reasons) appears next to the form, top-right, after Predict |
| Doherty Threshold | The result appears straight after Predict; spinners for anything slow |

### 5.1 Spacing and typography
- Use Streamlit's default spacing. No manual spacers or arbitrary widths beyond `st.columns` ratios.
- Type hierarchy:
  - Page title: `st.title` (one per page)
  - Section heading: `section()` (an `####` heading) inside each container, smaller than the page title so the result stands out
  - Field label: the widget's own `label`
  - Help text: the widget's `help=` tooltip, or `st.caption` under a group
- Separate sections with `section()` headings (blue icon + title), **not** cards and not `st.divider()` (it adds ~90px). No bordered boxes around the inputs at all.

### 5.2 Reduce choices
- Default view shows only essentials. Advanced or rare inputs go in a collapsed `st.expander` ("Advanced", "Other diabetes medications").
- Never more than ~7 inputs visible in one container; split the container beyond that.
- The form starts **empty**: no pre-filled values (`EMPTY_FORM`), so nothing is predicted from values the doctor didn't enter. Exception (user's decision): on the Patient records *New visit* form, Gender, Race and Insurance are copied from the patient's last visit in the file (`CARRY_FIELDS` in `ui/visit_form.py`; captioned "From the last visit in the file"), and the admission date defaults to today; every other field starts empty. The *Earlier admissions* section has no inputs there, only a caption: it is worked out from the earlier visits in the file. Visit ID sits in a collapsed "More visit details".
- Required fields are marked with a red `*` (`req()` + `REQUIRED`; `REQUIRED` names and order match the form labels, units left out); the note at the top of the form uses the same red `*`. Dropdowns the doctor is expected to fill show the placeholder "Select", including optional ones (Race, Admitting specialty); the note at the top of the form says blanks count as unknown. Only the collapsed medication and Advanced inputs show their blank meaning ("Not prescribed", "Unknown").
- Predict with missing required fields shows a **one-line** error under Predict and no result (`missing_message()`): up to 3 short names → "Still to fill in (*): Age, Gender and Insulin."; otherwise "17 required fields (*) are still empty, starting with Age." (first empty field in form order). Stored in `st.session_state['missing']`, cleared by a successful Predict and Reset.

### 5.3 Familiar patterns
- Two pages (Patient records, Quick check) in the top bar. On the patient screen, the left column has two tabs: *New visit* (default) and *Earlier visits*. Inside Patient records, open file → patient list (only for files with several patients) → patient → edit visit switch in place; **All patients** goes back.
- **The page itself must never scroll.** The scrolling elements are the form panel and the patient / visit tables (fixed height). Form on the left in a fixed-height scroll panel **without a border** (`PANEL_HEIGHT`) with the Predict button pinned under it; result on the right with no fixed height and no scrolling, so it must stay shorter than the form column. Check with Chrome at 1440×900 and 1280×800 (several realistic patients, first and returning) that the main page has no overflow after any change to the layout or result.
- The form panel must look like one section and look scrollable **without a border**: soft tinted background `#eef3f9` with white inputs, an always-visible scrollbar, a fade at the bottom edge and an "End of form" marker at the bottom. Check in Chrome with scrollbars shown (Playwright: `ignore_default_args=['--hide-scrollbars']`).
- Anything that would make the result taller (charts, tables, extra detail) opens in an `st.dialog` pop-up, not an expander. The button that opens it must look clickable: `type="secondary"` (bordered), a verb label ("Compare all factors") and an icon. Never use a borderless tertiary button for something the doctor needs to find.
- The pop-up itself must not scroll at 1280×800: split content into `st.tabs` (e.g. *Top factors* chart / *All factors* table), keep charts compact (no Altair legend; a one-line red/blue colour key instead), and give tables a fixed height (they may scroll inside). Strength bars use one column per direction (red *Raises risk*, blue *Lowers risk*), never a single colour for both.
- Alerts use Streamlit's status colours: `st.error` = flagged, `st.success` = not flagged, `st.warning` = input problem, `st.info` = neutral note.
- Don't invent other navigation: no more pages or tabs than the ones above.

### 5.4 Easy-to-hit targets
- Buttons use text labels, never icon-only.
- One primary button per screen: **Predict readmission risk** (Quick check form and New visit form), full width at the bottom of the form; the confirming button inside dialogs; **Save changes** only while an earlier visit's edit form is open. Secondary actions `type="secondary"`/`"tertiary"`.
- **Delete visit asks first** (pop-up "Delete visit 3?" naming the admission date, stay and diagnosis: *Cancel* / *Delete visit*). Opening another file and downloading the updated file never ask.
- **Reset form asks first** (`confirm_reset()` pop-up, "Reset the form?"), because a reset can't be undone: *Cancel* (secondary) and *Reset form* (primary, the only other primary button, inside the pop-up) at the bottom right; Esc or × cancels. No question when the form is already empty (`form_has_entries()`). The confirmed reset runs on the next page run via a `confirm_reset` flag, before the form is drawn.
- **Feedback after an action.** Predict on a New visit: no toast (the result and status line confirm it, and a toast would cover the header buttons); the line under Predict says "Visit N added for this session. Nothing is saved: use **Download updated file** to keep it." (before Predict: "Added for this session only…"). Save / delete: a short toast (2 s).
- **Status line** (right of the disclaimer, header row): "Visit N of M · admitted <date> · uses K earlier visits" ("not scored" / "not scored yet" when the visit isn't scored). Warnings about the visit (same admission date, age lower than at an earlier visit…) are folded in as ":orange[⚠ N to check]" with the details in its tooltip, so they never make the page taller. No upper-limit / plausibility warnings.
- **Tables fit 1280px:** visit table columns Visit, Admitted, Risk ("21% High"), Note (one or two words; full note on the right), Stay, Diagnosis ("996" alone when there is no group); patient list Record number, Visits, Last admission, Latest risk, To fix, Risk over visits. Fixed pixel widths via `column_config`. Counts use thousands separators.
- **Edit visit** for a visit that needs fixing: an `st.warning` "To fix: …" at the top of the form (panel shorter by the same amount); the right column doesn't show its own Edit visit button.
- Header buttons sit in **one row**: Quick check: "Download report" (only after Predict), "Reset form" (always last). Patient: "Download report" (only when a scored visit is shown), "All patients" (files with several patients), "Open another file", "Download updated file" (always last, optional; help says it keeps added visits for next time). Edit visit: "Cancel". All `type="secondary"`, natural width, side by side, right-aligned in a horizontal container (`st.container(horizontal=True, horizontal_alignment="right")`). "Compare all factors" is also natural width, right-aligned on the "Why this result" row. Never stretch buttons across columns.

### 5.5 Group what belongs together
- Every group sits under its own `section()` heading (`anchors=False`: no link icon, no extra Tab stop; same for the title and the big %).
- Rows run left to right in Tab order: a section with 4 inputs uses two `st.columns(2)` rows, never two tall columns. Diabetes: HbA1c + Max glucose, then Insulin + Metformin + Medication changed. In *Other diabetes medications*, single medicines 3 per row, then combination tablets 2 per row under a "Combination tablets" caption.
- Labels sit above inputs (Streamlit default); input-specific warnings appear directly under that group.

### 5.6 Consistent styling
- Selectboxes for all coded values, with plain-language labels via `format_func`. Never show raw codes (e.g. `discharge_disposition_id = 3`) to doctors.
- Number inputs have **no maximum** (user's decision: doctors may enter values beyond those seen in the data). The minimum is 0, or 1 where 0 is impossible or breaks a calculation (length of stay and previous length of stay: per-day rates divide by it; total diagnoses: a primary diagnosis is required; number of earlier admissions and total earlier days: the answer was Yes). Values can never be negative.
- Number inputs start empty (`value=None`, placeholder "0 or more" / "1 or more"; labs "Not tested") and have no −/+ buttons (hidden in `PAGE_STYLE`): values are typed. They accept digits only (`DIGITS_ONLY`), plus one decimal point where `step` is a decimal (HbA1c); `DIGITS_ONLY` also stops the down arrow below the minimum, so no value is ever negative.
- A Yes/No question that reveals more inputs is an `st.radio` (horizontal, `index=None`), and the revealed inputs are hidden until Yes via `PAGE_STYLE` (6). The revealed inputs are required only when the answer is Yes, and ignored otherwise (no warning about hidden fields).
- Patient section: two rows of 2 (Age, Gender / Race), so "African American" isn't cut off.
- Form grid: every row uses **equal** columns (`st.columns(2)` or `st.columns(3)`), never custom ratios, so boxes in a row are the same size. At most 3 inputs per row. Check at 1280px that every label fits on one line.
- A reason is always written as `Label: value` (e.g. `Inpatient admissions, past year: 2`), using `LABELS` / `describe_value()`. Add new features there, not inline. Labels say what is counted and over what ("Medications given this stay", "Diabetes medications prescribed", "Lab test rate during stay"); rates carry their unit in the value ("7.8 per day"), not in the label too.
- Units are always shown (`days`, `%`, `mg/dL`).

### 5.7 Feel instant
- The form is **not** an `st.form`: `form_panel()` (`ui/visit_form.py`) draws the inputs and, through `actions=`, the Predict / Save button and the line under it, all in one `st.fragment`. Every entry reaches `st.session_state` at once, so **what the boxes show is always what Predict uses**, and values survive the New visit / Earlier visits tabs. Entering a value reruns only the fragment; nothing is predicted until the button is clicked; Enter only confirms a box. The button must stay inside the fragment (outside it, typing a value and clicking straight away lost the click); its callback sets `rerun_app`, and the fragment then redraws the whole page once.
- Typed, not-yet-predicted values survive switching pages (Quick check ↔ Patient records): `remember_form()` keeps a plain copy at the end of every panel run, and `keep_widget_state(page)` in `app.py` puts dropped values back after a page switch. Reset / clearing the form updates that copy on the same run, so cleared values never come back.
- **Never a duplicate visit.** A second Predict with the same values within 2 s (double click) is ignored silently; later, an exact copy is not added (`records.validate_visit` / `add_visit`): one-line `st.warning` under Predict ("This visit is already in the file (visit 6).") and that visit is shown.
- **No stack traces.** The patient page runs inside `try/except Exception` → `st.error` + **Try again** (clears the shown/selected/edited visit; the file stays open). Button callbacks are wrapped (`safe_callback`): an error becomes one line under the button.
- The result is built from a saved copy of the submitted details (`st.session_state['prediction']`), so it always matches what was predicted. Resetting clears it.
- Cache model and reference data with `st.cache_resource` / `st.cache_data`. **Never pass patient data through `st.cache_data` / `st.cache_resource`**: patient records live only in `st.session_state['records']`.
- An uploaded file is read, checked and scored once (one batched model call for all visits); reruns never read it again. Every add / edit / delete re-scores that patient only. SHAP reasons are worked out only for the visit shown, and remembered in the session per (visit, patient version). The patient search runs in an `st.fragment`; download buttons sit outside fragments.
- Anything that can take > 400 ms (loading the model and reference data) runs inside `st.spinner(...)`.

### 5.8 Downloadable report
- After Predict, a **Download report** button (`st.download_button`, `type="secondary"`, `:material/download:`) sits in the header button row, before "Reset form" (§5.4), so it adds no height. The saved prediction's result is computed before the header so the button uses the same result as the panel. It is shown only when there is a result; Reset and a missing-field error remove it. Never inside the form panel.
- The report is a Word file (`.docx`) named `readmission_risk_report_YYYY-MM-DD_HHMM.docx` (time of prediction). For a patient-record visit (user's decision: record number in the file name): `readmission_risk_report_<record number>_visit<N>_YYYY-MM-DD_HHMM.docx`, with a line under the title "Record number 004521 · Visit 5 of 5, admitted 12 Mar 2026 · risk uses 4 earlier visits in the file". It is built only when clicked (`data=` a function, `on_click="ignore"`, so the page doesn't rerun).
- **Same numbers as the page.** The page and the report both read from one `compute_result()` of the saved prediction (`st.session_state['prediction']`); `report_content()` only reshapes that result and the saved form values. Never recalculate or reword the %, band, band meaning, natural-frequency sentence or reasons for the report.
- **No example patients.** The app never reads the raw dataset or the test set at runtime: patient data comes only from the form or an uploaded file. A prediction saved in an older shape is dropped, never a crash.
- Report tables set both cell widths and the column grid (`set_widths()` in `report.py`), so they look right in Word, Google Docs, LibreOffice and Pages. `set_widths()` also scales every table to fit the usable width (page width − margins, read from the document) and fixes the layout, so no table runs past the right margin.
- **Sections are never cut off from each other** (no hard page breaks; `keep_with_next` + `w:cantSplit`): headings and lead-in lines keep with what follows; Result, Why this result and How much to trust this each stay whole on one page; no table row splits; the All factors table may break between rows and repeats its header row; Patient details breaks only between groups (each group stays with its heading row).
- Contents, in this order: title, one grey line with time predicted and time created, then straight into **Result** (the research-prototype disclaimer sits in the footer of every page, not under the title) → **Result**: % (band colour, large) + "30-day readmission chance", band + its meaning, natural-frequency sentence → **How much to trust this** (straight after the result, so it is on page 1 when printed): actual readmission rate per band on the test set (`test_band_results.csv`), band ranges from `calibration.json`, this patient's band marked → **Why this result**: top 3 raising (red) and lowering (blue) reasons **side by side** in a borderless two-column table, full text width (`**Label:** value` bullets), the "How to read this" note under both, and an **All factors** table (starts on a new page) (factor, this patient, ↑ Raises / ↓ Lowers risk in words, strength bar) like the pop-up → **Patient details entered** (starts on a new page), grouped and labelled like the form, plain language with units; coded values through `describe_value()` so they read like the reasons; blanks as "Not recorded" / "Not tested" / "None prescribed"; insurance sits in the Patient group.
- Same copy rules as the page (§8): no ML jargon, hedged wording, natural frequencies, colour always paired with words or arrows.

---

## 6. Required UI states

| State | Implementation |
|---|---|
| Loading | `st.spinner` with what's loading ("Loading model…") |
| Empty | Before the first Predict: a "No prediction yet" card that says what to do |
| Error | `st.error` with what happened + what to do, plus a "Try again" button. No stack traces |
| Upload | `st.spinner` while the file is read, checked and scored. The uploader accepts .xlsx/.xlsm and also .xls/.csv, only so those get a plain "save it as .xlsx" message |
| File error | `st.error` saying what is wrong with the file and what to do (e.g. missing columns → download the blank template), plus **Try again** |
| Row problems | One `st.warning` summary + **Show file problems** pop-up (table: Excel row, record number, column, value found, problem, what was done) |
| Unexpected error | `st.error` "Something went wrong showing this page…" + **Try again**; the file and added visits stay open |
| Duplicate visit | One-line `st.warning` under Predict; nothing added; the existing visit is shown |
| Visit not scored | Right column: `st.info` (death/hospice: not scored; waiting for an earlier visit to be fixed) or `st.warning` (needs fixing, with **Edit visit**). An earlier visit needing fixing blocks Predict on the New visit form, with the same warning |
| No search match | `st.info('No patient has a record number containing "123".')` |
| Missing fields | One-line `st.error` under Predict (`missing_message()`: names up to 3 fields, otherwise the count + the first one); no result shown |
| Input problem | `st.warning` under the input group (e.g. invalid ICD-9 code), result still shown |
| Success | Band + % headline, band scale, percentile, one-line "why", reasons chart, trust note, time of prediction, **Download report** button |

## 7. Accessibility

- Every input has a visible label (no placeholder-only labels).
- Colour is never the only signal: flags have an icon + words; chart bars have a legend and "Raises risk" / "Lowers risk" text.
- Text contrast ≥ 4.5:1; keep the chart palette above.
- Every chart has its key information also available as text (the one-line "why" and the "All factors" table).

## 8. Copy guidelines

- Sentence case for buttons and headings ("Download report", "Top reasons for this patient").
- Buttons are verbs: "Download report", "Reset form", "Try again".
- Plain clinical language. No ML jargon on the page: no "SHAP", "log-odds", "probability threshold", "feature".
- **Every number must make sense to a doctor without statistics training.** Say risk as a natural frequency next to the % ("about 14 in 100 patients like this are readmitted within 30 days, compared with 11 in 100 for the average diabetic inpatient"); say band reliability the same way ("about 1 in 5 High-risk patients were readmitted in testing", `one_in()`). Never use percentage points, deltas ("+3 pts"), or unexplained scores.
- Never show raw dataset spellings or codes: payer codes go through `plain_payer()` ("Medicare", not "MC"); CamelCase values through `plain_words()` ("Internal medicine", "African American"); scores carry their meaning ("LACE 9 of 19 (≥10 = high)").
- **Measured values are typed, not picked from bands.** If the doctor knows a number but the dataset only stores a band (age, HbA1c, max serum glucose), use a `number_input` with units in the label and convert to the band in `features.py` (`age_band`, `a1c_band`, `glucose_band`) inside `form_to_raw()`. A lab left blank = not tested (placeholder "Not tested"). When a band itself is shown (reasons), name it as a non-overlapping range ("Above 200, up to 300 mg/dL"), never overlapping thresholds like "> 200" and "> 300".
- Inputs whose count isn't obvious get a `help=` tip saying exactly what is counted ("procedures, not counting lab tests").
- Hedge predictions: "18% chance of readmission", "High risk", never "will be readmitted".
- Only show the **calibrated** % (`calibrate()`), formatted with `as_percent()` (whole %, rounded down, so the number never contradicts its band). Never show the raw XGBoost score: it is pushed up by class weights and is not a real chance.
- Always show the band next to the % (`Low` / `Medium` / `High`), with its colour, icon and the band scale.
- Result reading order, top to bottom: one full-width status line (`:material/schedule:` time of prediction with a "Time of prediction." tooltip; the report button is in the header, §5.8) → the % as the **only** big number: a bold `#` heading in the band colour (`:red[]` High, `:orange[]` Medium, `:green[]` Low) with "30-day readmission chance" directly under it, never a plain black `st.metric` with the band alert beside it (band + "about 1 in N … in testing") → band scale → one caption: natural frequency vs the average + percentile (may take 2 lines; agreed with the user) → "Why this result" heading with the "Compare all factors" pop-up button on the same row → red *Raising risk* and blue *Lowering risk* lists, top 3 each, `**Factor:** value`; **Race and Insurance are never listed** as top reasons or in the top-factors chart (`NOT_IN_TOP_REASONS`, user's decision: not actionable); they still count in the % and still appear in the "All factors" table → one-line "How to read this" note (factors are not causes). Keep every other caption to one line at 1280px wide. Don't add other large numbers or long sentences that compete with the %.
- Error messages say what happened + what to do next.

## 9. Clinical safety rules (non-negotiable)

- Always show: "Research prototype: not validated for clinical use".
- Always show the trust note: actual readmission rate per band on the test set, read from `test_band_results.csv`. Re-run notebook 03 when the model, calibration or bands change.
- Band cut-offs (Low < 8%, Medium 8–15%, High ≥ 15%) were agreed with the user and live in `calibration.json`. Never hard-code or change them in the app.
- Reasons must come from the model that made the prediction (XGBoost SHAP). Never explain with a different model.
- State that reasons are patterns in the data, not proven causes.
- Don't offer inputs the model wasn't trained on (e.g. death/hospice discharges).
- Never store or log patient data. Uploaded files are read in memory and kept only in this browser session (`st.session_state`); downloads (report, updated file, template) are built in memory; nothing is written to disk on the server. The page reminds the doctor that nothing is saved.
- Uploaded death/hospice visits are kept in the file but never scored and never counted as earlier visits.

---

## 10. Do / Don't

**Do**
- Reuse existing helpers (`label_of`, `describe_value`, `reasons_chart`) before writing new ones
- Keep feature logic in `features.py`, display logic in `app.py`
- Match existing containers, wording and colours

**Don't**
- Add new UI libraries, CSS or icon sets without asking
- Show every input at once
- Ship a change without loading, error and input-problem states
- Duplicate notebook 01 rules anywhere except `features.py`

---

## 11. Definition of done (check before finishing any UI task)

- [ ] Uses built-in Streamlit components
- [ ] Every group under a `section()` heading, no cards, ≤ 7 visible inputs
- [ ] Main page doesn't scroll at 1440×900 and 1280×800 on every screen (open file, patient list, both patient tabs before/after Predict, edit visit) and in every pop-up (form panel and tables are the only scrollers)
- [ ] Speed targets met: upload of a one-patient file → form ready < 1.5 s; Predict → result < 0.5 s; tab switch < 0.3 s
- [ ] Rare/advanced inputs collapsed
- [ ] Coded values shown in plain language, with units
- [ ] Form starts empty; required fields marked `*` and checked on Predict
- [ ] Loading, error, missing-field and input-problem states handled
- [ ] Colour never the only signal; Material icons only
- [ ] Copy is sentence case, verb buttons, no ML jargon, hedged predictions
- [ ] Only calibrated % shown, always with its band
- [ ] Disclaimer and trust note visible and up to date (on the page and in the report)
- [ ] Report matches the page (same %, band and reasons) and is built in memory only
- [ ] `python3 app/check_features.py` passes (if `features.py` changed)
- [ ] `python3 app/test_app.py`, `python3 app/test_ui_records.py`, `python3 app/test_records.py` and `python3 app/check_records.py` pass
