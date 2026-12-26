"""Generate a diverse, AST-verified supervised fine-tuning (SFT) dataset for AuraGen.

Outputs JSONL chat samples to ``ollama/data/auragen_sft.jsonl`` covering:
1. Adaptive wizard HTML shells across all discovered form sections, friction
   triggers, error combinations, cognitive scores, and custom form slots/actions.
2. Universal adaptive assistance panels (``auragen-assist-panel``) across
   e-commerce, SaaS, healthcare, finance, booking, and analytics workflows.
3. Strict JSON field-guidance pairs across all 26 discovered controls + custom fields.

Every generated HTML sample is verified with ``server.validate_html`` and every
JSON sample is verified with ``json.loads`` before being written.
"""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import server  # noqa: E402

OUT_PATH = Path(__file__).resolve().parent / "data" / "auragen_sft.jsonl"

TRIGGER_COPY = {
    "hesitation": (
        "Let us take {sec_title} one step at a time",
        "We noticed a pause around {field_label}. Your details stay private in your browser while we guide you step by step.",
    ),
    "rage_click": (
        "Streamlined view for {sec_title}",
        "We simplified the layout around {field_label} and collapsed optional items so you can move smoothly.",
    ),
    "erratic_cursor": (
        "Focused guidance for {sec_title}",
        "Let us narrow the page to {sec_title} so {field_label} is quick to locate and complete.",
    ),
    "rapid_submit": (
        "Quick pre-submit check for {sec_title}",
        "Before submitting, let us verify the required fields in {sec_title} starting with {field_label}.",
    ),
}

SECTION_TITLES = {
    "policy": "Coverage & Policy",
    "personal": "Personal Details",
    "employment": "Employment & Health",
    "contact": "Contact Information",
    "kyc": "KYC & Declaration",
}

SECTION_TIPS = {
    "policy": [
        "Select the coverage plan and sum insured aligned with your needs",
        "Annual billing frequency applies an automatic 8% discount",
    ],
    "personal": [
        "Match your full legal name and birth date to your official ID",
        "Optional marital status stays collapsed unless you expand it",
    ],
    "employment": [
        "Choose your occupation category and gross annual income bracket",
        "Type None in Medical History if there are no prior conditions",
    ],
    "contact": [
        "Use an active email address for your local quote summary PDF",
        "Enter a 6-digit numeric postal PIN code with no spaces",
    ],
    "kyc": [
        "Match your KYC document number to the selected ID type",
        "Tick the declaration checkbox at the bottom before confirming",
    ],
}

SECTION_FIELDS = {
    "policy": ("policyType", "sumInsured", "tenure", "startDate", "frequency"),
    "personal": ("fullName", "dob", "gender", "maritalStatus", "nationality", "tobacco"),
    "employment": ("occupation", "income", "employer", "medical"),
    "contact": ("email", "phone", "address", "cityState", "pincode"),
    "kyc": ("idType", "idNumber", "nomineeName", "nomineeRelation", "prevPolicy", "agree"),
}

FIELD_GUIDE_CORPUS = {
    "policyType": ("Select the insurance coverage category you want quoted.", "Health Insurance"),
    "sumInsured": ("Choose total coverage limit for your policy.", "₹10,00,000"),
    "tenure": ("Pick how many years this coverage remains active.", "3 Years"),
    "startDate": ("Choose your preferred policy start date.", "2026-12-15"),
    "frequency": ("Select payment schedule; annual billing saves 8%.", "Annual (Saves 8%)"),
    "fullName": ("Enter your full legal name as on ID.", "Dr. Evelyn Reed"),
    "dob": ("Provide your birth date for age-tier rating.", "1990-05-15"),
    "gender": ("Select gender as recorded on official documents.", "Female"),
    "maritalStatus": ("Optional marital status for household profiling.", "Single"),
    "nationality": ("Enter your country of citizenship.", "Indian"),
    "tobacco": ("Declare any tobacco use for accurate underwriting.", "No"),
    "occupation": ("Choose your primary employment category.", "Salaried Professional"),
    "income": ("Select your approximate gross annual income bracket.", "₹5L – ₹15L"),
    "employer": ("Optional name of your current organization.", "AuraGen Systems Lab"),
    "medical": ("List chronic conditions or enter None.", "None"),
    "email": ("Enter an active email for your demo receipt.", "evelyn.reed@example.com"),
    "phone": ("Provide a 10-digit mobile contact number.", "+91 98765 43210"),
    "address": ("Enter street, building, and locality details.", "742 Evergreen Terrace"),
    "cityState": ("Specify your city and state of residence.", "Dehradun, Uttarakhand"),
    "pincode": ("Enter your 6-digit numeric area postal code.", "248001"),
    "idType": ("Choose the official KYC document to reference.", "PAN Card"),
    "idNumber": ("Enter your demo KYC ID matching selected type.", "ABCDE1234F"),
    "nomineeName": ("Name the beneficiary for policy claim settlement.", "Arthur Reed"),
    "nomineeRelation": ("Select how the nominee relates to you.", "Parent"),
    "prevPolicy": ("Optional old policy number for NCB porting.", "POL-98234-OLD"),
    "agree": ("Check to confirm declared proposal details are accurate.", "Checked"),
}

UNIVERSAL_SCENARIOS = [
    ("hesitation", 74, {"pageType": "checkout", "title": "Express Checkout", "activeField": "couponCode"},
     "Need a hand with checkout?", "Take a moment to review your cart summary before applying a promo code.",
     ["Enter a promo code or leave blank to proceed", "Verify your delivery slot before payment"], "Continue Checkout"),
    ("rage_click", 88, {"pageType": "saas_onboarding", "title": "Workspace Setup", "activeField": "ssoDomain"},
     "Let us simplify Workspace Setup", "SSO domain configuration is optional during initial team onboarding.",
     ["Skip SSO now and configure it later in Settings", "Invite teammates using work email addresses"], "Skip Optional Step"),
    ("erratic_cursor", 82, {"pageType": "booking", "title": "Flight Reservation", "activeField": "seatSelect"},
     "Choosing seats made simpler", "Let us focus on standard cabin seats so you can confirm faster.",
     ["Filter to window or aisle seats with zero extra fee", "Confirm passenger names match travel IDs"], "Show Available Seats"),
    ("rapid_submit", 91, {"pageType": "dashboard", "title": "Report Export", "activeField": "dateRange"},
     "Ready to export your report?", "Large date ranges can take a moment to prepare.",
     ["Narrow the date range to speed up CSV generation", "Check active filters before downloading"], "Export Filtered View"),
    ("hesitation", 76, {"pageType": "healthcare_intake", "title": "Patient Intake", "activeField": "insuranceId"},
     "Let us simplify insurance details", "Your policy member ID is printed on the front of your health card.",
     ["Enter digits and letters without spaces", "Skip secondary coverage if not applicable"], "Continue Intake"),
    ("rage_click", 85, {"pageType": "banking_kyc", "title": "Account Verification", "activeField": "ifscCode"},
     "Verify bank branch code", "The 11-character IFSC code appears on your cheque leaf or passbook.",
     ["First 4 letters identify the bank", "Fifth character is always zero followed by 6 branch characters"], "Validate IFSC"),
    ("erratic_cursor", 80, {"pageType": "tax_filing", "title": "Deductions Summary", "activeField": "section80c"},
     "Focused tax deduction guide", "Group eligible investments under one clear summary.",
     ["Combine PF, PPF, and ELSS totals up to the limit", "Keep supporting receipts for your own records"], "Apply Guide"),
    ("rapid_submit", 89, {"pageType": "subscription_billing", "title": "Plan Upgrade", "activeField": "vatNumber"},
     "Check billing details first", "Complete the required billing country before confirming plan upgrade.",
     ["VAT ID is optional for personal accounts", "Review annual vs monthly cycle before confirming"], "Review Billing"),
]


def build_wizard_sample(
    section: str,
    trigger: str,
    score: int,
    active_field: str,
    error_fields: list[str] | None,
    include_telemetry: bool = False,
):
    sections = list(server.FORM_SECTIONS)
    incomplete = [s for s in sections if sections.index(s) >= sections.index(section)]
    ctx = {
        "formId": "insurance-proposal-v1",
        "mode": "wizard",
        "title": server.FORM_TITLE,
        "activeSection": section,
        "activeField": active_field,
        "sections": sections,
        "incompleteSections": incomplete,
    }
    if error_fields:
        ctx["errorFields"] = error_fields
    if include_telemetry:
        ctx["telemetry"] = {"idleSeconds": 9, "clickErrorRate": 0.25, "fieldSwitches": 4}

    ordered = [section] + [s for s in sections if s != section]
    sec_title = SECTION_TITLES.get(section, section.title())
    field_label = server.FORM_FIELDS.get(active_field, active_field)
    h2_tpl, p_tpl = TRIGGER_COPY[trigger]
    h2_text = h2_tpl.format(sec_title=sec_title)
    p_text = p_tpl.format(sec_title=sec_title, field_label=field_label)
    if error_fields:
        p_text += f" Please check the highlighted format for {field_label}."

    tips = SECTION_TIPS.get(section, ["Complete the required fields in this section"])
    tips_li = "".join(f"<li>{tip}</li>" for tip in tips)
    plan_spans = "".join(
        f'<span data-step-section="{sec}"'
        f' data-step-prompt="{server.DEFAULT_SECTION_PROMPTS.get(sec, f"Complete {sec}.")}"'
        + (f' data-step-optional="{server.DEFAULT_OPTIONAL_BY_SECTION[sec]}"' if sec in server.DEFAULT_OPTIONAL_BY_SECTION else "")
        + "></span>"
        for sec in ordered
    )
    html_out = (
        f'<div class="wizard-box">'
        f"<h2>{h2_text}</h2>"
        f"<p>{p_text}</p>"
        f'<div class="wizard-callout"><strong>Quick {sec_title} Tips</strong><ul class="wizard-checklist">{tips_li}</ul></div>'
        f'<div class="wizard-plan-data">{plan_spans}</div>'
        f'<form id="wizardForm" data-start-section="{section}">'
        f'<div id="wizardFields"></div><div id="wizardProgress"></div><div id="wizardStatus"></div>'
        f'<div class="wizard-actions">'
        f'<button type="button" class="btn-ghost" data-action="previous">Previous</button>'
        f'<button type="button" class="btn-primary" data-action="next">Next section</button>'
        f'<button type="button" class="btn-success" data-action="confirm">Confirm &amp; Finish</button>'
        f'<button type="button" class="btn-ghost" data-action="restore">Back to Full Form</button>'
        f"</div></form></div>"
    )
    assert server.validate_html(html_out, wizard_mode=True), f"Invalid wizard HTML for {section}/{trigger}"
    return {
        "messages": [
            {"role": "system", "content": server.build_wizard_prompt(server.FORM_TITLE, sections)},
            {"role": "user", "content": f"Trigger: {trigger} (Cognitive Load Score {score}/100). Non-PII DOM Context: {json.dumps(ctx, ensure_ascii=False)}"},
            {"role": "assistant", "content": html_out},
        ],
        "task": "wizard_ui",
        "section": section,
        "trigger": trigger,
    }


def build_universal_sample(trigger: str, score: int, ctx: dict, h2: str, p: str, tips: list[str], cta: str):
    tips_li = "".join(f"<li>{t}</li>" for t in tips)
    html_out = (
        f'<div class="auragen-assist-panel">'
        f"<h2>{h2}</h2><p>{p}</p>"
        f'<div class="wizard-callout"><strong>Quick Next Steps</strong><ul class="wizard-checklist">{tips_li}</ul></div>'
        f'<div class="wizard-actions">'
        f'<button type="button" class="btn-primary" data-action="apply">{cta}</button>'
        f'<button type="button" class="btn-ghost" data-action="dismiss">Dismiss</button>'
        f"</div></div>"
    )
    assert server.validate_html(html_out, wizard_mode=False), f"Invalid universal HTML for {ctx}"
    return {
        "messages": [
            {"role": "system", "content": server.UNIVERSAL_PROMPT},
            {"role": "user", "content": f"Trigger: {trigger} (Cognitive Load Score {score}/100). Non-PII DOM Context: {json.dumps(ctx, ensure_ascii=False)}"},
            {"role": "assistant", "content": html_out},
        ],
        "task": "universal_ui",
        "trigger": trigger,
    }


def build_field_guidance_samples():
    samples = []
    contexts = ["", "insurance proposal", "guided wizard", "mobile checkout"]
    for name, label in server.FORM_FIELDS.items():
        guide, example = FIELD_GUIDE_CORPUS.get(name, server.DEFAULT_FIELD_FALLBACKS.get(name, (f"Enter valid {label}.", "Standard input")))
        payload = json.dumps({"guide": guide, "example": example}, ensure_ascii=False)
        json.loads(payload)
        for ctx_page in contexts:
            ctx_note = f" on a '{ctx_page}' page" if ctx_page else ""
            samples.append({
                "messages": [
                    {"role": "system", "content": "Return compact valid JSON only for UI field guidance."},
                    {"role": "user", "content": f'Return JSON {{"guide": "max 10 words tip", "example": "max 5 words"}} for UI element "{label}" ({name}){ctx_note}.'},
                    {"role": "assistant", "content": payload},
                ],
                "task": "field_guidance",
                "field": name,
            })
    return samples


def generate_dataset(out_path: Path = OUT_PATH) -> int:
    records = []
    scores = {"hesitation": 74, "rage_click": 86, "erratic_cursor": 82, "rapid_submit": 92}
    error_variants = [None, "valueMissing", "patternMismatch", "typeMismatch"]

    # Dense coverage across all 5 sections x 4 triggers x all section fields
    for section in server.FORM_SECTIONS:
        sec_fields = SECTION_FIELDS.get(section, ("fullName",))
        for trigger, field in itertools.product(TRIGGER_COPY.keys(), sec_fields):
            err_kind = error_variants[(hash(f"{section}:{trigger}:{field}") % len(error_variants))]
            err = [f"{field}:{err_kind}"] if err_kind else None
            include_tel = err_kind in ("patternMismatch", "typeMismatch")
            records.append(build_wizard_sample(section, trigger, scores[trigger], field, err, include_telemetry=include_tel))
            # Alternate score/error pairing for robustness
            alt_err = [f"{field}:valueMissing"] if err is None else None
            records.append(build_wizard_sample(section, trigger, min(98, scores[trigger] + 4), field, alt_err, include_telemetry=not include_tel))

    for item in UNIVERSAL_SCENARIOS:
        records.append(build_universal_sample(*item))
        # Also vary cognitive load score slightly
        trig, sc, ctx, h2, p, tips, cta = item
        records.append(build_universal_sample(trig, min(99, sc + 5), {**ctx, "mode": "assist"}, h2, p, tips, cta))

    records.extend(build_field_guidance_samples())

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return len(records)


async def evaluate_ollama(model_name: str | None = None) -> int:
    """Live evaluation harness for the fine-tuned Ollama model against AuraGen's tasks."""
    import time

    if model_name:
        server.OLLAMA_MODEL = model_name
    if not await server.is_ollama_available(force=True):
        print(f"ERROR: Ollama is not reachable at {server.OLLAMA_BASE_URL}.")
        return 1

    print(f"Evaluating Ollama model '{server.OLLAMA_MODEL}' at {server.OLLAMA_BASE_URL}...")
    wizard_cases = [
        ("hesitation", 78, {"formId": "insurance-proposal-v1", "mode": "wizard", "activeSection": "contact", "activeField": "pincode", "errorFields": ["pincode:patternMismatch"], "sections": server.FORM_SECTIONS}),
        ("rage_click", 88, {"formId": "insurance-proposal-v1", "mode": "wizard", "activeSection": "employment", "activeField": "medical", "sections": server.FORM_SECTIONS}),
        ("erratic_cursor", 84, {"formId": "insurance-proposal-v1", "mode": "wizard", "activeSection": "kyc", "activeField": "idNumber", "sections": server.FORM_SECTIONS}),
    ]
    passed = 0
    total = len(wizard_cases) + 2

    for trig, score, ctx in wizard_cases:
        t0 = time.perf_counter()
        prompt = f"Trigger: {trig} (Cognitive Load Score {score}/100). Non-PII DOM Context: {json.dumps(ctx, ensure_ascii=False)}"
        raw = await server.ask_ollama(prompt, system=server.build_wizard_prompt(server.FORM_TITLE, server.FORM_SECTIONS), timeout=150.0)
        markup = server.strip_code_fence(raw or "")
        ok_case = server.validate_html(markup, wizard_mode=True) and f'data-start-section="{ctx["activeSection"]}"' in markup
        passed += int(ok_case)
        print(f"  [Wizard {trig}/{ctx['activeSection']}] ok={ok_case} latency={(time.perf_counter() - t0) * 1000:.0f}ms len={len(markup)}", flush=True)

    t0 = time.perf_counter()
    u_raw = await server.ask_ollama('Trigger: hesitation (Cognitive Load Score 75/100). Non-PII DOM Context: {"pageType": "checkout", "title": "Express Checkout", "activeField": "couponCode"}', system=server.UNIVERSAL_PROMPT, timeout=90.0)
    u_ok = server.validate_html(server.strip_code_fence(u_raw or ""), wizard_mode=False)
    passed += int(u_ok)
    print(f"  [Universal UI] valid={u_ok} latency={(time.perf_counter() - t0) * 1000:.0f}ms", flush=True)

    t0 = time.perf_counter()
    g_raw = await server.ask_ollama('Return JSON {"guide": "max 10 words tip", "example": "max 5 words"} for UI element "Postal PIN Code" (pincode).', json_mode=True, timeout=60.0)
    try:
        parsed = server.parse_json(g_raw or "")
        g_ok = bool(parsed.get("guide") and parsed.get("example"))
    except Exception:
        parsed, g_ok = {}, False
    passed += int(g_ok)
    print(f"  [Field Guidance JSON] valid={g_ok} latency={(time.perf_counter() - t0) * 1000:.0f}ms output={parsed}", flush=True)
    print(f"Result: {passed}/{total} passed")
    return 0 if passed == total else 1


if __name__ == "__main__":
    import argparse
    import asyncio

    parser = argparse.ArgumentParser(description="Generate AuraGen SFT dataset or evaluate live Ollama model.")
    parser.add_argument("--eval", nargs="?", const="auragen-ui", default=None, metavar="MODEL", help="Evaluate live Ollama model.")
    args = parser.parse_args()
    if args.eval is not None:
        raise SystemExit(asyncio.run(evaluate_ollama(args.eval)))
    count = generate_dataset()
    print(f"Generated {count} AST/JSON-verified AuraGen SFT examples at {OUT_PATH}")
