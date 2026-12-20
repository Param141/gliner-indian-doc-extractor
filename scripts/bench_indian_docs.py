"""End-to-end CPU benchmark: structured extraction from synthetic Indian invoice / KYC text.

Measures, in a single fresh process:
  * cold start  = `import gliner2` + `AutoExtractor.from_pretrained` (weights already in the
                  local HF cache, so no download time) + first `extract_json` call
  * warm latency = per-document `extract_json` wall-clock after warm-up, repeated N times
  * accuracy    = field-level match against hand-written gold labels

All documents are synthetic. GSTIN/PAN/Aadhaar values are format-shaped placeholders, not
real identifiers.

Usage:
    python scripts/bench_indian_docs.py --model fastino/gliner2.5-base-v1 --repeats 5
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import statistics
import time

T_PROCESS_START = time.perf_counter()

INVOICE_SCHEMA = {
    "invoice": [
        "vendor_name::str::Name of the seller / supplier company issuing the invoice",
        "vendor_gstin::str::15-character GSTIN of the seller",
        "buyer_name::str::Name of the buyer / customer company billed",
        "invoice_number::str::Invoice number",
        "invoice_date::str::Date the invoice was issued",
        "total_amount::str::Grand total amount payable including tax",
    ],
    "line_item": [
        "description::str::Goods or service description of one invoice line",
        "quantity::str::Quantity of the line item",
        "amount::str::Taxable amount of the line item",
    ],
}

KYC_SCHEMA = {
    "kyc": [
        "full_name::str::Full name of the customer",
        "pan::str::10-character PAN (Permanent Account Number)",
        "aadhaar::str::Aadhaar number (may be masked)",
        "date_of_birth::str::Date of birth",
        "mobile::str::Mobile phone number",
        "address::str::Residential address",
    ],
}

DOCS = [
    {
        "id": "inv-01",
        "type": "invoice",
        "text": (
            "TAX INVOICE\n"
            "Shree Ganesh Traders Pvt. Ltd., 14 MG Road, Pune, Maharashtra 411001\n"
            "GSTIN: 27AABCS1234F1Z5\n"
            "Invoice No: SGT/2024-25/0412   Invoice Date: 15-03-2025\n"
            "Bill To: Kaveri Foods LLP, Bengaluru, GSTIN 29AAKFK5678L1Z2\n"
            "1. Basmati Rice 25kg bag  Qty 40  Rate 1,850.00  Amount 74,000.00\n"
            "2. Toor Dal 1kg pouch  Qty 200  Rate 142.00  Amount 28,400.00\n"
            "IGST @5%: 5,120.00\n"
            "Grand Total: Rs. 1,07,520.00"
        ),
        "gold": {
            "vendor_name": "Shree Ganesh Traders Pvt. Ltd.",
            "vendor_gstin": "27AABCS1234F1Z5",
            "buyer_name": "Kaveri Foods LLP",
            "invoice_number": "SGT/2024-25/0412",
            "invoice_date": "15-03-2025",
            "total_amount": "1,07,520.00",
            "line_items": [
                {"description": "Basmati Rice 25kg bag", "quantity": "40", "amount": "74,000.00"},
                {"description": "Toor Dal 1kg pouch", "quantity": "200", "amount": "28,400.00"},
            ],
        },
    },
    {
        "id": "inv-02",
        "type": "invoice",
        "text": (
            "Invoice from Nilgiri Tech Solutions, Chennai (GSTIN 33AAFCN9087K1ZQ) to "
            "Arora Textiles, Ludhiana. Invoice number NTS-00987 dated 02/01/2025. "
            "Services: Annual software maintenance - 1 unit - Rs 60,000; "
            "Cloud hosting (12 months) - 12 units - Rs 36,000. "
            "CGST 9% Rs 8,640, SGST 9% Rs 8,640. Total payable: INR 1,13,280."
        ),
        "gold": {
            "vendor_name": "Nilgiri Tech Solutions",
            "vendor_gstin": "33AAFCN9087K1ZQ",
            "buyer_name": "Arora Textiles",
            "invoice_number": "NTS-00987",
            "invoice_date": "02/01/2025",
            "total_amount": "1,13,280",
            "line_items": [
                {"description": "Annual software maintenance", "quantity": "1", "amount": "60,000"},
                {"description": "Cloud hosting", "quantity": "12", "amount": "36,000"},
            ],
        },
    },
    {
        "id": "inv-03",
        "type": "invoice",
        "text": (
            "BHARAT ELECTRICALS\n"
            "Plot 22, Sector 18, Gurugram, Haryana | GSTIN: 06AAGFB4321C1ZX\n"
            "Tax Invoice # BE/1123   Date: 28 Feb 2025\n"
            "Customer: Mehta Constructions Pvt Ltd, Jaipur\n"
            "LED Panel Light 18W x 150 = 67,500.00\n"
            "Copper Wire 2.5 sq mm (90m coil) x 30 = 54,000.00\n"
            "MCB 32A Double Pole x 60 = 21,600.00\n"
            "IGST 18% = 25,758.00\n"
            "Invoice Total: \u20b9 1,68,858.00"
        ),
        "gold": {
            "vendor_name": "BHARAT ELECTRICALS",
            "vendor_gstin": "06AAGFB4321C1ZX",
            "buyer_name": "Mehta Constructions Pvt Ltd",
            "invoice_number": "BE/1123",
            "invoice_date": "28 Feb 2025",
            "total_amount": "1,68,858.00",
            "line_items": [
                {"description": "LED Panel Light 18W", "quantity": "150", "amount": "67,500.00"},
                {"description": "Copper Wire 2.5 sq mm (90m coil)", "quantity": "30", "amount": "54,000.00"},
                {"description": "MCB 32A Double Pole", "quantity": "60", "amount": "21,600.00"},
            ],
        },
    },
    {
        "id": "kyc-01",
        "type": "kyc",
        "text": (
            "KYC Application Form - Savings Account\n"
            "Name of Applicant: Priya Ramesh Iyer\n"
            "Date of Birth: 12/08/1991\n"
            "PAN: BQRPI4821K\n"
            "Aadhaar No.: XXXX XXXX 7342\n"
            "Mobile: +91 98450 12345\n"
            "Address: Flat 3B, Lakeview Apartments, 5th Cross, Indiranagar, Bengaluru 560038"
        ),
        "gold": {
            "full_name": "Priya Ramesh Iyer",
            "pan": "BQRPI4821K",
            "aadhaar": "XXXX XXXX 7342",
            "date_of_birth": "12/08/1991",
            "mobile": "+91 98450 12345",
            "address": "Flat 3B, Lakeview Apartments, 5th Cross, Indiranagar, Bengaluru 560038",
        },
    },
    {
        "id": "kyc-02",
        "type": "kyc",
        "text": (
            "Customer Mohammed Arif Khan (DOB 03-11-1985) submitted PAN AKLPK7710M and "
            "Aadhaar 4521 8890 1276 for re-KYC. Registered mobile 9811022334. "
            "Current address: H.No. 7-1-45, Ameerpet, Hyderabad, Telangana 500016."
        ),
        "gold": {
            "full_name": "Mohammed Arif Khan",
            "pan": "AKLPK7710M",
            "aadhaar": "4521 8890 1276",
            "date_of_birth": "03-11-1985",
            "mobile": "9811022334",
            "address": "H.No. 7-1-45, Ameerpet, Hyderabad, Telangana 500016",
        },
    },
]


def norm(value) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        value = value[0] if value else ""
    if isinstance(value, dict):
        value = value.get("text", "")
    return re.sub(r"[^0-9a-z]", "", str(value).lower())


def strict(pred, gold) -> bool:
    return norm(pred) == norm(gold) != ""


def lenient(pred, gold) -> bool:
    p, g = norm(pred), norm(gold)
    return bool(p) and bool(g) and (p in g or g in p)


def flatten(result: dict, doc_type: str) -> dict:
    if doc_type == "invoice":
        header = (result.get("invoice") or [{}])[0] or {}
        out = dict(header)
        out["line_items"] = result.get("line_item") or []
        return out
    return (result.get("kyc") or [{}])[0] or {}


def score(pred: dict, gold: dict) -> list[tuple[str, bool, bool]]:
    rows = []
    for field, gval in gold.items():
        if field == "line_items":
            continue
        rows.append((field, strict(pred.get(field), gval), lenient(pred.get(field), gval)))
    for i, gitem in enumerate(gold.get("line_items", [])):
        # Best-matching predicted line item by description (lenient), then score its fields.
        match = next(
            (p for p in pred.get("line_items", []) if lenient(p.get("description"), gitem["description"])),
            {},
        )
        for field, gval in gitem.items():
            rows.append(
                (f"line_items[{i}].{field}", strict(match.get(field), gval), lenient(match.get(field), gval))
            )
    return rows


def pct(xs, q):
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="fastino/gliner2.5-base-v1")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    t = time.perf_counter()
    import torch

    from gliner2 import AutoExtractor

    t_import = time.perf_counter() - t

    t = time.perf_counter()
    model = AutoExtractor.from_pretrained(args.model, map_location="cpu")
    t_load = time.perf_counter() - t

    schemas = {"invoice": INVOICE_SCHEMA, "kyc": KYC_SCHEMA}

    t = time.perf_counter()
    model.extract_json(DOCS[0]["text"], schemas[DOCS[0]["type"]])
    t_first = time.perf_counter() - t
    t_cold_total = time.perf_counter() - T_PROCESS_START

    # Warm-up each schema once more, then time.
    for d in DOCS:
        model.extract_json(d["text"], schemas[d["type"]])

    per_doc = {}
    outputs = {}
    for d in DOCS:
        times = []
        for _ in range(args.repeats):
            t = time.perf_counter()
            res = model.extract_json(d["text"], schemas[d["type"]])
            times.append((time.perf_counter() - t) * 1000)
        per_doc[d["id"]] = times
        outputs[d["id"]] = res

    all_rows = []
    print("\n=== Extracted output vs gold ===")
    for d in DOCS:
        pred = flatten(outputs[d["id"]], d["type"])
        rows = score(pred, d["gold"])
        all_rows.extend((d["type"], *r) for r in rows)
        print(f"\n[{d['id']}] raw: {json.dumps(outputs[d['id']], ensure_ascii=False)}")
        for field, s, l in rows:
            mark = "OK " if s else ("~  " if l else "MISS")
            print(f"   {mark} {field}")

    def acc(filter_fn):
        sel = [r for r in all_rows if filter_fn(r)]
        n = len(sel)
        return n, sum(r[2] for r in sel), sum(r[3] for r in sel)

    all_warm = [x for v in per_doc.values() for x in v]
    summary = {
        "model": args.model,
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "python": platform.python_version(),
        "cpu": platform.processor() or platform.machine(),
        "cold_import_s": round(t_import, 3),
        "cold_load_s": round(t_load, 3),
        "cold_first_infer_ms": round(t_first * 1000, 1),
        "cold_total_s": round(t_cold_total, 3),
        "warm_per_doc_ms": {
            k: {"median": round(statistics.median(v), 1), "min": round(min(v), 1), "max": round(max(v), 1)}
            for k, v in per_doc.items()
        },
        "warm_all_median_ms": round(statistics.median(all_warm), 1),
        "warm_all_p95_ms": round(pct(all_warm, 0.95), 1),
        "warm_all_mean_ms": round(statistics.mean(all_warm), 1),
        "repeats": args.repeats,
        "accuracy": {},
    }
    groups = {
        "invoice header fields": lambda r: r[0] == "invoice" and not r[1].startswith("line_items"),
        "invoice line-item fields": lambda r: r[1].startswith("line_items"),
        "KYC fields": lambda r: r[0] == "kyc",
        "ALL fields": lambda r: True,
    }
    for name, fn in groups.items():
        n, s, l = acc(fn)
        summary["accuracy"][name] = {"n": n, "strict": s, "lenient": l}

    print("\n=== Summary ===")
    print(json.dumps(summary, indent=2))
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump({"summary": summary, "outputs": outputs}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
