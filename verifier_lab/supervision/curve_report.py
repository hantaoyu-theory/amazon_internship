"""Generate the self-contained learning-curve viewer and its two CSV files."""

import json
from pathlib import Path

from . import curve_data


def build():
    dev, train = curve_data.main()

    # A reader needs only this HTML file. The CSV files retain full precision.
    def compact(rows):
        return [
            {
                k: (round(v, 10) if isinstance(v, float) else v)
                for k, v in r.items()
                if v is not None
                and k
                not in (
                    "stage_flops",
                    "total_stage_flops",
                    "first_loss",
                    "active_loss",
                    "token_pooled_loss",
                )
            }
            for r in rows
            if r["source"] != "original" or "count" in r
        ]

    template = Path(__file__).with_name("curve_report.html").read_text()
    payload = json.dumps(
        [compact(dev), compact(train)], separators=(",", ":"), allow_nan=False
    )
    dest = curve_data.DEST / "index.html"
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(template.replace("/*DATA*/", payload))
    tmp.replace(dest)
    print(dest)


if __name__ == "__main__":
    build()
