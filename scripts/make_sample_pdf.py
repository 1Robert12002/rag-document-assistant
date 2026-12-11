"""Generate a small fictional product manual to demo and test the assistant.

Usage: python scripts/make_sample_pdf.py samples/tx200-manual.pdf
"""

import sys
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

PAGES = [
    (
        "TX-200 Smart Thermostat: User Manual",
        [
            "This manual covers installation, operation and maintenance of the TX-200 smart "
            "thermostat. The TX-200 is a fictional device created to demonstrate document "
            "question answering.",
            "Read the safety instructions on page 2 before installing the device.",
        ],
    ),
    (
        "1. Safety instructions",
        [
            "Disconnect power at the circuit breaker before installing or removing the thermostat.",
            "The TX-200 is rated for 24 V AC low-voltage systems only. Do not connect it to "
            "120 V or 230 V line-voltage heaters.",
            "Operating temperature range: 0 °C to 40 °C. "
            "Storage temperature range: -20 °C to 60 °C.",
        ],
    ),
    (
        "2. Technical specifications",
        [
            "Supply voltage: 24 V AC (18 to 30 V AC), 50/60 Hz. Power consumption: 1.2 W typical.",
            "Wireless: Wi-Fi 802.11 b/g/n, 2.4 GHz only. Bluetooth Low Energy 5.0 for setup.",
            "Temperature sensor accuracy: ±0.3 °C between 10 °C and 30 °C.",
            "Display: 3.5 inch colour touchscreen, 480 × 320 pixels.",
            "Dimensions: 98 × 98 × 24 mm. Weight: 165 g.",
        ],
    ),
    (
        "3. Operation",
        [
            "Tap the screen to wake the display. Swipe up to raise the target temperature and "
            "swipe down to lower it in 0.5 °C steps.",
            "Eco mode lowers the target temperature by 3 °C while nobody is home. Enable it in "
            "Settings > Energy > Eco mode.",
            "The holiday schedule holds a fixed temperature of 12 °C "
            "until the return date you set.",
        ],
    ),
    (
        "4. Troubleshooting and reset",
        [
            "Error E1 means the temperature sensor failed. Contact support for a replacement.",
            "Error E4 means the device lost Wi-Fi. Check that the router broadcasts on 2.4 GHz.",
            "Factory reset: hold the side button for 10 seconds until the display shows RESET, "
            "then release it. All schedules and Wi-Fi settings are erased.",
            "Warranty: 2 years from the date of purchase. Keep the receipt.",
        ],
    ),
]


def build(path: Path) -> Path:
    styles = getSampleStyleSheet()
    story = []
    for i, (title, paras) in enumerate(PAGES):
        story.append(Paragraph(title, styles["Heading1"]))
        story.append(Spacer(1, 12))
        story.extend(Paragraph(p, styles["BodyText"]) for p in paras)
        if i < len(PAGES) - 1:
            story.append(PageBreak())
    path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(path), pagesize=A4, title="TX-200 User Manual").build(story)
    return path


if __name__ == "__main__":
    out = build(Path(sys.argv[1] if len(sys.argv) > 1 else "samples/tx200-manual.pdf"))
    print(f"Wrote {out}")
