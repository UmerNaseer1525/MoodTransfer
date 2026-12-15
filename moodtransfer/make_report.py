"""Build the submission PDF from results/metrics.json and the contact sheets."""

import json
import os

from reportlab.lib.colors import HexColor, white
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    ListFlowable,
    ListItem,
    Flowable,
)

from moodtransfer.paths import RESULTS_DIR, ROOT

pdfmetrics.registerFont(TTFont("Arial", r"C:\Windows\Fonts\arial.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Bold", r"C:\Windows\Fonts\arialbd.ttf"))
pdfmetrics.registerFont(TTFont("Arial-Italic", r"C:\Windows\Fonts\ariali.ttf"))
pdfmetrics.registerFontFamily("Arial", normal="Arial", bold="Arial-Bold", italic="Arial-Italic")

NAVY = HexColor("#1B3A4B")
TEAL = HexColor("#1F6A64")
INK = HexColor("#1C2429")
RULE = HexColor("#D3DDE3")
ZEBRA = HexColor("#F3F7F8")
PAGE_W, PAGE_H = A4
LEFT = 16 * mm
RIGHT = 16 * mm
CONTENT_W = PAGE_W - LEFT - RIGHT
OUT = os.path.join(ROOT, "Mood-Transfer-Report.pdf")


def styles():
    return {
        "kicker": ParagraphStyle("kicker", fontName="Arial", fontSize=8.5, leading=11, textColor=TEAL, spaceAfter=2),
        "title": ParagraphStyle("title", fontName="Arial-Bold", fontSize=16, leading=20, textColor=NAVY, spaceAfter=4),
        "body": ParagraphStyle("body", fontName="Arial", fontSize=10, leading=13.2, textColor=INK, spaceAfter=6),
        "h1": ParagraphStyle("h1", fontName="Arial-Bold", fontSize=12, leading=15, textColor=NAVY, spaceBefore=8, spaceAfter=3),
        "th": ParagraphStyle("th", fontName="Arial-Bold", fontSize=8, leading=10, textColor=white),
        "td": ParagraphStyle("td", fontName="Arial", fontSize=8, leading=10.4, textColor=INK),
        "cap": ParagraphStyle("cap", fontName="Arial-Italic", fontSize=8, leading=10.5, textColor=HexColor("#3E5160"), spaceBefore=2, spaceAfter=8),
        "bullet": ParagraphStyle("bullet", fontName="Arial", fontSize=10, leading=13, textColor=INK),
    }


S = styles()


def P(text, style="body"):
    return Paragraph(text, S[style])


class Heading(Flowable):
    """Section title plus a rule. wrap() returns the real height."""

    def __init__(self, text):
        super().__init__()
        self.para = Paragraph(text, S["h1"])
        self.keepWithNext = True

    def wrap(self, aw, ah):
        width, height = self.para.wrap(aw, ah)
        self.width = width
        self.height = height + 7
        return width, self.height

    def draw(self):
        self.para.drawOn(self.canv, 0, 6)
        self.canv.setStrokeColor(TEAL)
        self.canv.setLineWidth(0.6)
        self.canv.line(0, 2, self.width, 2)


def heading(text):
    return Heading(text)


def bullets(items):
    flow = [ListItem(P(item, "bullet"), leftIndent=10) for item in items]
    return ListFlowable(flow, bulletType="bullet", start="•", leftIndent=14, bulletFontName="Arial", bulletFontSize=9, spaceAfter=6)


def table(headers, rows, widths):
    data = [[P(h, "th") for h in headers]]
    for row in rows:
        data.append([P(str(cell), "td") for cell in row])
    tbl = Table(data, colWidths=widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("GRID", (0, 0), (-1, -1), 0.3, RULE),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    for i in range(1, len(data)):
        cmds.append(("BACKGROUND", (0, i), (-1, i), ZEBRA if i % 2 == 0 else white))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def figure(path, caption):
    if not os.path.exists(path):
        return [P(f"Figure missing: {os.path.basename(path)}")]
    from PIL import Image as PILImage

    with PILImage.open(path) as im:
        w, h = im.size
    height = CONTENT_W * h / w
    if height > 150 * mm:
        height = 150 * mm
        width = height * w / h
    else:
        width = CONTENT_W
    return [Image(path, width=width, height=height), P(caption, "cap")]


def fmt(metrics, key):
    names = {"identity": "Unchanged", "reinhard": "Reinhard", "ours": "SVM-T"}
    row = metrics[key]
    return [
        names.get(key, key),
        f"{row['psnr']:.2f}",
        f"{row['ssim']:.3f}",
        f"{row['delta_e']:.2f}",
        f"{row['hp_mae']:.3f}",
        f"{row['ssim_L']:.3f}",
    ]


def decorate(canvas, doc):
    canvas.saveState()
    canvas.setFillColor(NAVY)
    canvas.rect(0, PAGE_H - 24, PAGE_W, 24, fill=1, stroke=0)
    canvas.setFillColor(TEAL)
    canvas.rect(0, PAGE_H - 27, PAGE_W, 3, fill=1, stroke=0)
    canvas.setFillColor(white)
    canvas.setFont("Arial", 8)
    canvas.drawString(LEFT, PAGE_H - 16, "Digital Image Processing")
    canvas.drawRightString(PAGE_W - RIGHT, PAGE_H - 16, "Project report")
    canvas.setFillColor(NAVY)
    canvas.rect(0, 0, PAGE_W, 26, fill=1, stroke=0)
    canvas.setFillColor(TEAL)
    canvas.rect(0, 26, PAGE_W, 2.5, fill=1, stroke=0)
    canvas.setFillColor(white)
    canvas.setFont("Arial", 8)
    canvas.drawString(LEFT, 10, "Spatially Varying Mood Transfer")
    canvas.drawRightString(PAGE_W - RIGHT, 10, str(doc.page))
    canvas.restoreState()


def main():
    metrics_path = os.path.join(RESULTS_DIR, "metrics.json")
    with open(metrics_path, "r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    ours = metrics["ours"]
    rein = metrics["reinhard"]
    story = []
    story.append(P("COURSE PROJECT REPORT", "kicker"))
    story.append(P("Controllable Photorealistic Mood Transfer", "title"))
    story.append(P(
        "Write the group names and roll numbers on the cover page of the proposal, "
        "or on the first page of the printed report, before you submit."
    ))
    story.append(heading("1.  What this system does"))
    story.append(P(
        "The program takes a content photograph and a reference photograph. It produces a new image "
        "with the content's objects and edges, and with the reference's atmosphere: white balance, "
        "contrast, saturation, and a split between shadow color and highlight color. A strength control "
        "runs from the original photo to the full mood."
    ))
    story.append(heading("2.  What is reused"))
    story.append(bullets([
        "VGG-19, ImageNet weights, frozen, features taken at relu4_1 (Simonyan and Zisserman; torchvision). Only the pooled mean and standard deviation are used, as a description of the reference.",
        "Reinhard-style global transfer of Lab mean and standard deviation, as the photographic baseline.",
        "A short Gatys optimization (content loss plus Gram-matrix style loss) as the painterly baseline.",
    ]))
    story.append(heading("3.  What we added"))
    story.append(bullets([
        "A shadow and highlight Lab match. Dark pixels and bright pixels of the reference are summarized separately. Those two colors are blended with the content photo's own lightness, so a shadow can take one cast and a highlight another. This is the spatial version of Reinhard's single global match.",
        "A small residual network on top of that match. It reads the pooled VGG-19 features and the reference Lab colors, and predicts an extra shadow gain, highlight gain, and bias. A new network starts at zero, so training begins from the closed-form match.",
        "A detail lock: lightness is split into a smooth base and a fine residual. The base may take the new mood. The residual is copied from the content photo.",
        "A strength input. At 0 the content photo is returned. At 1 the full mood is used.",
        "Self-supervised pairs. A random mood operator (white balance, contrast, saturation, shadow/highlight split, vignette) is applied to two different photographs. One is the reference and the other, after the same operator, is the training target.",
    ]))
    story.append(P(
        "The figures use the shadow/highlight match. The residual in the submitted checkpoint is still zero. "
        "A 400-step training run on these 28 photographs did not bring the loss down (Figure 4): a reference "
        "photo's color mixes the scene with the grade, and this set is too small to separate them. The match "
        "does not need that separation."
    ))
    story.append(heading("4.  Held-out numbers"))
    story.append(P(
        f"Scores are the mean over {metrics['n_pairs']} pairs. The photographs were held out of training. "
        f"Each pair uses a new random mood. The target is the content photo with that mood applied. "
        f"Images are {metrics['image_size']} pixels on the long side. PSNR and SSIM compare the output "
        "with that target. Delta E is the mean CIE76 distance to the target. hp_mae is the error of "
        "fine lightness against the content photo (lower means the original edges stayed). ssim_L compares "
        "lightness structure with the content photo."
    ))
    headers = ["Method", "PSNR", "SSIM", "Delta E", "hp_mae", "ssim_L"]
    rows = [fmt(metrics, "identity"), fmt(metrics, "reinhard"), fmt(metrics, "ours")]
    story.append(table(headers, rows, [28 * mm, 22 * mm, 22 * mm, 24 * mm, 24 * mm, 22 * mm]))
    story.append(Spacer(1, 6))
    ident = metrics["identity"]
    story.append(P(
        f"SVM-T reaches {ours['psnr']:.2f} dB PSNR and Delta E {ours['delta_e']:.2f}. "
        f"Reinhard reaches {rein['psnr']:.2f} dB and Delta E {rein['delta_e']:.2f}. "
        f"Leaving the photo unchanged scores {ident['psnr']:.2f} dB, because several of the random grades "
        f"are mild and a strong shift costs pixels when it is not exact. "
        f"Fine-lightness error against the content photo is {ours['hp_mae']:.3f} for SVM-T and "
        f"{rein['hp_mae']:.3f} for Reinhard. That gap is the detail lock: Reinhard repaints edges, SVM-T keeps them."
    ))
    if "gatys" in metrics:
        g = metrics["gatys"]
        story.append(P(
            f"On {metrics['gatys_pairs']} of those pairs, Gatys style transfer reached PSNR {g['psnr']:.2f} dB, Delta E {g['delta_e']:.2f}, and "
            f"fine-lightness error {g['hp_mae']:.3f}. The contact sheet shows the painterly texture "
            "that optimization adds, which the detail lock is there to avoid."
        ))
    story.append(heading("5.  Figures"))
    story.extend(figure(
        os.path.join(RESULTS_DIR, "montage_synthetic.png"),
        "Figure 1. Held-out synthetic moods. Target is the content photo under the reference mood. "
        "SVM-T is the shadow/highlight Lab match. Reinhard is the global Lab baseline.",
    ))
    story.extend(figure(
        os.path.join(RESULTS_DIR, "montage_presets.png"),
        "Figure 2. Fixed demo moods (warm sunset, cool shade, vivid, fog) on held-out photographs. "
        "These grades are not the training targets of these content photos.",
    ))
    story.extend(figure(
        os.path.join(RESULTS_DIR, "montage_gatys.png"),
        "Figure 3. Gatys neural style transfer beside SVM-T on the same pairs.",
    ))
    story.extend(figure(
        os.path.join(RESULTS_DIR, "training_loss.png"),
        "Figure 4. Residual training loss on the 28-photo set. It does not descend, which is why the submitted checkpoint leaves the residual at zero.",
    ))
    story.append(heading("6.  How to run"))
    story.append(P(
        "From the MoodTransfer folder, run run_demo.bat. That window is only the demo: choose a content "
        "photo and a reference, move the strength slider, and save the result. The Reinhard comparison "
        "is a separate window, run_compare.bat. The virtual environment and the VGG file live in that "
        "folder. Retraining is train.py. New scores are evaluate.py, and this PDF is make_report.py."
    ))
    story.append(heading("7.  Limits"))
    story.append(P(
        "The mood operators are color grades and smooth illumination, so a full day-to-night change "
        "with new light sources is outside what the training signal can teach. The photograph set is "
        "the small OpenCV sample collection, so a reference that looks nothing like those photos can "
        "still miss the grade. Skin can pick up a strong reference cast; the strength slider is the "
        "control for that. Gatys remains the example of texture transfer. SVM-T is the photographic path."
    ))

    doc = SimpleDocTemplate(
        OUT, pagesize=A4, leftMargin=LEFT, rightMargin=RIGHT, topMargin=16 * mm, bottomMargin=14 * mm,
        title="Spatially Varying Mood Transfer — Project Report",
    )
    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    print(OUT)


if __name__ == "__main__":
    main()
