import io
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import mm
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

def dataframe_to_csv_bytes(df: pd.DataFrame):
    return df.to_csv(index=False).encode("utf-8")

def customer_pdf_bytes(customer_id, probability, risk, recommendations, explanation=None):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=18*mm, bottomMargin=18*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="SmallMuted", parent=styles["Normal"], textColor=colors.HexColor("#64748b"), fontSize=9))
    story = [Paragraph("Customer Churn Risk Report", styles["Title"]), Spacer(1, 5*mm),
             Paragraph(f"Customer reference: {str(customer_id)}", styles["Normal"]),
             Paragraph(f"Estimated churn probability: <b>{float(probability):.1%}</b>", styles["Normal"]),
             Paragraph(f"Risk category: <b>{risk}</b>", styles["Normal"]), Spacer(1, 6*mm),
             Paragraph("Suggested retention actions", styles["Heading2"])]
    for item in recommendations:
        story.append(Paragraph("• " + str(item), styles["Normal"]))
        story.append(Spacer(1, 2*mm))
    if explanation is not None and not explanation.empty:
        story += [Spacer(1, 4*mm), Paragraph("Model explanation", styles["Heading2"])]
        data = [["Feature", "Contribution"]]
        for _, r in explanation.head(8).iterrows():
            data.append([str(r["Feature"]), f"{float(r['Contribution']):.5f}"])
        table = Table(data, colWidths=[115*mm, 45*mm], repeatRows=1)
        table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#eaf2ff")),("TEXTCOLOR",(0,0),(-1,0),colors.HexColor("#173b75")),("GRID",(0,0),(-1,-1),.4,colors.HexColor("#dbe3ef")),("PADDING",(0,0),(-1,-1),7)]))
        story.append(table)
    story += [Spacer(1, 8*mm), Paragraph("Educational decision-support output. Validate predictions and recommendations before taking customer actions. This report is not a guarantee of future behaviour.", styles["SmallMuted"])]
    doc.build(story)
    return buffer.getvalue()
