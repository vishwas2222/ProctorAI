import sqlite3
import json
import pandas as pd
from datetime import datetime
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.lib.units import inch

DATABASE_FILE = 'proctoring_data.db'

def generate_report(student_id, output_filename):
    """Queries the database and generates a PDF report for a given student."""
    
    # 1. Fetch Data from Database
    conn = sqlite3.connect(DATABASE_FILE)
    query = f"SELECT * FROM events WHERE student_id = '{student_id}' ORDER BY timestamp ASC"
    df = pd.read_sql_query(query, conn)
    conn.close()

    if df.empty:
        print(f"No data found for student {student_id}")
        return None

    # 2. Process and Summarize Data
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df['metrics'] = df['metrics'].apply(json.loads)
    df['alerts'] = df['alerts'].apply(json.loads)
    
    final_score = df['integrity_score'].iloc[-1]
    start_time = df['timestamp'].iloc[0].strftime('%Y-%m-%d %H:%M:%S')
    end_time = df['timestamp'].iloc[-1].strftime('%Y-%m-%d %H:%M:%S')
    
    alert_events = df[df['alerts'].apply(len) > 0]
    total_alerts = len(alert_events)
    
    df['emotion'] = df['metrics'].apply(lambda x: x.get('emotion', 'N/A'))
    emotion_summary = df['emotion'].value_counts(normalize=True).mul(100).round(1).to_dict()

    # 3. Build the PDF Document
    doc = SimpleDocTemplate(output_filename, pagesize=letter)
    styles = getSampleStyleSheet()
    story = []

    # Title
    story.append(Paragraph("Proctoring Session Integrity Report", styles['h1']))
    story.append(Spacer(1, 0.2 * inch))

    # Summary Table
    summary_data = [
        ['Student ID:', student_id],
        ['Exam Start Time:', start_time],
        ['Exam End Time:', end_time],
        ['Final Integrity Score:', f"{final_score} / 100"],
        ['Total Alert Events:', str(total_alerts)],
    ]
    summary_table = Table(summary_data, hAlign='LEFT', colWidths=[1.5 * inch, 4 * inch])
    summary_table.setStyle(TableStyle([
        ('FONTNAME', (0, 0), (-1, -1), 'Helvetica-Bold'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('BACKGROUND', (0, 0), (-1, -1), colors.whitesmoke),
        ('GRID', (0, 0), (-1, -1), 1, colors.lightgrey)
    ]))
    story.append(summary_table)
    story.append(Spacer(1, 0.3 * inch))

    # Emotion Analysis Section
    story.append(Paragraph("Emotion Distribution", styles['h2']))
    emotion_str = ", ".join([f"{k}: {v}%" for k, v in emotion_summary.items()])
    story.append(Paragraph(emotion_str, styles['BodyText']))
    story.append(Spacer(1, 0.3 * inch))

    # Detailed Alert Log
    story.append(Paragraph("Critical Alert Timeline", styles['h2']))
    if not alert_events.empty:
        log_data = [['Time', 'Alerts Triggered', 'Score']]
        for _, row in alert_events.iterrows():
            time_str = row['timestamp'].strftime('%H:%M:%S')
            alerts_str = ", ".join(row['alerts'])
            score_str = str(row['integrity_score'])
            log_data.append([time_str, Paragraph(alerts_str, styles['BodyText']), score_str])
        
        log_table = Table(log_data, colWidths=[1 * inch, 4.5 * inch, 0.5 * inch])
        log_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        story.append(log_table)
    else:
        story.append(Paragraph("No alert events were recorded during this session.", styles['BodyText']))

    # Build the PDF
    doc.build(story)
    print(f"Report generated: {output_filename}")
    return output_filename