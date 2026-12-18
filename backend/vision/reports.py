import csv
import io
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

FIELDS={'unique_tracks':'Unique session tracks','observations':'Tracked-person observations','faces':'Face detections',
        'age_success':'Age estimates shown','age_unavailable':'Age estimates unavailable','average_yolo':'Average YOLO confidence (%)',
        'average_age':'Average age confidence (%)','average_latency_ms':'Average inference latency (ms)'}

def metrics(value):
    for key,label in FIELDS.items():
        v=value.get(key)
        if (key=='average_age' and not value.get('age_success')) or (key=='average_yolo' and not value.get('observations')): v=None
        if v is not None and key in ('average_yolo','average_age'): v=round(v*100,2)
        if v is not None and key=='average_latency_ms': v=round(v,2)
        yield label,v
    from .config import LABELS
    for label in LABELS:
        yield 'Approximate age bin '+label.replace('–','-'), value.get('distribution',{}).get(label,0)

def csv_report(value):
    buf=io.StringIO(); w=csv.writer(buf); w.writerow(['metric','value']); w.writerows(metrics(value))
    return buf.getvalue().encode('utf-8')

def pdf_report(value):
    dest=io.BytesIO(); c=canvas.Canvas(dest,pagesize=A4)
    width,height=A4; c.setTitle('Vision Age AI | Session analytics'); c.setFillColor(colors.HexColor('#121e36'))
    c.rect(0,height-145,width,145,stroke=0,fill=1); c.setFillColor(colors.white)
    c.setFont('Helvetica-Bold',25); c.drawString(44,height-61,'VISION AGE AI'); c.setFont('Helvetica',12)
    c.drawString(44,height-83,'Aggregate session analytics'); c.setFont('Helvetica',9)
    c.drawString(44,height-109,'Age ranges are approximate predictions, never verified ages.'); y=height-184
    for key,v in metrics(value):
        c.setFillColor(colors.HexColor('#eff3f9')); c.rect(43,y-8,width-86,23,stroke=0,fill=1)
        c.setFillColor(colors.HexColor('#142138')); c.setFont('Helvetica',10); c.drawString(54,y,key); c.drawRightString(width-54,y,str(v) if v is not None else 'Not available'); y-=28
    c.setFont('Helvetica',9); c.drawString(44,y-12,'Observation counts may include the same track on multiple frames.')
    c.drawString(44,y-28,'The archive contains no camera images, face crops, or identity templates.')
    c.showPage(); c.save(); return dest.getvalue()
