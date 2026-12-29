from docx import Document
from docx.shared import Pt,Cm,RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from pathlib import Path
d=Document();s=d.sections[0]
s.page_height=Cm(29.7);s.page_width=Cm(21);s.left_margin=s.right_margin=Cm(2.1);s.top_margin=Cm(2.35);s.bottom_margin=Cm(2)
navy='14304B';teal='007972'
def add(p,txt,size=11,color=navy,b=False,space=9):
 r=p.add_run(txt);r.bold=b;r.font.name='Calibri';r.font.size=Pt(size);r.font.color.rgb=RGBColor.from_string(color)
 r._element.rPr.rFonts.set(qn('w:eastAsia'),'微软雅黑')
 a=p.paragraph_format;a.line_spacing=Pt(size*1.65);a.space_after=Pt(space);a.space_before=Pt(0)
add(s.header.paragraphs[0],'REPROPERTURB    /    2.0                                    COMPUTATIONAL STUDY',10,teal,True)
p=s.footer.paragraphs[0];add(p,'PILOT 01     /     GPT-6.3 ASTRA                                      RETROSPECTIVE      •      ',9,teal,True)
f=OxmlElement('w:fldSimple');f.set(qn('w:instr'),'PAGE');p._p.append(f)
tab=None
for line in Path('report.md').read_text(encoding='utf-8-sig').splitlines():
 if not line or line.startswith('# '):continue
 if line.startswith('|'):
  if line.startswith('|---'):continue
  vals=line.strip('|').split('|')
  if tab is None:
   tab=d.add_table(rows=0,cols=len(vals));tab.autofit=False
   if len(vals)==2:tab.columns[0].width=Cm(4);tab.columns[1].width=Cm(12.8)
  if len(vals)==6:
    for col,w in zip(tab.columns,[2,3.4,1.7,3.5,3,3.2]):col.width=Cm(w)
  i=len(tab.rows);cells=tab.add_row().cells
  for cell,v in zip(cells,vals):
   sh=OxmlElement('w:shd');sh.set(qn('w:fill'),navy if not i else ('E6F4F2' if i%2 else 'F2F6FA'));cell._tc.get_or_add_tcPr().append(sh)
   p=cell.paragraphs[0];add(p,v,9.6,'FFFFFF' if not i else navy,not i,3);p.paragraph_format.space_before=Pt(3)
  continue
 prev=tab is not None;tab=None
 if line.startswith('## '):
  p=d.add_paragraph(style='Heading 1');p.paragraph_format.page_break_before=not line.startswith('## 01')
  if line.startswith('## 01'):add(p,'ReproPerturb 2.0  /  自主阈值与自我复核\n',14,teal,True)
  add(p,line[3:],19,navy,True,14)
 elif line.startswith('### '):p=d.add_paragraph(style='Heading 2');add(p,line[4:],13,teal,True,6)
 else:p=d.add_paragraph();add(p,line)
 if prev:p.paragraph_format.space_before=Pt(10)
d.save('report.docx')
