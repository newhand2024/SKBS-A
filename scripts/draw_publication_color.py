"""Colour publication SVGs without changing data, labels or flow geometry."""
from pathlib import Path
from copy import deepcopy
from lxml import etree as E
from zipfile import ZipFile
import argparse,json,subprocess,hashlib,os,shutil
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from svglib.svglib import svg2rlg
from reportlab.graphics import renderPDF
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--font',type=Path,default=Path(os.environ.get('SKBS_FIGURE_FONT','C:/Windows/Fonts/times.ttf')),help='Path to a Times New Roman TTF, or an explicitly selected compatible font')
parser.add_argument('--out',type=Path,default=ROOT/'figures/color')
parser.add_argument('--width-cm',type=float,default=9.0)
parser.add_argument('--png-dpi',type=int,default=1000)
args=parser.parse_args()
if not args.font.is_file():parser.error('Font not found. Supply --font /path/to/font.ttf (font is not redistributed).')
if not shutil.which('pdftoppm'):parser.error('Install Poppler and place pdftoppm on PATH.')
if args.width_cm<=0 or args.png_dpi<=0:parser.error('Width and DPI must be positive.')
OUT=args.out;OUT.mkdir(parents=True,exist_ok=True)
S='{http://www.w3.org/2000/svg}'
font=TTFont(args.font);glyphs=font.getGlyphSet();cmap=font.getBestCmap();units=font['head'].unitsPerEm
navy='#24475B';blue='#0072B2';orange='#D55E00';teal='#007A64';purple='#7955A1'
def color_group(g,old,new):
 for e in g.iter():
  for att in ['fill','stroke']:
   if e.get(att,'').lower()==old.lower():e.set(att,new)
def normalize(root):
 r=deepcopy(root)
 for e in r.iter():
  for attr in ['fill','stroke']:e.attrib.pop(attr,None)
 return E.tostring(r)
def outline_text(root):
 for t in list(root.iter(S+'text')):
  assert not list(t),'Only plain English text nodes expected'
  label=t.text or '';size=float(t.get('font-size','9'));x=float(t.get('x',0));y=float(t.get('y',0))
  width=sum(glyphs[cmap[ord(c)]].width for c in label)*size/units
  anchor=t.get('text-anchor','start');cursor=x-(width/2 if anchor=='middle' else width if anchor=='end' else 0)
  g=E.Element(S+'g')
  if t.get('transform'):g.set('transform',t.get('transform'))
  for c in label:
   glyph=glyphs[cmap[ord(c)]];pen=SVGPathPen(glyphs);glyph.draw(pen)
   if pen.getCommands():E.SubElement(g,S+'path',d=pen.getCommands(),transform=f'translate({cursor} {y}) scale({size/units} {-size/units})',fill=t.get('fill','#000000'))
   cursor+=glyph.width*size/units
  t.getparent().replace(t,g)
audit=[]
for n in range(1,8):
 src=ROOT/'figures'/f'Figure_{n}.svg'
 original=E.fromstring(src.read_bytes());r=deepcopy(original)
 if n<3:
  for e in r.iter():
   kind=E.QName(e).localname
   if kind in ['polyline','polygon']:e.set('stroke',navy)
   if kind=='polygon':e.set('fill','#FFF2D9');e.set('stroke','#B47816')
   if kind=='rect' and float(e.get('height','0'))==76:
    x=float(e.get('x','0'));y=float(e.get('y','0'))
    fill,stroke='#EAF3FA',blue
    if n==1 and y==529:fill,stroke='#FFF0E4',orange
    if n==1 and y==928:fill,stroke='#E4F3ED',teal
    if n==2:
     if x==678:fill,stroke='#FFF0E4',orange
     if x==368 and y in [539,658]:fill,stroke='#F1ECF8',purple
     if y in [904,1014]:fill,stroke='#E4F3ED',teal
    e.set('fill',fill);e.set('stroke',stroke)
   if kind=='rect' and e.get('fill')=='#7b98a8':e.set('fill',blue)
   if kind=='rect' and e.get('fill')=='#edf3f6':e.set('fill','#E7F2F9')
   if kind=='circle':
    if float(e.get('r','0'))>20:e.set('stroke',teal);e.set('fill','#E4F3ED')
    else:e.set('fill','#E3F1FA');e.set('stroke',blue)
   if kind=='line':
    if e.get('stroke')=='#8295a8':e.set('stroke','#70A4C5')
    elif e.get('stroke') in ['#607d8b','#91a7b4']:e.set('stroke','#709FB8')
 else:
  groups={e.get('id'):e for e in r.iter(S+'g')}
  if n==3:
   for k in [15,17]:color_group(groups[f'line2d_{k}'],'#111111',blue)
   for k in [16,18]:color_group(groups[f'line2d_{k}'],'#666666',orange)
  else:
   for k in list(range(3,9))+[19]:
    g=groups[f'patch_{k}'];color_group(g,'#DDDDDD','#8DC6E3' if n<6 else '#F3BC8E');color_group(g,'#000000','#005F91' if n<6 else '#B65A18')
   for k in list(range(9,15))+[20]:
    g=groups[f'patch_{k}'];color_group(g,'#666666',orange if n<6 else teal);color_group(g,'#000000','#9C4500' if n<6 else '#005844')
 assert normalize(r)==normalize(original),f'Non-colour change in Figure {n}'
 vb=list(map(float,r.get('viewBox').split()));r.set('width',f'{args.width_cm:g}cm');r.set('height',f'{args.width_cm*vb[3]/vb[2]:.8f}cm')
 outline_text(r)
 dest=OUT/f'Figure_{n}_Color.svg';dest.write_bytes(E.tostring(r,encoding='UTF-8',xml_declaration=True))
 pdf=OUT/f'Figure_{n}_Color.pdf';renderPDF.drawToFile(svg2rlg(str(dest)),str(pdf))
 subprocess.run(['pdftoppm','-r',str(args.png_dpi),'-singlefile','-png',str(pdf),str(OUT/f'Figure_{n}_Color')],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 subprocess.run(['pdftoppm','-scale-to','1500','-singlefile','-png',str(pdf),str(OUT/f'preview_{n}')],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 audit.append({'figure':n,'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'check':'Only colours changed before uniform scaling; source data geometry, text positions, ticks and legend offsets retained','width_cm':args.width_cm,'text':'vector outlines','png_dpi':args.png_dpi})
 print('Created Figure',n,flush=True)
(OUT/'verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
with ZipFile(OUT/'Figures1-7_Color.zip','w',compression=8) as z:
 for p in sorted(OUT.glob('Figure_*_Color.*')):z.write(p,p.name)
print(OUT)
