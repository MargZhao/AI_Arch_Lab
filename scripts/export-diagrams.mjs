import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { buildQwen } from '../src/topics/vit/models/qwen.ts'
import { systemDiagram,overviewDiagram,standardDiagram,fullDiagram,qwenBlockDiagram,detailDiagram } from '../src/topics/vit/diagrams/layouts.ts'
import { box,colors,esc,linkPoints,svg } from '../src/shared/diagram/viewer.ts'
import { buildDit } from '../src/topics/dit/models/graph.ts'
import { defaultDit } from '../src/topics/dit/models/config.ts'
import { diagramFor,training,sampling } from '../src/topics/dit/diagrams/layouts.ts'
const model=buildQwen({height:224,width:224,keep224:false})
const ops=model.blocks[0].ops.filter(op=>op.group==='b0.softmax')
const dit=buildDit(defaultDit)
const diagrams=[
  ['multimodal',systemDiagram],['original-vit',overviewDiagram],['original-block',standardDiagram()],
  ['qwen-vision',fullDiagram(model)],['qwen-block',qwenBlockDiagram(model,0)],
  ['qwen-softmax',detailDiagram('Softmax',ops,[])],
  ['dit-training',training],['dit-sampling',sampling],
  ...['system','forward','block','adaln','attention','mlp','norm','softmax'].map(view=>['dit-'+view,diagramFor(dit,view,0)])
]
const directory=new URL('../public/assets/diagrams/',import.meta.url)
const css=await readFile(new URL('../src/shared/styles/diagram.css',import.meta.url),'utf8')
await mkdir(directory,{recursive:true})
for(const [slug,diagram] of diagrams) {
  const nodes=diagram.nodes.map(n=>{
    const [fill,stroke]=colors[n.kind]??colors.Stage
    const label=esc(n.label)+(n.note?'&#xa;'+esc(n.note):'')
    return `<mxCell id="${esc(n.id)}" value="${label}" vertex="1" parent="1" style="rounded=1;whiteSpace=wrap;fillColor=${fill};strokeColor=${stroke};fontColor=#25372f;fontSize=12;"><mxGeometry x="${n.x}" y="${n.y}" width="${box.w}" height="${box.h}" as="geometry"/></mxCell>`
  }).join('')
  const edges=diagram.edges.map((e,i)=>{
    const points=linkPoints(diagram,e)
    const anchor=(nodeId,p,prefix)=>{
      const n=diagram.nodes.find(n=>n.id===nodeId)
      return `${prefix}X=${(p[0]-n.x)/box.w};${prefix}Y=${(p[1]-n.y)/box.h};${prefix}Perimeter=0;`
    }
    const waypoints=points.slice(1,-1).map(([x,y])=>`<mxPoint x="${x}" y="${y}"/>`).join('')
    const stroke=e.kind==='aux'?'#8a72a9':e.kind==='residual'?'#c08448':'#81948b'
    return `<mxCell id="edge-${i}" value="${esc(e.label??'')}" edge="1" parent="1" source="${esc(e.from)}" target="${esc(e.to)}" style="endArrow=block;endFill=1;rounded=0;strokeColor=${stroke};fontSize=10;${e.kind?'dashed=1;':''}${anchor(e.from,points[0],'exit')}${anchor(e.to,points.at(-1),'entry')}"><mxGeometry relative="1" as="geometry">${waypoints?`<Array as="points">${waypoints}</Array>`:''}</mxGeometry></mxCell>`
  }).join('')
  const xml=`<mxfile host="app.diagrams.net"><diagram name="${esc(diagram.title)}" id="${slug}"><mxGraphModel grid="1" page="1" pageWidth="${diagram.width}" pageHeight="${diagram.height}"><root><mxCell id="0"/><mxCell id="1" parent="0"/>${nodes}${edges}</root></mxGraphModel></diagram></mxfile>`
  await writeFile(new URL(slug+'.drawio',directory),xml)
  await writeFile(new URL(slug+'.svg',directory),svg(diagram,false).replace('</title>','</title><style>'+css+'</style>'))
}
console.log('Exported '+diagrams.length+' editable Draw.io and SVG pairs.')

