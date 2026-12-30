import type { OperatorSpec, Shape } from '../tensor/types.ts'
import { shape } from '../tensor/types.ts'
export interface Node { id:string; label:string; x:number; y:number; kind:string; note?:string }
export interface Edge { from:string; to:string; points?:[number,number][]; label?:string; kind?:'residual'|'aux'; labelAt?:[number,number] }
export interface Diagram { title:string; width:number; height:number; nodes:Node[]; edges:Edge[] }
export const box = {w:144,h:54}
export const esc = (s:unknown) => String(s).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'",'&#39;')
export function linkPoints(diagram:Diagram,e:Edge):[number,number][] {
  if(e.points) return e.points
  const a = diagram.nodes.find(n=>n.id===e.from)!, b = diagram.nodes.find(n=>n.id===e.to)!
  if(a.y===b.y) return a.x<b.x ? [[a.x+box.w,a.y+27],[b.x,b.y+27]] : [[a.x,a.y+27],[b.x+box.w,b.y+27]]
  const ax=a.x+72,bx=b.x+72, up=a.y>b.y
  const ay=a.y+(up?0:54), by=b.y+(up?54:0), middle=(ay+by)/2
  return ax===bx ? [[ax,ay],[bx,by]] : [[ax,ay],[ax,middle],[bx,middle],[bx,by]]
}
export function chain(title:string,nodes:Node[],shapes: (Shape|undefined)[]=[],width=1030):Diagram {
  const edge = (from:Node,to:Node,i:number):Edge=>({from:from.id,to:to.id,label:shapes[i]?shape(shapes[i]!):undefined})
  return {title,width,height:Math.max(...nodes.map(n=>n.y))+78,nodes,edges:nodes.slice(1).map((n,i)=>edge(nodes[i],n,i))}
}
export function node(op:OperatorSpec,x:number,y:number,label=op.name,id=op.group??op.id):Node {
  const weight=op.weights && Object.entries(op.weights)[0]
  return {id,label,x,y,kind:op.work.kind,note:weight?weight[0]+' '+shape(weight[1]):undefined}
}
export const colors:Record<string,[string,string]> = {
  GEMM:['#e2efea','#397a66'], Elementwise:['#f6ecdc','#a46d33'], Reduction:['#f6ecdc','#a46d33'],
  Special:['#ede9f8','#7758a0'], Layout:['#edf0f2','#63727c'], Stage:['#e2efea','#397a66']
}
export function svg(diagram:Diagram, interactive=true) {
  const marker='arrow-'+diagram.title.replace(/[^a-z0-9]/gi,'').toLowerCase()
  const lines=diagram.edges.map(e=>{
    const points=linkPoints(diagram,e)
    const a=points[0],b=points[1]
    const [x,y]=e.labelAt??[(a[0]+b[0])/2,(a[1]+b[1])/2-8]
    const last=points.at(-1)!
    const span=a[1]===last[1]?Math.abs(a[0]-last[0])-10:180
    const fit=e.label&&span>20&&e.label.length*6>span?` textLength="${span}" lengthAdjust="spacingAndGlyphs"`:''
    return `<polyline class="edge ${e.kind??''}" points="${points.map(p=>p.join(',')).join(' ')}" marker-end="url(#${marker})"/> ${e.label?`<text class="edge-label" x="${x}" y="${y}"${fit}>${esc(e.label)}</text>`:''}`
  }).join('')
  return `<svg class="diagram-svg" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${diagram.width} ${diagram.height}" role="${interactive?'group':'img'}" aria-label="${esc(diagram.title)}"><title>${esc(diagram.title)}</title><defs><marker id="${marker}" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8 Z" fill="#81948b"/></marker></defs>${lines}${diagram.nodes.map(n=>{
    const [fill,ink]=colors[n.kind]??colors.Stage
    const fit=n.note&&n.note.length*6>box.w-12?` textLength="${box.w-12}" lengthAdjust="spacingAndGlyphs"`:''
    return `<g class="diagram-node" data-op="${esc(n.id)}" ${interactive?'tabindex="0" role="button" aria-label="'+esc(n.label)+'"':''} transform="translate(${n.x},${n.y})" style="--node-fill:${fill};--node-ink:${ink}"><rect width="${box.w}" height="${box.h}" rx="7"/><text x="72" y="${n.note?23:32}">${esc(n.label)}</text>${n.note?`<text class="node-note" x="72" y="40"${fit}>${esc(n.note)}</text>`:''}</g>`
  }).join('')}</svg>`
}
export function bindDiagram(host:HTMLElement,select:(id:string)=>void) {
  host.addEventListener('click',e=>{const id=(e.target as Element).closest<SVGGElement>('[data-op]')?.dataset.op;if(id)select(id)})
  host.addEventListener('keydown',e=>{if(e.key==='Enter'||e.key===' '){const id=(e.target as SVGGElement).dataset.op;if(id){e.preventDefault();select(id)}}})
}
export function highlight(host:HTMLElement,id:string,neighbors:string[]=[]) {
  const nodes=[...host.querySelectorAll<SVGGElement>('[data-op]')]
  host.classList.toggle('has-operator-selection',nodes.some(el=>el.dataset.op===id))
  nodes.forEach(el=>{
    el.classList.toggle('selected',el.dataset.op===id)
    el.classList.toggle('neighbor',neighbors.includes(el.dataset.op!))
    el.setAttribute('aria-pressed',String(el.dataset.op===id))
  })
}

