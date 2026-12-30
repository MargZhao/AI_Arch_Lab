import { esc } from '../diagram/viewer.ts'
import { tileRange,type GemmWork,type TileShape } from '../trace/gemm.ts'

type Range = ReturnType<typeof tileRange>
export type Ranges = readonly [Range,Range,Range]
const axisNames=['M','N','K'] as const

function matrix(title:string,rows:number,cols:number,r:Range,c:Range,capacity:string) {
  const span=(from:number,to:number,total:number,length:number)=>{
    const extent=Math.max(5,(to-from)/total*length)
    return {offset:Math.min(length-extent,from/total*length),extent}
  }
  const x=span(c.start,c.end,cols,180), y=span(r.start,r.end,rows,78)
  return `<figure class="mapping-matrix"><figcaption>${esc(title)}</figcaption>
    <svg viewBox="0 0 200 96" role="img" aria-label="${esc(title+'，突出显示所选 Tile')}">
      <rect class="matrix-base" x="10" y="9" width="180" height="78" rx="2"/>
      <path class="matrix-grid" d="M55 9V87 M100 9V87 M145 9V87 M10 28.5H190 M10 48H190 M10 67.5H190"/>
      <rect class="matrix-tile" x="${10+x.offset}" y="${9+y.offset}" width="${x.extent}" height="${y.extent}"/>
    </svg><small>${capacity} · 有效 ${r.valid} × ${c.valid}</small></figure>`
}

export function matrices(work:GemmWork,tile:TileShape,ranges:Ranges,rightOperand:string) {
  const [m,n,k]=ranges
  return `<div class="mapping-matrices">${matrix('A [M, K] · '+work.m+' × '+work.k,work.m,work.k,m,k,`Mp × Kp = ${tile.mp} × ${tile.kp}`)}
    ${matrix(rightOperand+' [K, N] · '+work.k+' × '+work.n,work.k,work.n,k,n,`Kp × Np = ${tile.kp} × ${tile.np}`)}
    ${matrix('C [M, N] · '+work.m+' × '+work.n,work.m,work.n,m,n,`Mp × Np = ${tile.mp} × ${tile.np}`)}</div>
    <p class="muted">矩阵采用示意比例，细小 Tile 设有最小可见宽度。PV 和 QKᵀ 的右操作数来自激活。</p>`
}

export function tileStrips(work:GemmWork,tile:TileShape,counts:readonly number[],tails:readonly boolean[]) {
  const sizes=[work.m,work.n,work.k], parallel=[tile.mp,tile.np,tile.kp]
  return axisNames.map((axis,i)=>{
    const count=counts[i]
    const tail=tileRange(sizes[i],parallel[i],count-1)
    const items=count<=8?Array.from({length:count},(_,j)=>j):[0,1,2,3,-1,count-2,count-1]
    const selected=tails[i]?count-1:0
    return `<div class="tile-axis"><div><strong>${axis}</strong> · ${count} Tile · 每块容量 ${parallel[i]}</div>
      <div class="tile-strip" aria-label="${axis} 维 Tile 划分">${items.map(index=>index<0?
        `<span class="tile-gap" title="省略中间完整 Tile">…</span>`:
        `<span class="tile-cell ${index===count-1&&tail.valid<parallel[i]?'partial':''} ${index===selected?'picked':''}" title="Tile ${index+1}">${index===count-1?tail.valid:parallel[i]}</span>`).join('')}</div>
      <label>${axis} 维取样 <select data-tile-axis="${i}" aria-label="${axis} 维取样" ${count===1?'disabled':''}><option value="first">首 Tile</option><option value="tail" ${tails[i]?'selected':''}>尾 Tile</option></select></label></div>`
  }).join('')
}

export function arrayPlane(tile:TileShape,ranges:Ranges,lastLane:boolean) {
  const [m,n,k]=ranges
  const depth=lastLane?tile.kp-1:0
  const used=depth<k.valid
  const width=236,height=97
  return `<svg class="mapping-array" viewBox="0 0 240 101" role="img" aria-label="所选 Kp 切片中，有效区域为 ${used?m.valid:0} 行 × ${used?n.valid:0} 列">
    <defs><pattern id="mapping-grid" width="${width/tile.np}" height="${height/tile.mp}" patternUnits="userSpaceOnUse"><path d="M0 0H${width/tile.np} M0 0V${height/tile.mp}" class="array-grid"/></pattern></defs>
    <rect class="array-idle" x="2" y="2" width="${width}" height="${height}"/>
    ${used?`<rect class="array-used" x="2" y="2" width="${width*n.valid/tile.np}" height="${height*m.valid/tile.mp}"/>`:''}
    <rect x="2" y="2" width="${width}" height="${height}" fill="url(#mapping-grid)" class="array-outline"/>
  </svg>`
}

