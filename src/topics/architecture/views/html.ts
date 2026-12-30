import { esc } from '../../../shared/diagram/viewer.ts'
export const n=(value:number)=>new Intl.NumberFormat('en-US',{maximumFractionDigits:3}).format(value)
export const shape=(arr:Iterable<unknown>)=>'['+Array.from(arr).join(', ')+']'
export const matrix=(headers:string[],rows:(string|number)[][])=>'<div class="table-scroll"><table><thead><tr>'+headers.map(x=>'<th scope="col">'+esc(x)+'</th>').join('')+
  '</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map((x,i)=>i?'<td>'+esc(x)+'</td>':'<th scope="row">'+esc(x)+'</th>').join('')+'</tr>').join('')+'</tbody></table></div>'
export const metric=(name:string,value:string,detail='')=>'<div class="metric"><span>'+esc(name)+'</span><strong>'+esc(value)+'</strong><small>'+esc(detail)+'</small></div>'
export const pre=(value:string)=>'<pre><code>'+esc(value)+'</code></pre>'
export function strip(parts:[string,number][],source:string){
  const total=parts.reduce((s,[,v])=>s+v,0)||1
  return '<div class="zz-timeline" role="img" aria-label="'+esc(source)+'">'+parts.filter(([,v])=>v>0).map(([label,value],i)=>
    '<span class="zz-part-'+i+'" title="'+esc(label)+' · '+n(value)+' cycles" style="width:'+value/total*100+'%"></span>').join('')+'</div><p class="zz-key">'+
    parts.map(([label,value])=>'<span>'+esc(label)+' <code>'+n(value)+'</code></span>').join('')+'</p>'
}
export const button=(label:string,action:string)=>'<button type="button" data-zz-action="'+esc(action)+'">'+esc(label)+'</button>'
