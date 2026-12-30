import { mountVit } from '../topics/vit/index.ts'
import { mountDit } from '../topics/dit/index.ts'
import { mountCnn } from '../topics/cnn/index.ts'
export interface Topic { id:string; title:string; mount:(host:HTMLElement)=>()=>void; pending?:boolean }
export const topics:Topic[] = [
  {id:'vit',title:'Vision Encoder / ViT',mount:mountVit},
  {id:'dit',title:'DiT',mount:mountDit},
  {id:'cnn',title:'CNN',mount:mountCnn},
  {id:'architecture',title:'Architecture Modeling',mount:(host)=>{
    let active=true,dispose=()=>{}
    host.innerHTML='<main class="content"><p>正在加载 Architecture Modeling…</p></main>'
    import('../topics/architecture/index.ts').then(({mountArchitecture})=>{
      if(active)dispose=mountArchitecture(host)
    }).catch(()=>{
      if(active)host.innerHTML='<main class="content"><p>Architecture Modeling 加载失败，请刷新重试。</p></main>'
    })
    return ()=>{active=false;dispose()}
  }}
]

