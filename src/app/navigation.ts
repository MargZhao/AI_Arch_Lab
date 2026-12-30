import { topics } from './topic-registry.ts'
export const brandIcon='<svg viewBox="0 0 26 26" fill="none" aria-hidden="true"><path d="M13 2 24 8v10l-11 6L2 18V8l11-6Z M2 8l11 6 11-6 M13 14v10 M8 5l11 6v5" stroke="currentColor" stroke-width="1.4" stroke-linejoin="round"/></svg>'
export function mountNavigation(root:HTMLElement) {
  root.innerHTML=`<header class="top"><div class="top-inner"><a class="brand" href="#/vit">${brandIcon}<span>AI Architecture Lab</span></a><nav aria-label="专题">${topics.map(t=>`<a href="#/${t.id}" data-topic="${t.id}">${t.title}${t.pending?' <small>待续</small>':''}</a>`).join('')}</nav><button class="theme" type="button" aria-label="切换明暗主题"></button></div></header><div id="topic"></div>`
  const theme=root.querySelector<HTMLButtonElement>('.theme')!
  const syncTheme=()=>{
    const dark=document.documentElement.dataset.theme==='dark'
    theme.innerHTML=dark?'<span aria-hidden="true">☀</span> 浅色':'<span aria-hidden="true">☾</span> 深色'
    theme.setAttribute('aria-pressed',String(dark))
  }
  document.documentElement.dataset.theme=localStorage.getItem('lab-theme')||(matchMedia('(prefers-color-scheme: dark)').matches?'dark':'light')
  theme.onclick=()=>{
    document.documentElement.dataset.theme=document.documentElement.dataset.theme==='dark'?'light':'dark'
    localStorage.setItem('lab-theme',document.documentElement.dataset.theme)
    syncTheme()
  }
  syncTheme()
  let active='',dispose=()=>{}
  const route=()=>{
    const [id,section]=location.hash.replace(/^#\/?/,'').split('/')
    const topic=topics.find(t=>t.id===id)??topics[0]
    if(topic.id!==active){
      dispose()
      active=topic.id
      dispose=topic.mount(root.querySelector('#topic')!)
      document.title=topic.title+' · AI Architecture Lab'
      root.querySelectorAll<HTMLAnchorElement>('[data-topic]').forEach(a=>{if(a.dataset.topic===active)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current')})
      if(!section)window.scrollTo(0,0)
    } else if(!section)window.scrollTo(0,0)
    if(section)document.getElementById(section)?.scrollIntoView()
  }
  window.addEventListener('hashchange',route)
  route()
}

