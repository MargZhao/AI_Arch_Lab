export function centerInPanel(panel:HTMLElement,target:Element,axes:'x'|'y'|'both'='both') {
  const item=target.getBoundingClientRect()
  const viewport=panel.getBoundingClientRect()
  if(axes!=='y')panel.scrollLeft+=item.left+item.width/2-viewport.left-panel.clientLeft-panel.clientWidth/2
  if(axes!=='x')panel.scrollTop+=item.top+item.height/2-viewport.top-panel.clientTop-panel.clientHeight/2
}
