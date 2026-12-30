const min = 174
const max = 380
const storageKey = 'lab-sidebar-width'

export function resizeSidebar(shell: HTMLElement, handle: HTMLElement) {
  const sidebar = handle.parentElement!
  const set = (width: number) => {
    const value = Math.round(Math.max(min, Math.min(max, width)))
    shell.style.setProperty('--sidebar-width', value + 'px')
    handle.setAttribute('aria-valuenow', String(value))
    localStorage.setItem(storageKey, String(value))
  }
  const width = () => sidebar.getBoundingClientRect().width
  const saved = Number(localStorage.getItem(storageKey))
  handle.setAttribute('aria-valuemin', String(min))
  handle.setAttribute('aria-valuemax', String(max))
  if (saved) set(saved)
  else handle.setAttribute('aria-valuenow', String(Math.round(width())))

  let drag: { pointerId: number; start: number; width: number } | undefined
  handle.onpointerdown = event => {
    if (event.button !== 0) return
    drag = { pointerId: event.pointerId, start: event.clientX, width: width() }
    handle.setPointerCapture(event.pointerId)
    shell.classList.add('resizing-sidebar')
  }
  handle.onpointermove = event => {
    if (drag?.pointerId === event.pointerId) set(drag.width + event.clientX - drag.start)
  }
  handle.onlostpointercapture = () => {
    drag = undefined
    shell.classList.remove('resizing-sidebar')
  }
  handle.onkeydown = event => {
    const action = { ArrowLeft: width() - 16, ArrowRight: width() + 16, Home: min, End: max }[event.key]
    if (action === undefined) return
    event.preventDefault()
    set(action)
  }
  handle.ondblclick = () => set(220)
}
